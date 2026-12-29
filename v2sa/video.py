"""Create source-masked previews without changing the video's time axis."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile


class MaskSequence:
    def __init__(self, path, prefix=''):
        self.path = Path(path)
        self.archive = ZipFile(self.path) if self.path.is_file() else None
        if self.archive:
            self.paths = sorted(p for p in self.archive.namelist()
                                if str(Path(p).parent) == (prefix or '.') and Path(p).name.startswith('mask_') and p.endswith('.png'))
        else:
            self.paths = sorted((self.path / prefix).glob('mask_*.png'))

    def read(self, index):
        import numpy as np
        from PIL import Image
        path = self.paths[index]
        source = BytesIO(self.archive.read(path)) if self.archive else path
        with Image.open(source) as image:
            return np.asarray(image.convert('L')).copy()

    def close(self):
        if self.archive:
            self.archive.close()


def crop_box(box, size, margin=5):
    left, top, right, bottom = box
    width, height = size
    left, top = max(0, left - margin), max(0, top - margin)
    right, bottom = min(width, right + margin), min(height, bottom + margin)
    if (right - left) % 2:
        if right < width:
            right += 1
        else:
            left = max(0, left - 1)
    if (bottom - top) % 2:
        if bottom < height:
            bottom += 1
        else:
            top = max(0, top - 1)
    return left, top, right, bottom


def masked_video(video_path, mask_dir, output_path, crop=False, prefix=''):
    masks = MaskSequence(mask_dir, prefix)
    try:
        _render(video_path, masks, output_path, crop)
    finally:
        masks.close()


def _render(video_path, masks, output_path, crop):
    import numpy as np
    from moviepy.video.io.VideoFileClip import VideoFileClip
    from moviepy.video.VideoClip import VideoClip
    paths = masks.paths
    if not paths:
        raise ValueError(f'No masks under {masks.path}')
    expected = [f'mask_{i:04d}.png' for i in range(len(paths))]
    if [Path(p).name for p in paths] != expected:
        raise ValueError(f'Non-contiguous mask sequence: {masks.path}')
    union = None
    for i in range(len(paths)):
        mask = masks.read(i) > 0
        if union is not None and union.shape != mask.shape:
            raise ValueError('Inconsistent mask dimensions')
        union = mask.copy() if union is None else union | mask
    ys, xs = np.where(union)
    if not len(xs):
        raise ValueError(f'All source masks are empty: {masks.path}')
    size = (union.shape[1], union.shape[0])
    box = crop_box((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1), size) if crop else (0, 0, *size)
    left, top, right, bottom = box
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.stem + '.tmp.mp4')
    video, rendered = None, None
    try:
        video = VideoFileClip(str(video_path), audio=False)
        if video.duration <= 0 or video.fps <= 0:
            raise ValueError('Video duration/frame rate must be positive')

        def make_frame(time):
            frame = video.get_frame(time).copy()
            mask = masks.read(min(int(time * video.fps), len(paths) - 1))
            if mask.shape != frame.shape[:2]:
                raise ValueError('Mask/video resolution mismatch')
            frame[mask == 0] = 0
            return frame[top:bottom, left:right]

        # Keep the original MoviePy time-to-frame indexing and H.264 writer.
        rendered = VideoClip(make_frame=make_frame, duration=video.duration)
        rendered.write_videofile(str(temporary), fps=video.fps, codec='libx264', audio=False,
                                 ffmpeg_params=['-pix_fmt', 'yuv420p', '-threads', '1'], logger=None)
        temporary.replace(output)
    finally:
        if rendered is not None:
            rendered.close()
        if video is not None:
            video.close()
        temporary.unlink(missing_ok=True)
