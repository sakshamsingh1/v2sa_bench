"""Synchformer DeSync adapter with the original 4.8 s boundary windows."""
import sys
from pathlib import Path


def window_starts(duration):
    import math
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('Video duration must be finite and positive')
    return [0.] if duration <= 4.8 else [0., duration - 4.8]


def video_frames(path, length):
    """Use the original 25 fps FFmpeg sampling and repeat-last-frame padding."""
    import av
    import torch
    frames = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        graph = av.filter.Graph()
        source = graph.add_buffer(template=stream)
        fps = graph.add('fps', 'fps=25.0:round=near:start_time=0')
        rgb = graph.add('format', 'pix_fmts=rgb24')
        sink = graph.add('buffersink')
        source.link_to(fps); fps.link_to(rgb); rgb.link_to(sink)
        graph.configure()

        def drain():
            while len(frames) < length:
                try:
                    frame = sink.pull()
                except (av.error.BlockingIOError, av.error.EOFError):
                    break
                frames.append(torch.from_numpy(frame.to_ndarray(format='rgb24')))

        for frame in container.decode(stream):
            source.push(frame)
            drain()
            if len(frames) >= length:
                break
        source.push(None)
        drain()
    if not frames:
        raise ValueError(f'Empty video: {path}')
    frames.extend(frames[-1].clone() for _ in range(length - len(frames)))
    return torch.stack(frames).permute(0, 3, 1, 2)


class Synchronizer:
    def __init__(self, config, device):
        import torch
        import torchaudio
        if config.get('source_root'):
            sys.path.insert(0, config['source_root'])
        from av_bench.synchformer.synchformer import Synchformer, make_class_grid
        from torchvision.transforms import v2
        checkpoint = config.get('checkpoint')
        if not checkpoint or not Path(checkpoint).is_file():
            raise ValueError('temporal requires a Synchformer checkpoint in --model-config')
        self.model = Synchformer().to(device).eval()
        self.model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        self.device = device
        # The benchmark uses a square resize, rather than upstream's center crop.
        self.transform = v2.Compose([v2.Resize((224, 224), interpolation=v2.InterpolationMode.BICUBIC),
                                     v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
                                     v2.Normalize(mean=[.5] * 3, std=[.5] * 3)])
        self.grid = make_class_grid(-2, 2, 21).to(device)
        self.mel = torchaudio.transforms.MelSpectrogram(sample_rate=16000, win_length=400,
                                                      hop_length=160, n_fft=1024, n_mels=128).to(device)

    def __call__(self, video_path, audio_path):
        import torch
        import torchaudio
        import av
        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            duration = float(stream.duration * stream.time_base) if stream.duration is not None else container.duration / 1e6
        waveform, sr = torchaudio.load(audio_path)
        waveform = waveform.mean(0)
        if sr != 16000:
            waveform = torchaudio.functional.resample(waveform, sr, 16000)
        offsets = []
        starts = window_starts(duration)
        with torch.inference_mode():
            for start in starts:
                begin = round(start * 25)
                frames = video_frames(video_path, begin + 120)[begin:begin + 120]
                video = self.transform(frames).unsqueeze(0).to(self.device)
                b, t, c, h, w = video.shape
                segments = torch.stack([video[:, i:i+16] for i in range(0, t-15, 8)], dim=1)
                count = segments.shape[1]
                features = self.model.extract_vfeats(segments.reshape(b * count, 1, 16, c, h, w))
                video_features = features.squeeze(1).reshape(b, count, features.shape[2], features.shape[3])
                audio = waveform[round(start * 16000):round((start + 4.8) * 16000)]
                audio = torch.nn.functional.pad(audio, (0, max(0, 76800-len(audio)))).unsqueeze(0).to(self.device)
                chunks = torch.stack([audio[:, i:i+10240] for i in range(0, audio.shape[-1]-10239, 5120)], dim=1)
                mel = torch.log(self.mel(chunks) + 1e-6)
                mel = torch.nn.functional.pad(mel, (0, max(0, 66-mel.shape[-1])))[..., :66]
                mel = (mel - (-4.2677393)) / (2 * 4.5689974)
                audio_features = self.model.extract_afeats(mel.unsqueeze(2))
                if min(video_features.shape[1], audio_features.shape[1]) < 14:
                    raise ValueError('Too few synchronization feature segments')
                feature_pairs = [(video_features[:, :14], audio_features[:, :14])]
                if video_features.shape[1] != 14 or audio_features.shape[1] != 14:
                    feature_pairs.append((video_features[:, -14:], audio_features[:, -14:]))
                values = [float(self.grid[self.model.compare_v_a(v, a).argmax(-1)].abs().mean())
                          for v, a in feature_pairs]
                offsets.append({'start_s': start, 'duration_s': 4.8,
                                'absolute_offset_s': sum(values) / len(values)})
        return {'desync_s': sum(w['absolute_offset_s'] for w in offsets) / len(offsets),
                'desync_windows': offsets}
