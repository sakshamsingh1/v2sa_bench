"""Exercise mask archive rendering with a tiny synthetic silent video."""
import importlib.util
import tempfile
import unittest
import zipfile
from fractions import Fraction
from pathlib import Path

AVAILABLE = all(importlib.util.find_spec(name) for name in ('av', 'numpy', 'PIL', 'moviepy'))


@unittest.skipUnless(AVAILABLE, 'Run in the temporal worker environment (av, numpy, pillow, moviepy).')
class MaskedVideo(unittest.TestCase):
    def test_archive_source_selection_timing_and_unused_mask_tail(self):
        import av
        import numpy as np
        from PIL import Image
        from v2sa.video import MaskSequence, masked_video

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / 'input.mp4'
            with av.open(str(video), 'w') as container:
                stream = container.add_stream('libx264', rate=10)
                stream.width, stream.height, stream.pix_fmt = 64, 48, 'yuv420p'
                for i in range(10):
                    rgb = np.full((48, 64, 3), 220, np.uint8)
                    frame = av.VideoFrame.from_ndarray(rgb, format='rgb24')
                    frame.pts, frame.time_base = i, Fraction(1, 10)
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
            archive = root / 'masks.zip'
            with zipfile.ZipFile(archive, 'w') as output:
                for i in range(14):
                    mask = np.zeros((48, 64), np.uint8)
                    mask[16:32, 24:40] = 255
                    path = root / f'mask_{i:04d}.png'
                    Image.fromarray(mask).save(path)
                    output.write(path, f'guitar/{path.name}')
                    output.write(path, f'violin/{path.name}')
            sequence = MaskSequence(archive, 'guitar')
            self.assertEqual(len(sequence.paths), 14)
            self.assertEqual(int(sequence.read(0).sum()), 16 * 16 * 255)
            sequence.close()
            for crop in (False, True):
                output = root / f'output-{crop}.mp4'
                masked_video(video, archive, output, crop=crop, prefix='guitar')
                with av.open(str(output)) as container:
                    self.assertFalse(container.streams.audio)
                    frames = list(container.decode(video=0))
                    self.assertEqual(len(frames), 10)
                    self.assertEqual(container.streams.video[0].average_rate, 10)
                    self.assertAlmostEqual(float(frames[-1].pts * frames[-1].time_base), .9, places=4)
                    rgb = frames[0].to_ndarray(format='rgb24')
                    self.assertEqual(rgb.shape[:2], (26, 26) if crop else (48, 64))
                    self.assertLess(float(rgb[:3, :3].mean()), 12)
                    self.assertGreater(float(rgb[rgb.shape[0] // 2, rgb.shape[1] // 2].mean()), 200)


if __name__ == '__main__':
    unittest.main()
