"""BERP adapter matching the benchmark's original MFCC inference."""
import sys
from pathlib import Path


class ReverberationEstimator:
    def __init__(self, config, device):
        import torch
        from nnAudio.features.mel import MFCC
        root = Path(config['source_root']).expanduser().resolve()
        sys.path[:0] = [str(root), str(root / 'src')]
        from src.network.models.jointEstimatorRP import JointEstimator
        self.device = device
        self.model = JointEstimator(
            ch_in=128, ch_out=1, num_layers=8, num_heads=8, embed_dim=512,
            ch_scale=4, dropout_prob=.1, feat_type='mfcc',
            decoder_type='parametric_predictor', num_channels_decoder=384,
            kernel_size_decoder=3, num_layers_decoder=3, dropout_decoder=.5,
        ).to(device).eval()
        state = torch.load(config['checkpoint'], map_location=device, weights_only=False)['state_dict']
        self.model.load_state_dict({key[len('jointRegressor.'):]: value for key, value in state.items()
                                   if key.startswith('jointRegressor.')})
        self.mfcc = MFCC(sr=16000, n_mfcc=128, n_fft=1024, hop_length=256,
                         n_mels=128, power=1.).to(device)

    def __call__(self, item):
        import math
        import torch
        import torchaudio
        audio, rate = torchaudio.load(item['audio'])
        audio = audio.mean(0)
        if rate != 16000:
            audio = torchaudio.functional.resample(audio, rate, 16000)
        if not audio.numel() or not torch.isfinite(audio).all() or audio.abs().max() == 0:
            raise ValueError('BERP requires finite, non-silent audio.')
        audio = (audio / audio.abs().max())[:320000].to(self.device)
        with torch.inference_mode():
            rt60 = self.model(self.mfcc(audio).squeeze(0).unsqueeze(0))['tr_hat'].mean().item()
        if not math.isfinite(rt60) or rt60 < 0:
            raise ValueError('BERP returned an invalid RT60.')
        return {'rt60_s': rt60}
