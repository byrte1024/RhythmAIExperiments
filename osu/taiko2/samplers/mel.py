"""Log-mel spectrogram AudioSampler."""
from __future__ import annotations

import numpy as np

from ..domain.dataset import AudioSampler, MelSamplerConfig


class MelSampler(AudioSampler):
    """Log-mel spectrogram sampler.

    Produces (n_mels, T) float32 where T = ceil(audio_samples / hop_length).
    Torchaudio modules are instantiated lazily and cached across calls so
    repeated `sample_segment` calls don't pay re-initialization cost.
    """

    def __init__(self, config: MelSamplerConfig):
        self.config = config
        self._mel_transform = None
        self._amp_to_db = None

    @property
    def n_features(self) -> int:
        return self.config.n_mels

    @property
    def frame_ms(self) -> float:
        return self.config.effective_hop_length / self.config.sample_rate * 1000.0

    def _ensure_modules(self) -> None:
        if self._mel_transform is not None:
            return
        import torchaudio
        cfg = self.config
        self._mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=cfg.sample_rate,
            n_fft=cfg.n_fft,
            hop_length=cfg.effective_hop_length,
            n_mels=cfg.n_mels,
            f_min=cfg.f_min,
            f_max=cfg.f_max,
            power=cfg.power,
        )
        self._amp_to_db = torchaudio.transforms.AmplitudeToDB(
            stype="power", top_db=cfg.top_db,
        )

    # Frames per STFT chunk. The full-length complex STFT of a 30-minute
    # song is ~3 GB plus temporaries; chunking it bounds that to ~200 MB.
    # Output is bit-identical: per-frame FFTs do not depend on the chunk,
    # and the mel projection (a GEMM, whose rounding DOES depend on input
    # shape) and the dB / top_db step (global max) both run once on the
    # full-length power spectrogram, exactly as the unchunked transform.
    chunk_frames: int = 24_000

    def _transform(self, waveform: np.ndarray) -> np.ndarray:
        import torch
        import torchaudio.functional as AF
        self._ensure_modules()
        spec_mod = self._mel_transform.spectrogram
        mel_scale = self._mel_transform.mel_scale
        n_fft, hop = spec_mod.n_fft, spec_mod.hop_length
        assert spec_mod.center and spec_mod.pad == 0 and spec_mod.pad_mode == "reflect"

        wav = torch.from_numpy(waveform)
        with torch.no_grad():
            # Same reflect padding torch.stft(center=True) applies internally.
            padded = torch.nn.functional.pad(
                wav.view(1, 1, -1), (n_fft // 2, n_fft // 2), mode="reflect",
            ).view(-1)
            n_frames = 1 + (padded.numel() - n_fft) // hop
            power = torch.empty((n_fft // 2 + 1, n_frames), dtype=torch.float32)
            for f0 in range(0, n_frames, self.chunk_frames):
                f1 = min(n_frames, f0 + self.chunk_frames)
                seg = padded[f0 * hop:(f1 - 1) * hop + n_fft]
                power[:, f0:f1] = AF.spectrogram(
                    seg, spec_mod.pad, spec_mod.window, n_fft, hop,
                    spec_mod.win_length, spec_mod.power, spec_mod.normalized,
                    False, spec_mod.pad_mode, spec_mod.onesided,
                )
            del padded
            mel = mel_scale(power)
            del power
            mel = self._amp_to_db(mel)
        return mel.numpy().astype(np.float32)
