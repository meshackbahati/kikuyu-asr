"""
On-the-fly audio augmentation with torch/numpy — no external packages.
"""

import torch
import numpy as np


def time_stretch(waveform, sample_rate=16000):
    """Speed perturbation by resampling (0.9x - 1.1x)."""
    rate = np.random.uniform(0.9, 1.1)
    orig_len = waveform.shape[-1]
    new_len = int(orig_len / rate)
    waveform = torch.from_numpy(waveform) if isinstance(waveform, np.ndarray) else waveform
    waveform = torch.nn.functional.interpolate(
        waveform.view(1, 1, -1), size=new_len, mode="linear", align_corners=False
    )
    waveform = torch.nn.functional.interpolate(
        waveform, size=orig_len, mode="linear", align_corners=False
    )
    return waveform.squeeze().numpy()


def add_gaussian_noise(waveform, min_amplitude=0.001, max_amplitude=0.015):
    """Add white noise at random amplitude."""
    amplitude = np.random.uniform(min_amplitude, max_amplitude)
    noise = np.random.randn(*waveform.shape).astype(np.float32)
    noise = noise / np.max(np.abs(noise)) * amplitude
    return waveform + noise


def clipping_distortion(waveform, max_percentile_threshold=40):
    """Simulate mobile phone clipping."""
    threshold = np.random.uniform(0, max_percentile_threshold)
    clip_val = np.percentile(np.abs(waveform), threshold)
    return np.clip(waveform, -clip_val, clip_val)


def augment(waveform):
    """Apply augmentations with random probabilities."""
    if np.random.random() < 0.5:
        waveform = time_stretch(waveform)
    if np.random.random() < 0.3:
        waveform = add_gaussian_noise(waveform)
    if np.random.random() < 0.2:
        waveform = clipping_distortion(waveform)
    return waveform
