"""
On-the-fly audio augmentation pipeline for Kikuyu ASR training.
"""

from audiomentations import Compose, AddGaussianNoise, TimeStretch, ClippingDistortion


augment = Compose([
    TimeStretch(
        min_rate=0.9,
        max_rate=1.1,
        leave_length_unchanged=True,
        p=0.5,
    ),
    AddGaussianNoise(
        min_amplitude=0.001,
        max_amplitude=0.015,
        p=0.3,
    ),
    ClippingDistortion(
        min_percentile_threshold=0,
        max_percentile_threshold=40,
        p=0.2,
    ),
])
