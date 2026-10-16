"""Log band-power features, used as a non-REVE baseline for the AASD analyses."""

import numpy as np
from scipy.signal import welch

from Encoder.reve_preprocessing import TARGET_HZ


BANDS_HZ = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 64),
}


def log_band_power(windows, sampling_hz=TARGET_HZ):
    """Return ``(windows, channels, bands)`` log Welch power for :data:`BANDS_HZ`."""
    freqs, pxx = welch(np.asarray(windows), fs=sampling_hz, nperseg=sampling_hz, axis=-1)
    power = np.stack(
        [pxx[..., (freqs >= low) & (freqs < high)].mean(-1) for low, high in BANDS_HZ.values()],
        axis=-1,
    )
    return np.log(power + 1e-12).astype(np.float32)
