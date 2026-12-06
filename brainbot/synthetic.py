"""Seeded synthetic demo data generator for SSVR BrainBot.

Writes a demo CSV with four EEG-like channels (mixed sine components
plus noise, with a known spectral peak per channel and per class),
behavioral columns (eye opening, verbal response, motor response as
small integers), a discrete state label, and a numeric target derived
from the extracted features by a known formula. The demo needs no real
EEG data and is reproducible from the seed alone.

Design: 120 epochs of 2 seconds at 100 Hz. Each epoch belongs to one
of three classes; the class sets the dominant spectral peak of the
channels (theta 6 Hz, alpha 10 Hz, beta 20 Hz), so classification has
a real signal to find. The target is a linear combination of extracted
features plus small seeded noise, so regression has a knowable answer:
target = 2.0 * mean alpha power + 1.5 * mean spectral entropy
         - 0.8 * mean channel-pair correlation + noise.
"""

import numpy as np
import pandas as pd

from . import features as feat

FS = 100.0
EPOCH_SECONDS = 2.0
SAMPLES_PER_EPOCH = int(FS * EPOCH_SECONDS)
N_EPOCHS = 120
N_CHANNELS = 4
CLASS_PEAKS = {0: 6.0, 1: 10.0, 2: 20.0}


def generate_demo_csv(path, seed=42, n_epochs=N_EPOCHS):
    """Generate the demo CSV and return (path, n_epochs, n_samples)."""
    rng = np.random.default_rng(seed)
    rows = []
    t = np.arange(SAMPLES_PER_EPOCH) / FS
    for epoch in range(n_epochs):
        label = int(epoch % 3)
        peak = CLASS_PEAKS[label]
        epoch_rows = {
            "epoch": np.full(SAMPLES_PER_EPOCH, epoch),
            "time": t,
        }
        for ch in range(1, N_CHANNELS + 1):
            # Dominant peak for the class plus a shared secondary
            # component and a channel-specific component, plus noise.
            phase = rng.uniform(0, 2 * np.pi)
            channel_peak = peak + (ch - 1) * 0.5
            sig = (
                1.0 * np.sin(2 * np.pi * channel_peak * t + phase)
                + 0.4 * np.sin(2 * np.pi * 3.0 * t + rng.uniform(0, 2 * np.pi))
                + 0.3 * np.sin(2 * np.pi * (8.0 + ch) * t)
                + 0.5 * rng.standard_normal(SAMPLES_PER_EPOCH)
            )
            epoch_rows[f"ch{ch}"] = sig
        # Behavioral columns: small integers, mildly class-dependent.
        epoch_rows["eye_opening"] = np.full(
            SAMPLES_PER_EPOCH, int(rng.integers(1, 5))
        )
        epoch_rows["verbal_response"] = np.full(
            SAMPLES_PER_EPOCH, int(rng.integers(1, 6))
        )
        epoch_rows["motor_response"] = np.full(
            SAMPLES_PER_EPOCH, int(rng.integers(1, 7))
        )
        epoch_rows["label"] = np.full(SAMPLES_PER_EPOCH, label)
        rows.append(pd.DataFrame(epoch_rows))
    df = pd.concat(rows, ignore_index=True)
    # Placeholder so feature extraction can run; replaced below.
    df["target"] = 0.0
    # Target from the extracted features by the known formula above.
    frame, _labels, _targets = feat.extract_features(
        df,
        eeg_cols=[f"ch{i}" for i in range(1, N_CHANNELS + 1)],
        behavioral_cols=["eye_opening", "verbal_response", "motor_response"],
        fs=FS,
    )
    alpha_cols = [c for c in frame.columns if c.endswith("_alpha")]
    entropy_cols = [c for c in frame.columns if c.endswith("_entropy")]
    corr_cols = [c for c in frame.columns if c.endswith("_corr")]
    noise = rng.standard_normal(n_epochs) * 0.05
    target = (
        2.0 * frame[alpha_cols].mean(axis=1).to_numpy()
        + 1.5 * frame[entropy_cols].mean(axis=1).to_numpy()
        - 0.8 * frame[corr_cols].mean(axis=1).to_numpy()
        + noise
    )
    target_by_epoch = dict(enumerate(target))
    df["target"] = df["epoch"].map(target_by_epoch)
    df.to_csv(path, index=False)
    return path, n_epochs, len(df)
