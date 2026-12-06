"""Pure feature-extraction functions for SSVR BrainBot.

Every function here is pure: it takes numeric arrays and returns numbers.
Each one is unit-tested against synthetic signals with known answers (see
tests/test_features.py). Feature families follow the article: power spectrum
(envelope-based), entropy, complexity, and connectivity (phase-based).
"""

import numpy as np
from scipy import signal as _signal

# Standard EEG frequency bands in Hz, as used by the article's design.
BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


def power_spectrum(x, fs):
    """Welch power spectral density of a 1-D signal.

    Returns (freqs, psd). Welch's method is the article's stated approach
    for the power spectrum feature.
    """
    x = np.asarray(x, dtype=float)
    nperseg = min(256, len(x))
    freqs, psd = _signal.welch(x, fs=fs, nperseg=nperseg)
    return freqs, psd


def band_powers(x, fs):
    """Relative power in each standard EEG band plus the peak frequency.

    Band powers are fractions of total power, so they sum to at most 1
    (power above 45 Hz is excluded from the bands but counted in the
    total). Returns a dict with one entry per band plus "peak_freq".
    """
    freqs, psd = power_spectrum(x, fs)
    total = float(np.trapezoid(psd, freqs))
    out = {}
    for name, (lo, hi) in BANDS.items():
        mask = (freqs >= lo) & (freqs < hi)
        if total > 0 and np.any(mask):
            out[name] = float(np.trapezoid(psd[mask], freqs[mask]) / total)
        else:
            out[name] = 0.0
    out["peak_freq"] = float(freqs[int(np.argmax(psd))])
    return out


def spectral_entropy(x, fs):
    """Normalized Shannon entropy of the power spectrum, in [0, 1].

    A pure sine has low spectral entropy (power concentrated at one
    frequency); white noise has entropy near 1 (power spread evenly).
    """
    freqs, psd = power_spectrum(x, fs)
    total = psd.sum()
    if total <= 0:
        return 0.0
    p = psd / total
    p = p[p > 0]
    if len(p) < 2:
        return 0.0
    return float(-np.sum(p * np.log2(p)) / np.log2(len(p)))


def hjorth(x):
    """Hjorth mobility and complexity of a 1-D signal.

    Mobility is the standard deviation of the first derivative relative
    to the signal; complexity compares the mobility of the derivative
    to the mobility of the signal. Returns (mobility, complexity).
    """
    x = np.asarray(x, dtype=float)
    d1 = np.diff(x)
    d2 = np.diff(d1)
    var0 = float(np.var(x))
    var1 = float(np.var(d1))
    var2 = float(np.var(d2))
    if var0 <= 0:
        return 0.0, 0.0
    mobility = float(np.sqrt(var1 / var0))
    if var1 <= 0 or mobility <= 0:
        return mobility, 0.0
    complexity = float(np.sqrt(var2 / var1) / mobility)
    return mobility, complexity


def lempel_ziv_complexity(x):
    """Lempel-Ziv (LZ76) complexity of a median-binarized signal.

    The signal is binarized at its median, then the number of distinct
    substrings is counted. Normalized by n / log2(n) so values are
    comparable across lengths. A regular signal scores low; noise
    scores near 1.
    """
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return 0.0
    binary = (x > np.median(x)).astype(int)
    text = "".join(str(b) for b in binary)
    n = len(text)
    complexity = 0
    i = 0
    while i < n:
        k = 1
        while i + k <= n and text[i:i + k] in text[:i]:
            k += 1
        complexity += 1
        i += k
    if n <= 1:
        return 0.0
    return float(complexity / (n / np.log2(n)))


def connectivity(x, y, fs):
    """Connectivity between two channels: Pearson correlation and PLV.

    Returns (correlation, phase_locking_value). Two identical channels
    give correlation 1 and PLV 1; two independent noise channels give
    values near 0. PLV is computed from the Hilbert phase difference.
    The fs argument is kept for a uniform feature API; PLV does not
    depend on the sampling rate.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) != len(y) or len(x) < 2:
        return 0.0, 0.0
    if np.std(x) == 0 or np.std(y) == 0:
        return 0.0, 0.0
    corr = float(np.corrcoef(x, y)[0, 1])
    phase_x = np.angle(_signal.hilbert(x))
    phase_y = np.angle(_signal.hilbert(y))
    plv = float(np.abs(np.mean(np.exp(1j * (phase_x - phase_y)))))
    return corr, plv


def extract_epoch_features(epoch_df, eeg_cols, fs, selected=None):
    """Extract all selected features for one epoch (a DataFrame of samples).

    selected is a set drawn from {"power", "entropy", "complexity",
    "connectivity"}; None means all four. Returns a flat dict of
    feature name -> value. Feature names are prefixed by channel or
    channel pair, for example "ch1_alpha" or "ch1_ch2_corr".
    """
    if selected is None:
        selected = {"power", "entropy", "complexity", "connectivity"}
    feats = {}
    for col in eeg_cols:
        x = epoch_df[col].to_numpy(dtype=float)
        if "power" in selected:
            for name, value in band_powers(x, fs).items():
                feats[f"{col}_{name}"] = value
        if "entropy" in selected:
            feats[f"{col}_entropy"] = spectral_entropy(x, fs)
        if "complexity" in selected:
            mobility, complexity = hjorth(x)
            feats[f"{col}_hjorth_mobility"] = mobility
            feats[f"{col}_hjorth_complexity"] = complexity
            feats[f"{col}_lz_complexity"] = lempel_ziv_complexity(x)
    if "connectivity" in selected:
        for i in range(len(eeg_cols)):
            for j in range(i + 1, len(eeg_cols)):
                x = epoch_df[eeg_cols[i]].to_numpy(dtype=float)
                y = epoch_df[eeg_cols[j]].to_numpy(dtype=float)
                corr, plv = connectivity(x, y, fs)
                feats[f"{eeg_cols[i]}_{eeg_cols[j]}_corr"] = corr
                feats[f"{eeg_cols[i]}_{eeg_cols[j]}_plv"] = plv
    return feats


def extract_features(df, eeg_cols, behavioral_cols, epoch_col="epoch",
                     label_col="label", target_col="target", fs=100.0,
                     selected=None):
    """Extract a feature frame from a loaded CSV DataFrame.

    The CSV holds one row per time sample, grouped into epochs by
    epoch_col. Returns (feature_frame, labels, targets) where the
    feature frame has one row per epoch, labels is the discrete state
    per epoch, and targets is the numeric value per epoch. Behavioral
    columns are averaged within each epoch.
    """
    rows = []
    labels = []
    targets = []
    for _epoch, group in df.groupby(epoch_col, sort=True):
        feats = extract_epoch_features(group, eeg_cols, fs, selected)
        for col in behavioral_cols:
            feats[f"behav_{col}"] = float(group[col].mean())
        rows.append(feats)
        labels.append(group[label_col].iloc[0])
        targets.append(float(group[target_col].mean()))
    import pandas as pd
    frame = pd.DataFrame(rows)
    return frame, np.array(labels), np.array(targets, dtype=float)
