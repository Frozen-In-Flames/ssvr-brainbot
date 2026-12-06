"""Feature unit tests (proof P2): known synthetic signals, known answers."""

import numpy as np
import pytest

from brainbot import features as feat

FS = 100.0


def _sine(freq, seconds=4.0, phase=0.0):
    t = np.arange(int(FS * seconds)) / FS
    return np.sin(2 * np.pi * freq * t + phase)


def test_power_spectrum_peak_at_known_frequency():
    """A pure 10 Hz sine must show its power-spectrum peak at 10 Hz."""
    x = _sine(10.0)
    powers = feat.band_powers(x, FS)
    assert powers["peak_freq"] == pytest.approx(10.0, abs=1.0)
    assert powers["alpha"] > 0.8
    assert powers["theta"] < 0.05
    assert powers["beta"] < 0.05


def test_band_powers_sum_to_at_most_one():
    x = _sine(6.0) + 0.5 * _sine(20.0, phase=1.0)
    powers = feat.band_powers(x, FS)
    total = sum(powers[b] for b in feat.BANDS)
    assert 0.0 < total <= 1.0 + 1e-9


def test_identical_channels_connectivity_near_one():
    """Two identical channels: correlation 1 and PLV 1."""
    x = _sine(10.0)
    corr, plv = feat.connectivity(x, x, FS)
    assert corr == pytest.approx(1.0, abs=1e-9)
    assert plv == pytest.approx(1.0, abs=1e-9)


def test_independent_noise_connectivity_near_zero():
    """Two independent noise channels: correlation and PLV near 0."""
    rng = np.random.default_rng(7)
    x = rng.standard_normal(400)
    y = rng.standard_normal(400)
    corr, plv = feat.connectivity(x, y, FS)
    assert abs(corr) < 0.2
    assert plv < 0.3


def test_spectral_entropy_sine_below_noise():
    """A pure sine has lower spectral entropy than white noise."""
    rng = np.random.default_rng(7)
    sine_entropy = feat.spectral_entropy(_sine(10.0), FS)
    noise_entropy = feat.spectral_entropy(rng.standard_normal(400), FS)
    assert sine_entropy < 0.3
    assert noise_entropy > 0.8
    assert sine_entropy < noise_entropy


def test_hjorth_complexity_noise_above_sine():
    """Noise is more complex than a pure sine by Hjorth complexity."""
    rng = np.random.default_rng(7)
    _mob_s, comp_s = feat.hjorth(_sine(10.0))
    _mob_n, comp_n = feat.hjorth(rng.standard_normal(400))
    assert comp_n > comp_s


def test_lempel_ziv_complexity_noise_above_sine():
    """Noise scores higher Lempel-Ziv complexity than a pure sine."""
    rng = np.random.default_rng(7)
    lz_sine = feat.lempel_ziv_complexity(_sine(10.0))
    lz_noise = feat.lempel_ziv_complexity(rng.standard_normal(400))
    assert lz_noise > lz_sine


def test_extract_epoch_features_returns_all_families():
    import pandas as pd
    rng = np.random.default_rng(3)
    df = pd.DataFrame({f"ch{i}": rng.standard_normal(200) for i in range(1, 5)})
    feats = feat.extract_epoch_features(df, ["ch1", "ch2", "ch3", "ch4"], FS)
    assert "ch1_alpha" in feats
    assert "ch1_entropy" in feats
    assert "ch1_hjorth_complexity" in feats
    assert "ch1_lz_complexity" in feats
    assert "ch1_ch2_corr" in feats
    assert "ch1_ch2_plv" in feats
    # 4 channels x (6 band values + entropy + 3 complexity) + 6 pairs x 2
    assert len(feats) == 4 * 10 + 6 * 2
