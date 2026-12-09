"""Unit tests for repaired 5-minute raw-BBI HRV (Hann-tapered Lomb-Scargle LF/HF & LFnu,
pair-only RMSSD/Poincare, coverage-gated SDNNi/SampEn, doubled-bin guard, and CLI/config wiring)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from garmin_code.garmin import GarminConfig
from garmin_code.garmin_hrv import ADVANCED_HRV, EPOCH_COLUMNS
from garmin_code.garmin_hrv_repaired import (
    hann_lombscargle_spectrum,
    repaired_block,
    repaired_epoch,
)
from shared_code.reader import DataContractError


def _synthetic_sinusoid_beats(duration_s: float = 298.0, mean_bbi: float = 850.0,
                              lf_amp: float = 40.0, hf_amp: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    """Generate physiological integrate-and-fire beat timestamps matching BBI exactly."""
    times, bbis = [0.0], []
    t = 0.0
    b0 = mean_bbi + lf_amp * np.sin(2 * np.pi * 0.10 * t) + hf_amp * np.sin(2 * np.pi * 0.25 * t)
    bbis.append(float(b0))
    while t < duration_s:
        b = mean_bbi + lf_amp * np.sin(2 * np.pi * 0.10 * t) + hf_amp * np.sin(2 * np.pi * 0.25 * t)
        t_next = t + b / 1000.0
        if t_next > duration_s:
            break
        times.append(t_next)
        bbis.append(float(b))
        t = t_next
    return np.asarray(times), np.asarray(bbis)


def _block_frame(bin_specs: list[tuple[int, np.ndarray, np.ndarray]]) -> tuple[pd.DataFrame, np.ndarray]:
    """Build a synthetic UTC-sorted selected DataFrame across multiple 5-min bins."""
    base = pd.Timestamp("2030-05-01 00:00:00")
    rows, bbis = [], []
    row_id = 0
    for bin_idx, t_s, x_ms in bin_specs:
        t0 = base + pd.Timedelta(minutes=5 * bin_idx)
        for ts, xv in zip(t_s, x_ms):
            rows.append({
                "participant_key": "PAZIENTI/FG91",
                "source_id": "src-repaired-test",
                "source_table": "bbi-(raw).csv",
                "source_row": row_id,
                "_utc": t0 + pd.to_timedelta(ts, unit="s"),
            })
            bbis.append(float(xv))
            row_id += 1
    df = pd.DataFrame(rows).sort_values("_utc").reset_index(drop=True)
    return df, np.asarray(bbis, dtype=float)


def test_hann_lombscargle_recovers_known_lf_hf_and_lfnu():
    t, x = _synthetic_sinusoid_beats(lf_amp=40.0, hf_amp=20.0)  # true power ratio = (40/20)^2 = 4.0, LFnu = 0.80
    sp = hann_lombscargle_spectrum(t, x)
    assert sp["LF_HF_ratio"] == pytest.approx(4.0, rel=0.10)
    assert sp["LFnu"] == pytest.approx(0.80, abs=0.03)


def test_repaired_epoch_survives_gaps_bursts_and_ectopics():
    rng = np.random.default_rng(12345)
    t_true, x_true = _synthetic_sinusoid_beats(lf_amp=35.0, hf_amp=25.0)  # true LF/HF = 1.96, LFnu = 0.662
    true_rmssd = float(np.sqrt(np.mean(np.diff(x_true) ** 2)))
    true_sdnn = float(np.std(x_true, ddof=1))

    # Drop 12% of beats + one 5-second burst gap + inject 2% ectopic spikes (+40%)
    keep = rng.random(len(x_true)) > 0.12
    keep[0] = keep[-1] = True
    keep &= ~((t_true >= 120.0) & (t_true <= 125.0))
    t_c, x_c = t_true[keep].copy(), x_true[keep].copy()
    ect = rng.random(len(x_c)) < 0.02
    ect[0] = ect[-1] = False
    x_c[ect] *= 1.45

    naive_rmssd = float(np.sqrt(np.mean(np.diff(x_c) ** 2)))
    ep = repaired_epoch(t_c, x_c, clock_tolerance_ms=50.0)

    # Naive RMSSD is severely inflated by ectopics/gaps, while repaired pair-only RMSSD stays accurate
    assert naive_rmssd > true_rmssd * 1.4
    assert ep["RMSSD"] == pytest.approx(true_rmssd, rel=0.12)
    assert ep["SDNN"] == pytest.approx(true_sdnn, rel=0.12)
    assert ep["LFnu"] == pytest.approx(35.0 ** 2 / (35.0 ** 2 + 25.0 ** 2), abs=0.06)
    assert np.isfinite(ep["SampEn"])
    assert ep["mean_hr_bpm"] == pytest.approx(60_000.0 / 850.0, rel=0.02)


def test_repaired_epoch_gates_long_gaps_and_low_coverage():
    t, x = _synthetic_sinusoid_beats()
    # Inject a 15-second gap (> 10 s max_gap gate)
    keep = ~((t >= 100.0) & (t <= 115.0))
    ep = repaired_epoch(t[keep], x[keep])
    assert np.isnan(ep["LF_HF_ratio"])
    assert np.isnan(ep["LFnu"])
    assert np.isnan(ep["SDNN"])
    # Pair-only RMSSD still computes cleanly on the unaffected adjacent pairs
    assert np.isfinite(ep["RMSSD"])


def test_repaired_block_requires_three_clean_epochs_and_drops_doubled_bins():
    t, x = _synthetic_sinusoid_beats(lf_amp=30.0, hf_amp=30.0)  # true LF/HF ~ 1.0, LFnu ~ 0.50
    cfg = GarminConfig(hrv_method="repaired_5min")

    # Only 2 clean bins -> block outputs stay NaN with insufficient_clean_epochs status
    df2, bbi2 = _block_frame([(0, t, x), (1, t, x)])
    res2, ev2 = repaired_block(df2, bbi2, cfg)
    assert np.isnan(res2["LF_HF_ratio"])
    assert np.isnan(res2["RMSSD"])
    assert res2["LF_HF_ratio_status"] == "insufficient_clean_epochs"
    assert res2["VLF_status"] == "not_estimated_in_5min"
    assert len(ev2) == 2

    # 3 clean bins + 1 doubled/ghost bin (interleaved second stream -> load ~ 2.0x > 1.05x)
    t_ghost = np.sort(np.r_[t, t + 0.37])
    x_ghost = np.full(len(t_ghost), 850.0)
    df4, bbi4 = _block_frame([(0, t, x), (1, t, x), (2, t, x), (3, t_ghost, x_ghost)])
    res4, ev4 = repaired_block(df4, bbi4, cfg)
    assert res4["hrv_spectral_epochs"] == 3  # doubled bin was dropped!
    assert res4["LF_HF_ratio_status"] == "ok"
    assert res4["LFnu"] == pytest.approx(0.50, abs=0.05)
    assert np.isfinite(res4["RMSSD"]) and np.isfinite(res4["SDNN"]) and np.isfinite(res4["SD2_SD1_ratio"])
    assert np.isfinite(res4["SampEn"]) and np.isfinite(res4["repaired_mean_hr_bpm"])
    assert np.isnan(res4["VLF"])
    # Evidence rows conform to EPOCH_COLUMNS (except hrv_block_start added by caller)
    required = set(EPOCH_COLUMNS) - {"hrv_block_start"}
    assert all(required <= set(row.keys()) for row in ev4)
    assert all(name in res4 for name in ADVANCED_HRV)


def test_config_method_hash_and_validation():
    nb = GarminConfig(hrv_method="notebook").method()
    seg = GarminConfig(hrv_method="segments").method()
    rep = GarminConfig(hrv_method="repaired_5min").method()
    assert "repaired_hrv" not in nb
    assert "repaired_hrv" not in seg
    assert "repaired_hrv" in rep
    assert len({nb["method_sha256"], seg["method_sha256"], rep["method_sha256"]}) == 3
    with pytest.raises(DataContractError):
        GarminConfig(hrv_method="invalid_method")
