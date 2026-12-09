"""Repaired 5-minute raw-BBI Garmin HRV (Hann-tapered Lomb-Scargle LF/HF & LFnu,
pair-only RMSSD/Poincare, coverage-gated 5-min SDNNi & SampEn, beat-derived HR).

Designed specifically for gapped wrist-PPG raw beat streams where >99.5% of 5-minute
windows contain short missing-beat gaps (median unbroken run 9-14 beats):
- Never reads Enhanced BBI (which invents synthetic long intervals across gaps).
- Never builds a synthetic cumsum(BBI) clock (which collapses gaps and injects fake HF).
- Never interpolates across gaps for spectral estimation (uses Hann-tapered Lomb-Scargle
  directly on true UTC timestamps, eliminating gap-rate drift and dropout confounding).
- Computes RMSSD, SDSD, pNN50, SD1 and SD2 strictly on true physiological adjacent
  screened beat pairs (|delta_UTC - BBI_next| <= hrv_clock_tolerance_ms).
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from scipy import signal

from .garmin_hrv import ADVANCED_HRV, band_power, entropy

MIN_BBI_MS = 300.0
MAX_BBI_MS = 2000.0
LOCAL_MEDIAN_WINDOW = 21
LOCAL_MEDIAN_PCT = 20.0
MIN_COVERAGE = 0.80
MAX_GAP_S = 10.0
MIN_SPAN_S = 240.0
MIN_SPECTRAL_BEATS = 120
MIN_ADJACENT_PAIRS = 20
MIN_CLEAN_EPOCHS = 3
FREQS_HZ = np.linspace(0.04, 0.40, 361)
ANGULAR_FREQS = 2.0 * np.pi * FREQS_HZ


def method():
    return {
        "method_id": "garmin-repaired-5min-raw-bbi-v1",
        "bbi_source": "raw BBI only; Enhanced BBI never read",
        "epoch_grid": "5-minute UTC bins inside each 6-hour block, aggregated by block median (requiring >= 3 clean epochs)",
        "beat_screen": f"physiological [{MIN_BBI_MS:g}, {MAX_BBI_MS:g}] ms and within +/-{LOCAL_MEDIAN_PCT:g}% of centred {LOCAL_MEDIAN_WINDOW}-beat rolling median",
        "time_domain_and_poincare": f"per 5-min bin on true adjacent screened beat pairs (|dUTC - BBI_next| <= hrv_clock_tolerance_ms, >= {MIN_ADJACENT_PAIRS} pairs): RMSSD, SDSD, pNN50, pNN20, SD1, SD2, SD2/SD1",
        "spectral_gate": f"beat coverage >= {MIN_COVERAGE:.2f}, max_gap <= {MAX_GAP_S:g} s, span >= {MIN_SPAN_S:g} s, n_beats >= {MIN_SPECTRAL_BEATS}",
        "spectral_estimator": "linear detrend on actual UTC + Hann taper over epoch span + Lomb-Scargle PSD (zero gap interpolation); LF 0.04-0.15 Hz, HF 0.15-0.40 Hz, LF/HF and bounded LFnu = LF/(LF+HF)",
        "sdnn": "5-minute SDNNi (sample std per gated 5-min epoch, removing 6-hour posture/circadian drift); block median",
        "entropy": "exact ApEn & SampEn (m=2, r=0.2*SD) on gated 5-min screened beat epochs; block median",
        "vlf": "null (5-min epochs cannot resolve 0.003-0.04 Hz VLF)",
        "beat_hr": "60000 / mean(screened BBI) per clean 5-min epoch -> block median and 10th percentile",
    }


def local_median_mask(bbi_ms: np.ndarray, window: int = LOCAL_MEDIAN_WINDOW, pct: float = LOCAL_MEDIAN_PCT) -> np.ndarray:
    """Centered rolling-median ectopic/motion screen."""
    s = pd.Series(bbi_ms, dtype=float)
    med = s.rolling(window=window, center=True, min_periods=5).median().to_numpy()
    return np.isfinite(med) & (med > 0) & (np.abs(bbi_ms - med) <= (pct / 100.0) * med)


def hann_lombscargle_spectrum(times_s: np.ndarray, bbi_ms: np.ndarray) -> dict[str, float]:
    """Detrended, Hann-tapered Lomb-Scargle spectral estimate on true UTC timestamps."""
    t = np.asarray(times_s, dtype=float)
    x = np.asarray(bbi_ms, dtype=float)
    keep = np.r_[True, np.diff(t) > 0]
    t, x = t[keep], x[keep]
    if len(t) < MIN_SPECTRAL_BEATS or (t[-1] - t[0]) < MIN_SPAN_S:
        return {"LF": np.nan, "HF": np.nan, "LF_HF_ratio": np.nan, "LFnu": np.nan}
    if np.all(x == x[0]):
        return {"LF": 0.0, "HF": 0.0, "LF_HF_ratio": np.nan, "LFnu": np.nan}
    slope, intercept = np.polyfit(t, x, 1)
    y = x - (slope * t + intercept)
    u = (t - t[0]) / (t[-1] - t[0])
    w = 0.5 * (1.0 - np.cos(2.0 * np.pi * u))
    pgram = signal.lombscargle(t, y * w, ANGULAR_FREQS, normalize=False)
    # Approximate one-sided PSD scaling (ms^2 / Hz); LF/HF and LFnu are strictly scale-invariant
    psd = 2.0 * pgram / max(1, len(y))
    lf = band_power(FREQS_HZ, psd, 0.04, 0.15)
    hf = band_power(FREQS_HZ, psd, 0.15, 0.40)
    lf_hf = lf / hf if hf > 0 else np.nan
    lfnu = lf / (lf + hf) if (lf + hf) > 0 else np.nan
    return {"LF": lf, "HF": hf, "LF_HF_ratio": lf_hf, "LFnu": lfnu}


def repaired_epoch(times_s: np.ndarray, bbi_ms: np.ndarray, *, clock_tolerance_ms: float = 50.0, compute_entropy: bool = True) -> dict[str, float]:
    """Evaluate one 5-minute bin of raw BBI on true UTC timestamps."""
    t_raw = np.asarray(times_s, dtype=float)
    x_raw = np.asarray(bbi_ms, dtype=float)
    out = {
        "n_beats_screened": 0, "n_adjacent_pairs": 0, "coverage": 0.0, "max_gap_s": 300.0,
        "SDNN": np.nan, "RMSSD": np.nan, "SDSD": np.nan,
        "NN50": np.nan, "pNN50": np.nan, "NN20": np.nan, "pNN20": np.nan,
        "SD1": np.nan, "SD2": np.nan, "SD2_SD1_ratio": np.nan,
        "VLF": np.nan, "LF": np.nan, "HF": np.nan, "LF_HF_ratio": np.nan, "LFnu": np.nan,
        "ApEn": np.nan, "SampEn": np.nan,
        "entropy_r_ms": np.nan, "entropy_matches_m": np.nan, "entropy_matches_m1": np.nan,
        "mean_hr_bpm": np.nan,
    }
    if len(x_raw) < 40:
        return out
    ok = np.isfinite(t_raw) & np.isfinite(x_raw) & (x_raw >= MIN_BBI_MS) & (x_raw <= MAX_BBI_MS)
    if ok.sum() < 40:
        return out
    t1, x1 = t_raw[ok], x_raw[ok]
    med_ok = local_median_mask(x1, LOCAL_MEDIAN_WINDOW, LOCAL_MEDIAN_PCT)
    t, x = t1[med_ok], x1[med_ok]
    if len(x) < 40:
        return out

    dt = np.diff(t)
    cov = float(x.sum() / 300_000.0)
    max_gap = float(np.max(dt)) if len(dt) else 300.0
    span = float(t[-1] - t[0])
    mean_bbi = float(np.mean(x))
    out["n_beats_screened"] = int(len(x))
    out["coverage"] = cov
    out["max_gap_s"] = max_gap
    out["mean_hr_bpm"] = 60_000.0 / mean_bbi if mean_bbi > 0 else np.nan

    # Pair-only time-domain & Poincare (true physiological adjacent screened beats)
    tol_s = clock_tolerance_ms / 1000.0 + 1e-12
    adj = (dt > 0) & (np.abs(dt - x[1:] / 1000.0) <= tol_s)
    n_adj = int(adj.sum())
    out["n_adjacent_pairs"] = n_adj
    if n_adj >= MIN_ADJACENT_PAIRS:
        first, second = x[:-1][adj], x[1:][adj]
        diff = second - first
        summ = second + first
        out["RMSSD"] = float(np.sqrt(np.mean(diff ** 2)))
        out["SDSD"] = float(np.std(diff, ddof=1))
        nn50 = int((np.abs(diff) > 50.0).sum())
        nn20 = int((np.abs(diff) > 20.0).sum())
        out["NN50"], out["NN20"] = float(nn50), float(nn20)
        out["pNN50"] = nn50 * 100.0 / n_adj
        out["pNN20"] = nn20 * 100.0 / n_adj
        sd1 = float(np.std(diff / np.sqrt(2.0), ddof=1))
        sd2 = float(np.std(summ / np.sqrt(2.0), ddof=1))
        out["SD1"], out["SD2"] = sd1, sd2
        out["SD2_SD1_ratio"] = sd2 / sd1 if sd1 > 0 else np.nan

    # Coverage-gated 5-min SDNNi, Hann-LS spectrum & SampEn/ApEn
    if cov >= MIN_COVERAGE and max_gap <= MAX_GAP_S and span >= MIN_SPAN_S and len(x) >= MIN_SPECTRAL_BEATS:
        out["SDNN"] = float(np.std(x, ddof=1))
        out.update(hann_lombscargle_spectrum(t, x))
        if compute_entropy:
            ent = entropy(x)
            out["ApEn"] = ent["ApEn"]
            out["SampEn"] = ent["SampEn"]
            out["entropy_r_ms"] = ent["entropy_r_ms"]
            out["entropy_matches_m"] = ent["entropy_matches_m"]
            out["entropy_matches_m1"] = ent["entropy_matches_m1"]

    return out


def repaired_block(selected: pd.DataFrame, bbi: np.ndarray, config) -> tuple[dict, list[dict]]:
    """Aggregate screened 5-min raw-BBI epochs over one 6-hour block.

    Returns a dict containing all standard HRV_FIELDS, ADVANCED_HRV, status/review/n_epochs
    columns, plus bounded LFnu and beat-derived HR descriptors, along with per-epoch evidence.
    """
    x_all = np.asarray(bbi, dtype=float)
    n_all = len(x_all)
    result = {
        "n_beats": n_all, "n_adjacent_pairs": 0,
        "SDNN": np.nan, "RMSSD": np.nan, "SDSD": np.nan,
        "NN50": np.nan, "pNN50": np.nan, "NN20": np.nan, "pNN20": np.nan,
        "LFnu": np.nan, "repaired_mean_hr_bpm": np.nan, "repaired_hr_p10_bpm": np.nan,
        "hrv_pairs_excluded": 0, "hrv_max_retained_gap_s": np.nan,
        "hrv_continuous_pairs": 0, "hrv_clock_mismatch_pairs": 0,
        "hrv_declared_gap_information": False,
        "hrv_segments": 0, "hrv_longest_segment_s": np.nan,
        "hrv_spectral_epochs": 0, "hrv_vlf_epochs": 0, "hrv_entropy_epochs": 0,
    }
    for name in ADVANCED_HRV:
        result[name] = np.nan
        result[f"{name}_review"] = False
        result[f"{name}_n_epochs"] = 0
        result[f"{name}_status"] = "insufficient_clean_epochs"
    result["VLF_status"] = "not_estimated_in_5min"

    if n_all == 0 or len(selected) == 0:
        return result, []

    utc_ns = selected["_utc"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    gaps_all = np.diff(utc_ns) / 1e9
    if len(gaps_all):
        result["hrv_max_retained_gap_s"] = float(np.max(gaps_all))

    bins = selected["_utc"].dt.floor("5min")
    unique_bins = bins.unique()
    ep_rows = []
    evidence = []

    for idx_b, b5 in enumerate(unique_bins, 1):
        mask = (bins == b5).to_numpy()
        part = selected.iloc[np.flatnonzero(mask)]
        xb = x_all[mask]
        if len(xb) < 40:
            continue
        # Guard against doubled-beat / ghost / squeezed-timestamp bins (> doubled_bin_ratio x 300 s)
        in_rng = xb[(xb >= 230.0) & (xb <= 1550.0)]
        if in_rng.sum() > getattr(config, "doubled_bin_ratio", 1.05) * 300_000.0:
            continue
        b5_ns = np.datetime64(b5, "ns").astype(np.int64)
        tb = (part["_utc"].to_numpy(dtype="datetime64[ns]").astype(np.int64) - b5_ns) / 1e9
        ep = repaired_epoch(tb, xb, clock_tolerance_ms=config.hrv_clock_tolerance_ms, compute_entropy=True)
        ep_rows.append(ep)
        if np.isfinite(ep["LF_HF_ratio"]) or np.isfinite(ep["RMSSD"]):
            evidence.append({
                "participant_key": part.iloc[0]["participant_key"],
                "kind": "repaired_5min", "segment": idx_b, "epoch": idx_b,
                "source_id": part.iloc[0]["source_id"], "source_table": part.iloc[0]["source_table"],
                "source_row_start": int(part.iloc[0]["source_row"]),
                "source_row_end_inclusive": int(part.iloc[-1]["source_row"]),
                "utc_start": part.iloc[0]["_utc"], "utc_end": part.iloc[-1]["_utc"],
                "analysis_start_utc": pd.Timestamp(b5), "analysis_end_utc": pd.Timestamp(b5) + pd.Timedelta(minutes=5),
                "duration_s": float(tb[-1] - tb[0]), "n_beats": int(ep["n_beats_screened"]),
                "bbi_sha256": hashlib.sha256(xb.astype("<f8").tobytes()).hexdigest(),
                "clock_mismatch_pairs": int(max(0, ep["n_beats_screened"] - 1 - ep["n_adjacent_pairs"])),
                "review": False, "status": "ok" if np.isfinite(ep["LF_HF_ratio"]) else "time_domain_only",
                "entropy_r_ms": ep["entropy_r_ms"],
                "entropy_matches_m": ep["entropy_matches_m"],
                "entropy_matches_m1": ep["entropy_matches_m1"],
                **{name: ep[name] for name in ADVANCED_HRV},
            })

    if not ep_rows:
        return result, evidence

    ep_df = pd.DataFrame(ep_rows)
    total_adj = int(ep_df["n_adjacent_pairs"].sum())
    result["n_adjacent_pairs"] = total_adj
    result["hrv_continuous_pairs"] = total_adj
    result["hrv_pairs_excluded"] = int(max(0, n_all - 1 - total_adj))
    result["hrv_segments"] = len(ep_df)
    result["hrv_spectral_epochs"] = int(ep_df["LF_HF_ratio"].notna().sum())
    result["hrv_entropy_epochs"] = int(ep_df["SampEn"].notna().sum())

    # Aggregate clean 5-min epochs by median (requiring >= MIN_CLEAN_EPOCHS)
    for col in ("SDNN", "RMSSD", "SDSD", "NN50", "pNN50", "NN20", "pNN20", "LFnu"):
        v = ep_df[col].dropna()
        if len(v) >= MIN_CLEAN_EPOCHS:
            result[col] = float(v.median())

    hr_v = ep_df["mean_hr_bpm"].dropna()
    if len(hr_v) >= MIN_CLEAN_EPOCHS:
        result["repaired_mean_hr_bpm"] = float(hr_v.median())
        result["repaired_hr_p10_bpm"] = float(hr_v.quantile(0.10))

    for name in ADVANCED_HRV:
        if name == "VLF":
            continue
        v = ep_df[name].dropna()
        result[f"{name}_n_epochs"] = int(len(v))
        if len(v) >= MIN_CLEAN_EPOCHS:
            result[name] = float(v.median())
            result[f"{name}_status"] = "ok"

    return result, evidence
