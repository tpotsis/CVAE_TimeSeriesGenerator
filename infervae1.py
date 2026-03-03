#!/usr/bin/env python3
"""
infervae1.py

Inference script for the SliceVAE model trained by vae1.py.

Generation procedure:
- Sample z ~ N(0, I) of shape (Nslices, latent_dim).
- Decode each z into a slice (C, L) via the trained MLP decoder.
- Shuffle the generated slices and concatenate to form a long record.
- Repeat until the target duration is reached.
- De-normalize back to original units.

Produces identical evaluation artifacts as inferWPTSEi.py:
  - per-tap comparison.png  (time series, zoom, PDF, ACF, PSD)
  - per-tap report.txt      (metrics table + full time-series text)
  - crosscorr_zero.png      (zero-lag cross-correlation vs tap ID)
  - correlations.png        (stacked scatter panels)
  - generated_long.txt      (full generated multi-tap time series)
  - inference_config.json   (metadata)
"""

from __future__ import annotations

import os
import json
import math
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.signal import welch


# =============================================================================
# Hard-coded paths / IO
# =============================================================================
TPU_TXT_PATH = "/media/leonwang/WD9/Theodore/GenerateSeries/TPU_Pressures_112_025_0.txt"
CKPT_PATH = "outputCVAE/exp01_D6s_L0.256s_Z128_B0.001_K5000_LR0.0002/model.pt"  # EDIT ME

OUTDIR = "outputCVAE_infer6"
OUT_TXT_NAME = "generated_long.txt"

# Joint taps (overridden from experiment_config.json if available)
TAP_START = 1
TAP_END = 200

# Sampling frequency (overridden from experiment_config.json if available)
FS_HZ = 1000.0

# =============================================================================
# Inference settings
# =============================================================================
REFERENCE_DURATION_SEC = 6   # reference segment used to define restricted comparison
DISCARD_SEC = 0.0

SLICE_LEN_SEC = 0.256         # must match training

TARGET_DURATION_SEC = 30.0    # total generated duration

N_REPEATS = None              # auto-computed if None

SEED = 0
GPU_ID = 2
GEN_BATCH = 1024

# =============================================================================
# Evaluation / outputs
# =============================================================================
ACF_MAX_LAG_SEC = 0.5
REF_TAP_ID = 43

PDF_EXTRA_ENABLE = True
PDF_EXTRA_DISCARD_SEC = 0.0
PDF_EXTRA_TOTAL_DURATION_SEC = 30.0

EVA_ENABLE = True
EVA_SEGMENTS = 10
EVA_FCHOSED_POS = 0.78
EVA_FCHOSED_NEG = 0.78

OUT_TXT_NAME_PER_TAP = "report.txt"
OUT_XCORR_ZERO_LAG_PNG = "crosscorr_zero.png"
OUT_CORR_ALL_PNG = "correlations.png"

MODEL_LABEL = "VAE"   # label used in plots and reports


# =============================================================================
# Data utilities
# =============================================================================
def read_multi_tap_txt(path: str):
    """Read multi-tap TXT with header: t tap001 tap002 ..."""
    arr = np.loadtxt(path, skiprows=1)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("Expected at least 2 columns: t, tap001 ...")
    t = arr[:, 0].astype(np.float64)
    taps = arr[:, 1:].astype(np.float64)
    idx = np.argsort(t)
    return t[idx], taps[idx]


def slice_contiguous(U: np.ndarray, L: int) -> np.ndarray:
    """U: (N, C) → (Nslices, C, L) contiguous non-overlapping slices."""
    N, C = U.shape
    ns = N // L
    if ns < 1:
        raise ValueError(f"Not enough samples N={N} for slice length L={L}.")
    Uc = U[: ns * L, :]
    Y = Uc.reshape(ns, L, C).transpose(0, 2, 1).copy()
    return Y


# =============================================================================
# Metrics + plotting  (identical to inferWPTSEi.py, labels parameterised)
# =============================================================================
def moments_1to4(x: np.ndarray):
    x = np.asarray(x, dtype=np.float64)
    mu = x.mean()
    xc = x - mu
    var = (xc**2).mean()
    if var <= 0:
        return mu, var, np.nan, np.nan
    std = math.sqrt(var)
    skew = (xc**3).mean() / (std**3 + 1e-12)
    exkurt = (xc**4).mean() / (std**4 + 1e-12) - 3.0
    return mu, var, skew, exkurt


def autocorr_full_fft(x: np.ndarray):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    n = x.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    nfft = 1 << (2 * n - 1).bit_length()
    X = np.fft.rfft(x, n=nfft)
    ac = np.fft.irfft(X * np.conj(X), n=nfft)[:n].real
    return ac / (ac[0] + 1e-12)


def welch_psd_scipy(u: np.ndarray, fs: float, nblocks: int = 20):
    u = np.asarray(u, float).ravel()
    if u.size < 8 or not np.isfinite(fs) or fs <= 0:
        return None, None
    nblocks = max(1, int(nblocks))
    ncoh = int(np.round(u.size / nblocks))
    if ncoh < 8:
        return None, None
    noverlap = int(np.round(ncoh / 2))
    nfft = int(nblocks * ncoh)
    if nfft < ncoh:
        nfft = ncoh
    f, psd = welch(
        u - np.mean(u), fs=fs, nperseg=ncoh, noverlap=noverlap,
        nfft=nfft, window="boxcar", scaling="density",
    )
    return f, psd


def _zero_lag_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = int(min(a.size, b.size))
    if n < 2:
        return float("nan")
    a = a[:n] - float(np.mean(a[:n]))
    b = b[:n] - float(np.mean(b[:n]))
    den = float(np.sqrt(np.sum(a * a) * np.sum(b * b)) + 1e-12)
    return float(np.sum(a * b) / den)


def eva_single_peak_gumbel_pp(u: np.ndarray, seg: int, f_pos: float, f_neg: float):
    u = np.asarray(u, dtype=np.float64)
    n = u.size
    if seg < 2 or n < seg:
        raise ValueError(f"Invalid EVA settings: seg={seg}, n={n}")
    chunk = int(round(n / seg))
    lim = np.minimum(np.arange(1, seg + 1) * chunk, n).astype(int)
    sega = seg + 1.0
    k = np.arange(1, seg + 1, dtype=np.float64)
    pgum = -np.log(-np.log(k / sega))
    maxi = np.empty(seg, dtype=np.float64)
    mini = np.empty(seg, dtype=np.float64)
    maxi[0] = float(np.max(u[0:lim[0]]))
    mini[0] = float(np.min(u[0:lim[0]]))
    for j in range(1, seg):
        start = max(lim[j - 1] - 1, 0)
        end = lim[j]
        maxi[j] = float(np.max(u[start:end]))
        mini[j] = float(np.min(u[start:end]))
    maxd = np.sort(maxi)[::-1]
    mind = np.sort(mini)[::-1]
    a_max, b_max = np.polyfit(maxd, pgum, 1)
    a_min, b_min = np.polyfit(mind, pgum, 1)
    Un_max = -b_max / a_max
    an_max = 1.0 / a_max
    Un_min = -b_min / a_min
    an_min = 1.0 / a_min
    peakmaxd = float(Un_max - an_max * (np.log(-np.log(f_pos))))
    peakmind = float(Un_min - an_min * (np.log(-np.log(f_neg))))
    peakdd = peakmaxd if abs(peakmaxd) > abs(peakmind) else peakmind
    return {"peak": float(peakdd)}


def _tap_metrics_vector(u: np.ndarray, peak: float | None):
    mu, var, skew, exkurt = moments_1to4(u)
    std = float(np.sqrt(max(var, 0.0)))
    pk = float(peak) if peak is not None else float("nan")
    return np.array([float(mu), std, float(skew), float(exkurt), pk], dtype=np.float64)


def _linreg_metrics(x: np.ndarray, y: np.ndarray):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = np.isfinite(x) & np.isfinite(y)
    x = x[m]; y = y[m]
    if x.size < 2:
        return float("nan"), float("nan"), float("nan"), float("nan")
    a, b = np.polyfit(x, y, 1)
    yhat = a * x + b
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    nmse = ss_res / (float(np.var(y)) + 1e-12)
    return float(a), float(b), float(r2), float(nmse)


# ---- Plotting ----

def plot_per_tap_comparison(u_real, u_gen, u_full, fs, out_png, ac_max_lag_sec, title_prefix):
    u_real = np.asarray(u_real, dtype=np.float64)
    u_gen = np.asarray(u_gen, dtype=np.float64)
    u_full = None if u_full is None else np.asarray(u_full, dtype=np.float64)

    acR_full = autocorr_full_fft(u_real)
    acG_full = autocorr_full_fft(u_gen)
    acF_full = autocorr_full_fft(u_full) if (u_full is not None and u_full.size > 0) else None

    max_lag = int(round(ac_max_lag_sec * fs))
    max_lag = max(0, min(max_lag, acR_full.size - 1))
    acR = acR_full[: max_lag + 1]
    acG = acG_full[: max_lag + 1]
    acF = acF_full[: max_lag + 1] if acF_full is not None else None
    lags = np.arange(max_lag + 1) / fs

    dur_real = u_real.size / fs
    dur_gen = u_gen.size / fs

    fig = plt.figure(figsize=(16, 10))

    # 1. Time series
    ax1 = plt.subplot(3, 2, 1)
    t_real = np.arange(u_real.size) / fs
    ax1.plot(t_real, u_real, label=f"TPU_restricted ({dur_real:.1f}s)")
    t_gen = (np.arange(u_gen.size) / fs) + dur_real
    ax1.plot(t_gen, u_gen, label=f"{MODEL_LABEL} ({dur_gen:.1f}s)")
    ax1.set_title(f"{title_prefix} time series (concatenated)")
    ax1.set_xlabel("t (s)"); ax1.set_ylabel(r"$C_p$"); ax1.legend()

    # 2. Zoom 0-1 s
    axz = plt.subplot(3, 2, 2)
    n_zoom = int(min(u_real.size, u_gen.size, max(1, int(round(1.0 * fs)))))
    tz = np.arange(n_zoom) / fs
    axz.plot(tz, u_real[:n_zoom], label="TPU_restricted")
    axz.plot(tz, u_gen[:n_zoom], label=MODEL_LABEL)
    axz.set_title("Zoom: 0\u20131 s")
    axz.set_xlabel("t (s)"); axz.set_ylabel(r"$C_p$")
    axz.legend(); axz.grid(True, alpha=0.25)

    # 3. PDF (standardized)
    ax2 = plt.subplot(3, 2, 3)
    eps = 1e-12

    def _standardize(x):
        x = np.asarray(x, dtype=np.float64)
        mu = float(np.mean(x))
        rms = float(np.sqrt(np.mean((x - mu) ** 2)))
        rms = rms if rms > eps else eps
        return (x - mu) / rms

    uR = _standardize(u_real); uG = _standardize(u_gen)
    uF = _standardize(u_full) if (u_full is not None and u_full.size > 0) else None

    nb = 120
    all_pdf = [uR, uG] + ([uF] if uF is not None else [])
    vmin = float(min(np.min(a) for a in all_pdf))
    vmax = float(max(np.max(a) for a in all_pdf))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        vmin, vmax = -5.0, 5.0
    pad = 0.02 * (vmax - vmin)
    bins = np.linspace(vmin - pad, vmax + pad, nb + 1)

    hR, _ = np.histogram(uR, bins=bins, density=True)
    hG, _ = np.histogram(uG, bins=bins, density=True)
    hR = np.maximum(hR, eps); hG = np.maximum(hG, eps)
    xpdf = 0.5 * (bins[:-1] + bins[1:])
    ax2.plot(xpdf, hR, label="TPU_restricted")
    ax2.plot(xpdf, hG, label=MODEL_LABEL)
    if uF is not None:
        hF, _ = np.histogram(uF, bins=bins, density=True)
        hF = np.maximum(hF, eps)
        ax2.plot(xpdf, hF, label="TPU_full")
    ax2.set_title("PDF (standardized)")
    ax2.set_xlabel("standardized value: (x - mean) / RMS")
    ax2.set_ylabel("PDF"); ax2.legend()
    ax2.grid(True, alpha=0.25, which="both")

    # 4. ACF
    ax3 = plt.subplot(3, 2, 4)
    ax3.plot(lags, acR, label="TPU_restricted")
    ax3.plot(lags, acG, label=MODEL_LABEL)
    if acF is not None:
        ax3.plot(lags, acF, label="TPU_full")
    ax3.set_title(f"ACF (0\u2013{ac_max_lag_sec:.2f}s)")
    ax3.set_xlabel("lag (s)"); ax3.set_ylabel("Autocorrelation")
    ax3.legend(); ax3.grid(True, alpha=0.25)

    # 5. PSD
    ax4 = plt.subplot(3, 2, 5)
    min_len = min(u_real.size, u_gen.size)
    if u_full is not None and u_full.size > 0:
        min_len = min(min_len, u_full.size)
    f_real, psd_real = welch_psd_scipy(u_real[:min_len], fs, nblocks=20)
    f_gen, psd_gen = welch_psd_scipy(u_gen[:min_len], fs, nblocks=20)
    f_full, psd_full = (None, None)
    if u_full is not None and u_full.size > 0:
        f_full, psd_full = welch_psd_scipy(u_full[:min_len], fs, nblocks=20)
    if f_real is not None and psd_real is not None:
        var_real = np.var(u_real[:min_len])
        if var_real > 0:
            ax4.loglog(f_real, psd_real * f_real / var_real, label="TPU_restricted")
    if f_gen is not None and psd_gen is not None:
        var_gen = np.var(u_gen[:min_len])
        if var_gen > 0:
            ax4.loglog(f_gen, psd_gen * f_gen / var_gen, label=MODEL_LABEL)
    if f_full is not None and psd_full is not None:
        var_full = np.var(u_full[:min_len])
        if var_full > 0:
            ax4.loglog(f_full, psd_full * f_full / var_full, label="TPU_full")
    ax4.set_title("Normalized spectrum (Welch)")
    ax4.set_xlabel("Frequency (Hz)"); ax4.set_ylabel("f\u00b7PSD/var")
    ax4.legend(); ax4.grid(True, alpha=0.25, which="both")

    ax_empty = plt.subplot(3, 2, 6); ax_empty.set_axis_off()

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig.savefig(out_png, dpi=200); plt.close(fig)


def write_report_txt(tap_id, u_real, u_gen, u_full, fs, out_txt):
    u_real = np.asarray(u_real, dtype=np.float64)
    u_gen = np.asarray(u_gen, dtype=np.float64)
    u_full = None if u_full is None else np.asarray(u_full, dtype=np.float64)

    mR = moments_1to4(u_real)
    mG = moments_1to4(u_gen)
    mF = moments_1to4(u_full) if (u_full is not None and u_full.size > 0) else None

    peakR = peakG = peakF = None
    if EVA_ENABLE:
        try: peakR = eva_single_peak_gumbel_pp(u_real, EVA_SEGMENTS, EVA_FCHOSED_POS, EVA_FCHOSED_NEG)["peak"]
        except Exception: pass
        try: peakG = eva_single_peak_gumbel_pp(u_gen, EVA_SEGMENTS, EVA_FCHOSED_POS, EVA_FCHOSED_NEG)["peak"]
        except Exception: pass
        if u_full is not None and u_full.size > 0:
            try: peakF = eva_single_peak_gumbel_pp(u_full, EVA_SEGMENTS, EVA_FCHOSED_POS, EVA_FCHOSED_NEG)["peak"]
            except Exception: pass

    def pnan(p): return float(p) if p is not None else float("nan")
    vR = np.array([mR[0], mR[1], mR[2], mR[3], pnan(peakR)], dtype=np.float64)
    vG = np.array([mG[0], mG[1], mG[2], mG[3], pnan(peakG)], dtype=np.float64)
    vF = np.array([mF[0], mF[1], mF[2], mF[3], pnan(peakF)], dtype=np.float64) if mF is not None else np.full(5, np.nan)

    os.makedirs(os.path.dirname(out_txt) or ".", exist_ok=True)
    n_ts = int(max(u_gen.size, u_full.size if (u_full is not None and u_full.size > 0) else 0))
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(f"tap_id: {tap_id}\n")
        f.write(f"fs_hz: {fs}\n")
        f.write(f"n_real: {u_real.size}\n")
        f.write(f"n_gen: {u_gen.size}\n")
        if u_full is not None:
            f.write(f"n_full: {u_full.size}\n")
        f.write("\nmetrics: mean, var, skew, ex.kurt, peak\n")
        f.write("TPU_restricted: " + ", ".join(f"{x:.6g}" for x in vR.tolist()) + "\n")
        f.write(f"{MODEL_LABEL}: " + ", ".join(f"{x:.6g}" for x in vG.tolist()) + "\n")
        f.write("TPU_full     : " + ", ".join(f"{x:.6g}" for x in vF.tolist()) + "\n")
        f.write(f"\n# time(s)  {MODEL_LABEL}  TPU_full\n")
        for i in range(n_ts):
            ti = i / fs
            pg = u_gen[i] if i < u_gen.size else float("nan")
            pf = u_full[i] if (u_full is not None and i < u_full.size) else float("nan")
            f.write(f"{ti:.6f} {pg:.10g} {pf:.10g}\n")


def plot_zero_lag_xcorr(X_real, X_gen, X_full, tap_ids, ref_tap_id, out_png):
    by_index = {tid: i for i, tid in enumerate(tap_ids)}
    if ref_tap_id not in by_index:
        raise ValueError(f"Reference tap {ref_tap_id} not within tap range.")
    r = by_index[ref_tap_id]
    corr_real, corr_gen, corr_full = [], [], []
    for i, _tid in enumerate(tap_ids):
        corr_real.append(_zero_lag_corr(X_real[:, i], X_real[:, r]))
        corr_gen.append(_zero_lag_corr(X_gen[:, i], X_gen[:, r]))
        if X_full is not None:
            corr_full.append(_zero_lag_corr(X_full[:, i], X_full[:, r]))
    fig = plt.figure(figsize=(10, 5))
    ax = plt.subplot(1, 1, 1)
    ax.plot(tap_ids, corr_real, "-o", label="TPU_restricted", markersize=4)
    ax.plot(tap_ids, corr_gen, "-o", label=MODEL_LABEL, markersize=4)
    if X_full is not None:
        ax.plot(tap_ids, corr_full, "-o", label="TPU_full", markersize=4)
    ax.set_xlabel("Tap ID"); ax.set_ylabel("Zero-lag cross-correlation")
    ax.set_title(f"Zero-lag cross-correlation vs tap ID (reference tap {ref_tap_id})")
    ax.set_ylim(-1.05, 1.05); ax.grid(True, alpha=0.25); ax.legend()
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig.tight_layout(); fig.savefig(out_png, dpi=200, bbox_inches="tight"); plt.close(fig)


def _tap_group_color(tap_id: int) -> str:
    red_ranges = [(1,5),(21,25),(41,45),(61,65),(81,85),(101,105),(121,125),(141,145),(161,165),(181,185)]
    blue_ranges = [(11,15),(31,35),(51,55),(71,75),(91,95),(111,115),(131,135),(151,155),(171,175),(191,195)]
    for lo, hi in red_ranges:
        if lo <= tap_id <= hi:
            return "tab:red"
    for lo, hi in blue_ranges:
        if lo <= tap_id <= hi:
            return "tab:blue"
    return "tab:green"


def _make_corr_png_stacked(out_png: str, panels: list[dict], labels: list[str]) -> None:
    nrows = len(panels)
    fig = plt.figure(figsize=(22, 4.6 * nrows))
    for r, p in enumerate(panels):
        x_arr = p.get("x", None)
        y_arr = p.get("y", None)
        tap_ids = p.get("tap_ids", [])
        title = str(p.get("title", ""))
        x_label = str(p.get("x_label", ""))
        y_label = str(p.get("y_label", ""))
        if x_arr is not None: x_arr = np.asarray(x_arr, dtype=np.float64)
        if y_arr is not None: y_arr = np.asarray(y_arr, dtype=np.float64)
        y_text = 1.0 - (r / max(nrows, 1)) - 0.015
        fig.text(0.01, y_text, title, ha="left", va="top", fontsize=13, fontweight="bold")
        for i in range(5):
            ax = plt.subplot(nrows, 5, r * 5 + i + 1)
            if (x_arr is None or y_arr is None or x_arr.ndim != 2 or y_arr.ndim != 2
                    or x_arr.shape[0] < 2 or x_arr.shape[1] != 5 or y_arr.shape != x_arr.shape):
                ax.text(0.5, 0.5, "N/A", ha="center", va="center", transform=ax.transAxes)
                ax.set_axis_off(); continue
            xi = x_arr[:, i]; yi = y_arr[:, i]
            colors = [_tap_group_color(int(tid)) for tid in tap_ids] if tap_ids else "tab:blue"
            ax.scatter(xi, yi, s=38, c=colors, alpha=0.85, edgecolors="none")
            _, _, r2, nmse = _linreg_metrics(xi, yi)
            m = np.isfinite(xi) & np.isfinite(yi)
            if np.any(m):
                lo = float(np.min(np.concatenate([xi[m], yi[m]])))
                hi = float(np.max(np.concatenate([xi[m], yi[m]])))
                if lo == hi: lo -= 1.0; hi += 1.0
                pad_v = 0.05 * (hi - lo); lo -= pad_v; hi += pad_v
                ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
                ax.set_aspect("equal", adjustable="box")
                ax.plot([lo, hi], [lo, hi], color="tab:gray", linestyle="--", linewidth=1.2, alpha=0.6)
            ax.set_title(labels[i]); ax.set_xlabel(x_label); ax.set_ylabel(y_label)
            ax.grid(True, alpha=0.25)
            ax.text(0.02, 0.98, f"R\u00b2={r2:.3f}\nNMSE={nmse:.3g}", transform=ax.transAxes, va="top")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight"); plt.close(fig)


# =============================================================================
# Model definition (must match vae1.py exactly)
# =============================================================================
class ConvEncoder(nn.Module):
    def __init__(self, C: int, hidden: int, latent_dim: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(C, hidden, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc_mu = nn.Linear(hidden, latent_dim)
        self.fc_logvar = nn.Linear(hidden, latent_dim)

    def forward(self, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.conv(y).squeeze(-1)
        mu = self.fc_mu(h)
        log_var = self.fc_logvar(h)
        return mu, log_var


class AffineBlock(nn.Module):
    def __init__(self, dim: int, use_bn: bool = True):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.bn = nn.BatchNorm1d(dim) if use_bn else nn.Identity()
        self.to_scale = nn.Linear(dim, dim)
        self.to_shift = nn.Linear(dim, dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(h))
        h = F.relu(self.fc2(h))
        h = self.bn(h)
        scale = self.to_scale(h)
        shift = self.to_shift(h)
        h = h * (1.0 + 0.1 * torch.tanh(scale)) + shift
        return h


class MLPDecoder(nn.Module):
    def __init__(self, C: int, L: int, latent_dim: int, hidden_dim: int, num_blocks: int):
        super().__init__()
        self.C = int(C)
        self.L = int(L)
        self.inp = nn.Linear(latent_dim, hidden_dim)
        self.blocks = nn.ModuleList([AffineBlock(hidden_dim, use_bn=True) for _ in range(num_blocks)])
        self.out = nn.Linear(hidden_dim, self.C * self.L)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.inp(z))
        for blk in self.blocks:
            h = blk(h)
        return self.out(h).view(-1, self.C, self.L)


class SliceVAE(nn.Module):
    def __init__(self, C: int, L: int, latent_dim: int, enc_hidden: int, dec_hidden: int, num_blocks: int):
        super().__init__()
        self.encoder = ConvEncoder(C=C, hidden=enc_hidden, latent_dim=latent_dim)
        self.decoder = MLPDecoder(C=C, L=L, latent_dim=latent_dim, hidden_dim=dec_hidden, num_blocks=num_blocks)
        self.latent_dim = latent_dim

    @staticmethod
    def reparameterize(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + std * eps

    def forward(self, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, log_var = self.encoder(y)
        z = self.reparameterize(mu, log_var)
        y_hat = self.decoder(z)
        return y_hat, mu, log_var


# =============================================================================
# Load model
# =============================================================================
def load_model_from_ckpt(ckpt_path: str, device: torch.device) -> tuple[SliceVAE, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt.get("cfg", {})
    C = int(cfg["C_channels"])
    L = int(cfg["L_samples"])
    latent_dim = int(cfg["latent_dim"])
    enc_hidden = int(cfg["enc_hidden"])
    dec_hidden = int(cfg["dec_hidden"])
    num_blocks = int(cfg["num_blocks"])

    model = SliceVAE(C=C, L=L, latent_dim=latent_dim,
                     enc_hidden=enc_hidden, dec_hidden=dec_hidden, num_blocks=num_blocks)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, cfg


def _resolve_path(p: str) -> str:
    p = str(p)
    if os.path.isabs(p):
        return p
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(here, p))


def _load_experiment_config(exp_dir: str) -> dict | None:
    cfg_path = os.path.join(exp_dir, "experiment_config.json")
    if not os.path.isfile(cfg_path):
        return None
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


# =============================================================================
# Generation: sample z ~ N(0,I) → decode → slices
# =============================================================================
@torch.no_grad()
def generate_slices_vae(
    decoder: MLPDecoder,
    n_slices: int,
    latent_dim: int,
    device: torch.device,
    gen_batch: int,
    seed: int,
) -> np.ndarray:
    """
    Sample z ~ N(0, I) and decode each into a slice.
    Returns: Yhat (n_slices, C, L) numpy float32
    """
    rng = np.random.RandomState(seed)
    out = []
    for s in range(0, n_slices, gen_batch):
        e = min(n_slices, s + gen_batch)
        b = e - s
        z_np = rng.randn(b, latent_dim).astype(np.float32)
        zt = torch.tensor(z_np, dtype=torch.float32, device=device)
        yh = decoder(zt).detach().cpu().numpy().astype(np.float32)
        out.append(yh)
    return np.concatenate(out, axis=0)


# =============================================================================
# Main
# =============================================================================
def main():
    os.makedirs(OUTDIR, exist_ok=True)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device(f"cuda:{GPU_ID}") if torch.cuda.is_available() else torch.device("cpu")
    ckpt_path = _resolve_path(CKPT_PATH)
    model, mcfg = load_model_from_ckpt(ckpt_path, device=device)

    # Auto-override from experiment_config.json
    exp_dir = os.path.dirname(ckpt_path)
    exp_cfg = _load_experiment_config(exp_dir)
    if exp_cfg is not None and isinstance(exp_cfg, dict):
        constants = exp_cfg.get("constants", {}) if isinstance(exp_cfg.get("constants", {}), dict) else {}
        derived = exp_cfg.get("derived", {}) if isinstance(exp_cfg.get("derived", {}), dict) else {}
        norm = derived.get("normalization", {}) if isinstance(derived.get("normalization", {}), dict) else {}

        tpu_txt_path = str(constants.get("TPU_TXT_PATH", TPU_TXT_PATH))
        tap_start = int(constants.get("TAP_START", TAP_START))
        tap_end = int(constants.get("TAP_END", TAP_END))
        fs = float(constants.get("FS_HZ", FS_HZ))
        discard_sec = float(constants.get("DISCARD_SEC", DISCARD_SEC))
        mu_saved = norm.get("mu_per_channel", None)
        std_saved = norm.get("std_per_channel", None)
    else:
        tpu_txt_path = str(TPU_TXT_PATH)
        tap_start = int(TAP_START)
        tap_end = int(TAP_END)
        fs = float(FS_HZ)
        discard_sec = float(DISCARD_SEC)
        mu_saved = None
        std_saved = None

    # Load reference data
    _, taps_all = read_multi_tap_txt(tpu_txt_path)
    n_taps_total = taps_all.shape[1]
    if tap_start < 1 or tap_end < tap_start or tap_end > n_taps_total:
        raise ValueError(f"Invalid tap range {tap_start}..{tap_end} (available 1..{n_taps_total})")

    n_ref = int(round(REFERENCE_DURATION_SEC * fs))
    n_ref = min(n_ref, taps_all.shape[0])
    U = taps_all[:n_ref, (tap_start - 1):tap_end].copy()

    if discard_sec and float(discard_sec) > 0.0:
        n_dis = int(round(discard_sec * fs))
        if n_dis >= U.shape[0]:
            raise ValueError("DISCARD_SEC discards all reference samples.")
        U = U[n_dis:, :]

    N, C = U.shape

    L = int(mcfg["L_samples"])
    if L < 1:
        raise ValueError(f"Invalid L_samples in checkpoint: {L}")
    L_from_sec = int(round(SLICE_LEN_SEC * fs))
    if L_from_sec != L:
        raise ValueError(f"SLICE_LEN_SEC implies L={L_from_sec}, but model expects L={L}.")

    C_expected = int(mcfg["C_channels"])
    if C != C_expected:
        raise ValueError(
            f"Channel mismatch: data slice has C={C} (taps {tap_start}..{tap_end}) "
            f"but checkpoint expects C_channels={C_expected}."
        )

    latent_dim = int(mcfg["latent_dim"])

    # Normalization (prefer saved)
    if mu_saved is not None and std_saved is not None:
        mu = np.asarray(mu_saved, dtype=np.float64).reshape(-1)
        std = np.asarray(std_saved, dtype=np.float64).reshape(-1) + 1e-8
        if mu.size != C or std.size != C:
            raise ValueError(f"Saved normalization wrong size: mu {mu.size}, std {std.size}, expected C={C}")
    else:
        mu = U.mean(axis=0)
        std = U.std(axis=0) + 1e-8

    # Determine how many slices per repeat and how many repeats
    Ns_ref = N // L   # number of slices in the reference segment
    per_repeat_samples = Ns_ref * L
    target_samples = int(round(TARGET_DURATION_SEC * fs))
    if N_REPEATS is None:
        n_repeats = int(math.ceil(target_samples / max(per_repeat_samples, 1)))
    else:
        n_repeats = int(N_REPEATS)

    print(f"Device: {device}")
    print(f"Reference: N={N} samples, C={C} (taps {tap_start}..{tap_end}), L={L}, Nslices_ref={Ns_ref}")
    print(f"Latent dim: {latent_dim}")
    print(f"Per-repeat length: {per_repeat_samples} samples = {per_repeat_samples/fs:.3f} sec")
    print(f"Target: {target_samples} samples = {target_samples/fs:.3f} sec")
    print(f"Repeats: {n_repeats}")

    # Generate
    chunks = []
    base_seed = SEED
    for r in range(n_repeats):
        Y_gen = generate_slices_vae(
            decoder=model.decoder,
            n_slices=Ns_ref,
            latent_dim=latent_dim,
            device=device,
            gen_batch=GEN_BATCH,
            seed=base_seed + 1000 * r,
        )  # (Ns_ref, C, L)

        # Shuffle slice order
        perm = np.random.RandomState(base_seed + 9999 + r).permutation(Ns_ref)
        Y_gen = Y_gen[perm]

        # Concat slices → (Ns_ref*L, C)
        U_long_n = Y_gen.transpose(0, 2, 1).reshape(Ns_ref * L, C)
        chunks.append(U_long_n)

    U_out_n = np.vstack(chunks)

    # Trim to exact target length
    if U_out_n.shape[0] > target_samples:
        U_out_n = U_out_n[:target_samples]

    # De-normalize
    U_out = U_out_n * std[None, :] + mu[None, :]

    # -------------------------------------------------------------------------
    # Build TPU_restricted and TPU_full for comparisons
    # -------------------------------------------------------------------------
    tap_ids = list(range(tap_start, tap_end + 1))

    if exp_cfg is not None and isinstance(exp_cfg, dict) and "total_duration_sec" in exp_cfg:
        total_duration_sec = float(exp_cfg["total_duration_sec"])
    else:
        total_duration_sec = float(U.shape[0] / fs)

    n_use = int(round(total_duration_sec * fs))
    n_use = min(n_use, taps_all.shape[0])
    U_real = taps_all[:n_use, (tap_start - 1):tap_end].copy()
    if discard_sec and float(discard_sec) > 0.0:
        n_dis_r = int(round(discard_sec * fs))
        U_real = U_real[n_dis_r:, :] if n_dis_r < U_real.shape[0] else np.zeros((0, C))

    U_full = None
    if PDF_EXTRA_ENABLE and PDF_EXTRA_TOTAL_DURATION_SEC is not None:
        n2 = int(round(float(PDF_EXTRA_TOTAL_DURATION_SEC) * fs))
        n2 = min(n2, taps_all.shape[0])
        U2 = taps_all[:n2, (tap_start - 1):tap_end].copy()
        if PDF_EXTRA_DISCARD_SEC and float(PDF_EXTRA_DISCARD_SEC) > 0.0:
            n_dis2 = int(round(float(PDF_EXTRA_DISCARD_SEC) * fs))
            U2 = U2[n_dis2:, :] if n_dis2 < U2.shape[0] else np.zeros((0, C))
        U_full = U2 if U2.size > 0 else None

    U_gen = U_out.copy()

    # Save generated series TXT
    t = np.arange(U_gen.shape[0], dtype=np.float64) / fs
    out_path = os.path.join(OUTDIR, OUT_TXT_NAME)
    header = "t " + " ".join([f"tap{(tap_start+i):03d}" for i in range(C)])
    data = np.column_stack([t, U_gen.astype(np.float64)])
    np.savetxt(out_path, data, header=header, comments="", fmt="%.9e")
    print(f"\nSaved: {out_path}")

    # -------------------------------------------------------------------------
    # Per-tap evaluation artifacts
    # -------------------------------------------------------------------------
    if U_real.size > 0:
        metrics_rows = []
        for j, tap_id in enumerate(tap_ids):
            tap_dir = os.path.join(OUTDIR, f"tap_{tap_id:03d}")
            os.makedirs(tap_dir, exist_ok=True)

            out_png = os.path.join(tap_dir, "comparison.png")
            u_full_t = U_full[:, j] if (U_full is not None and U_full.shape[0] > 0) else None
            plot_per_tap_comparison(
                u_real=U_real[:, j], u_gen=U_gen[:, j], u_full=u_full_t,
                fs=fs, out_png=out_png, ac_max_lag_sec=ACF_MAX_LAG_SEC,
                title_prefix=f"Tap {tap_id}",
            )

            out_txt = os.path.join(tap_dir, OUT_TXT_NAME_PER_TAP)
            write_report_txt(tap_id, U_real[:, j], U_gen[:, j], u_full_t, fs, out_txt)

            peakR = peakG = peakF = None
            if EVA_ENABLE:
                try: peakR = eva_single_peak_gumbel_pp(U_real[:, j], EVA_SEGMENTS, EVA_FCHOSED_POS, EVA_FCHOSED_NEG)["peak"]
                except Exception: pass
                try: peakG = eva_single_peak_gumbel_pp(U_gen[:, j], EVA_SEGMENTS, EVA_FCHOSED_POS, EVA_FCHOSED_NEG)["peak"]
                except Exception: pass
                if u_full_t is not None and u_full_t.size > 0:
                    try: peakF = eva_single_peak_gumbel_pp(u_full_t, EVA_SEGMENTS, EVA_FCHOSED_POS, EVA_FCHOSED_NEG)["peak"]
                    except Exception: pass

            metrics_rows.append({
                "tap_id": tap_id,
                "real": _tap_metrics_vector(U_real[:, j], peakR),
                "gen": _tap_metrics_vector(U_gen[:, j], peakG),
                "extra": _tap_metrics_vector(u_full_t, peakF) if (u_full_t is not None and u_full_t.size > 0) else None,
            })

        # Cross-correlation summary
        out_xcorr = os.path.join(OUTDIR, OUT_XCORR_ZERO_LAG_PNG)
        plot_zero_lag_xcorr(U_real, U_gen, U_full, tap_ids, REF_TAP_ID, out_xcorr)

        # Correlations.png
        have_extra = [r for r in metrics_rows if r.get("extra") is not None]
        have_all = [r for r in metrics_rows if r.get("real") is not None and r.get("gen") is not None]
        labels = ["Mean", "Std", "Skew", "Kurt", "Peak"]

        X_extra = Y_gen_m = Y_real_m = None
        tap_ids_extra: list[int] = []
        if have_extra:
            X_extra = np.stack([r["extra"] for r in have_extra], axis=0)
            Y_gen_m = np.stack([r["gen"] for r in have_extra], axis=0)
            Y_real_m = np.stack([r["real"] for r in have_extra], axis=0)
            tap_ids_extra = [int(r["tap_id"]) for r in have_extra]

        X_real_m2 = Y_gen_m2 = None
        tap_ids_all: list[int] = []
        if have_all:
            X_real_m2 = np.stack([r["real"] for r in have_all], axis=0)
            Y_gen_m2 = np.stack([r["gen"] for r in have_all], axis=0)
            tap_ids_all = [int(r["tap_id"]) for r in have_all]

        panels = [
            {
                "title": f"Correlation: {MODEL_LABEL} vs TPU_Full (per tap)",
                "x": X_extra, "y": Y_gen_m, "tap_ids": tap_ids_extra,
                "x_label": "TPU_Full", "y_label": MODEL_LABEL,
            },
            {
                "title": "Correlation: TPU_Restricted vs TPU_Full (per tap)",
                "x": X_extra, "y": Y_real_m, "tap_ids": tap_ids_extra,
                "x_label": "TPU_Full", "y_label": "TPU_Restricted",
            },
            {
                "title": f"Correlation: {MODEL_LABEL} vs TPU_Restricted (per tap)",
                "x": X_real_m2, "y": Y_gen_m2, "tap_ids": tap_ids_all,
                "x_label": "TPU_Restricted", "y_label": MODEL_LABEL,
            },
        ]
        _make_corr_png_stacked(os.path.join(OUTDIR, OUT_CORR_ALL_PNG), panels, labels)
    else:
        print("Warning: TPU_restricted segment is empty; skipping per-tap evaluation outputs.")

    # Save metadata
    meta = {
        "ckpt_path": ckpt_path,
        "tpu_txt_path": tpu_txt_path,
        "tap_start": tap_start,
        "tap_end": tap_end,
        "fs_hz": fs,
        "reference_duration_sec": REFERENCE_DURATION_SEC,
        "discard_sec": discard_sec,
        "slice_len_sec": SLICE_LEN_SEC,
        "target_duration_sec": TARGET_DURATION_SEC,
        "n_repeats": n_repeats,
        "per_repeat_samples": per_repeat_samples,
        "target_samples": target_samples,
        "latent_dim": latent_dim,
        "normalization": {"mu_per_channel": mu.tolist(), "std_per_channel": std.tolist()},
        "model_cfg": mcfg,
        "eval": {
            "total_duration_sec_restricted": total_duration_sec,
            "pdf_extra_enable": bool(PDF_EXTRA_ENABLE),
            "pdf_extra_total_duration_sec": PDF_EXTRA_TOTAL_DURATION_SEC,
        },
    }
    with open(os.path.join(OUTDIR, "inference_config.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved: {os.path.join(OUTDIR, 'inference_config.json')}")
    print("Done.")


if __name__ == "__main__":
    main()
