#!/usr/bin/env python3
"""
cvae1.py

TRAIN-ONLY script: Conditional Variational Autoencoder (cVAE) for multichannel
pressure-tap slices.

Conditioned on the same 4 per-channel moments as wptse1.py (mean, var, skew, kurt).

Architecture:
  Moments:  c = [mean(C), var(C), skew(C), kurt(C)]  →  (B, 4C)  hand-crafted
  Encoder:  1D-conv on y → flatten → concat with c → Linear → (μ, log_var)
  Sampling: z = μ + σ·ε   (reparameterization trick)
  Decoder:  [z, c] concatenated → AffineBlock MLP → ŷ ∈ R^{C×L}

Loss:
  L = L_rec(ŷ, y)  +  β · KL(q(z|y,c) ∥ N(0,I))

Inference (separate script):
  Compute moments from reference slices, sample z ~ N(0,I), decode [z, moments] → ŷ.

Saves per experiment:
  (a) model.pt
  (b) experiment_config.json
  (c) loss.txt
"""

from __future__ import annotations

import os
import json
import time
import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Hard-coded inputs
# =============================================================================
TPU_TXT_PATH = "/media/leonwang/WD9/Theodore/GenerateSeries/TPU_Pressures_162408_025_45.txt"

TAP_START = 1
TAP_END = 192

FS_HZ = 500.0

DISCARD_SEC = 0.0
TRAIN_START_SEC = 0.0
TRAIN_END_SEC = None

# --- cVAE training ---
BATCH = 256
LR = 2e-4
SEED = 0
TOTAL_OPTIMIZER_STEPS = 5000
PRINT_EVERY_STEPS = 10
LOSS_WRITE_EVERY_STEPS = 100

# Slice settings
SLICE_LEN_SEC = 0.256

# --- cVAE-specific ---
LATENT_DIM = 128
BETA_KL = 0.001

# Encoder (1D-conv backbone)
ENC_HIDDEN = 128

# Decoder (AffineBlock MLP)
DEC_HIDDEN = 128
NUM_BLOCKS = 4

GRAD_CLIP_NORM = 1.0
GPU_ID = 3

OUTROOT = "outputCVAE_162408_45"


# =============================================================================
# Experiment grid
# =============================================================================
EXPECTED_NUM_EXPERIMENTS = 2
TOTAL_DURATION_CHOICES_SEC = [6, 10]


@dataclass(frozen=True)
class ExperimentConfig:
    exp_id: int
    total_duration_sec: float
    slice_len_sec: float = SLICE_LEN_SEC
    batch: int = BATCH
    lr: float = LR
    seed: int = SEED
    total_optimizer_steps: int = TOTAL_OPTIMIZER_STEPS
    latent_dim: int = LATENT_DIM
    beta_kl: float = BETA_KL
    enc_hidden: int = ENC_HIDDEN
    dec_hidden: int = DEC_HIDDEN
    num_blocks: int = NUM_BLOCKS

    def tag(self) -> str:
        dtag = f"D{self.total_duration_sec:g}s"
        ltag = f"L{self.slice_len_sec:g}s"
        ztag = f"Z{self.latent_dim}"
        btag = f"B{self.beta_kl:g}"
        ktag = f"K{int(self.total_optimizer_steps)}"
        lrtag = f"LR{self.lr:g}"
        return f"exp{self.exp_id:02d}_{dtag}_{ltag}_{ztag}_{btag}_{ktag}_{lrtag}"


def build_experiment_grid() -> List[ExperimentConfig]:
    grid: List[ExperimentConfig] = []
    k = 1
    for dur in TOTAL_DURATION_CHOICES_SEC:
        grid.append(ExperimentConfig(exp_id=k, total_duration_sec=float(dur)))
        k += 1
    assert len(grid) == EXPECTED_NUM_EXPERIMENTS
    return grid


# =============================================================================
# Data utilities
# =============================================================================
def read_multi_tap_txt(path: str):
    arr = np.loadtxt(path, skiprows=1)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("Expected at least 2 columns: t, tap001 ...")
    t = arr[:, 0].astype(np.float64)
    taps = arr[:, 1:].astype(np.float64)
    idx = np.argsort(t)
    return t[idx], taps[idx]


def _slice_contiguous(U: np.ndarray, L: int) -> np.ndarray:
    N, C = U.shape
    ns = N // L
    if ns < 1:
        raise ValueError(f"Not enough samples N={N} for slice length L={L}.")
    Uc = U[: ns * L, :]
    Y = Uc.reshape(ns, L, C).transpose(0, 2, 1).copy()
    return Y


def _moments_4(y: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    y: (B, C, L)
    Returns moments: (B, 4*C) as [mean, var, skew, kurt] per channel, concatenated.
    Same as wptse1.py.
    """
    mu = y.mean(axis=2)  # (B,C)
    xc = y - mu[:, :, None]
    var = (xc ** 2).mean(axis=2) + eps  # (B,C)
    std = np.sqrt(var)
    z = xc / std[:, :, None]
    skew = (z ** 3).mean(axis=2)  # (B,C)
    kurt = (z ** 4).mean(axis=2)  # (B,C)
    feats = np.concatenate([mu, var, skew, kurt], axis=1)  # (B,4C)
    return feats.astype(np.float32)


# =============================================================================
# Model: Conditional VAE  (Encoder + Decoder, both conditioned on moments)
# =============================================================================

class CondConvEncoder(nn.Module):
    """
    Encoder conditioned on moments c ∈ R^{4C}.

    y (B,C,L) → 1D-conv → (B, enc_hidden)
    concat with c → (B, enc_hidden + 4C)
    → Linear → (B, enc_hidden)
    → fc_mu → μ  (B, latent_dim)
    → fc_logvar → log_var  (B, latent_dim)
    """
    def __init__(self, C: int, enc_hidden: int, latent_dim: int):
        super().__init__()
        self.cond_dim = 4 * C
        self.conv = nn.Sequential(
            nn.Conv1d(C, enc_hidden, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(enc_hidden, enc_hidden, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv1d(enc_hidden, enc_hidden, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(1),  # → (B, enc_hidden, 1)
        )
        self.fuse = nn.Sequential(
            nn.Linear(enc_hidden + self.cond_dim, enc_hidden),
            nn.SiLU(),
        )
        self.fc_mu = nn.Linear(enc_hidden, latent_dim)
        self.fc_logvar = nn.Linear(enc_hidden, latent_dim)

    def forward(self, y: torch.Tensor, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        y: (B, C, L)
        c: (B, 4C) — moments
        returns: mu, log_var  each (B, latent_dim)
        """
        h = self.conv(y).squeeze(-1)        # (B, enc_hidden)
        h = self.fuse(torch.cat([h, c], dim=1))  # (B, enc_hidden)
        return self.fc_mu(h), self.fc_logvar(h)


class AffineBlock(nn.Module):
    """Same block as wptse1.py / vae1.py."""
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


class CondMLPDecoder(nn.Module):
    """
    Decoder conditioned on moments.
    Input: [z, c] concatenated  →  ŷ ∈ R^{C×L}

    Same structure as WPTSE decoder: input is [latent, moments].
    """
    def __init__(self, C: int, L: int, latent_dim: int, hidden_dim: int, num_blocks: int):
        super().__init__()
        self.C = int(C)
        self.L = int(L)
        self.z_dim = latent_dim + 4 * C   # [z, moments]
        self.inp = nn.Linear(self.z_dim, hidden_dim)
        self.blocks = nn.ModuleList([AffineBlock(hidden_dim, use_bn=True) for _ in range(num_blocks)])
        self.out = nn.Linear(hidden_dim, self.C * self.L)

    def forward(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """
        z: (B, latent_dim)
        c: (B, 4C) — moments
        returns: (B, C, L)
        """
        h = F.relu(self.inp(torch.cat([z, c], dim=1)))
        for blk in self.blocks:
            h = blk(h)
        return self.out(h).view(-1, self.C, self.L)


class SliceCVAE(nn.Module):
    """Full Conditional VAE: encoder(y,c) → z → decoder(z,c) → ŷ."""
    def __init__(self, C: int, L: int, latent_dim: int, enc_hidden: int, dec_hidden: int, num_blocks: int):
        super().__init__()
        self.encoder = CondConvEncoder(C=C, enc_hidden=enc_hidden, latent_dim=latent_dim)
        self.decoder = CondMLPDecoder(C=C, L=L, latent_dim=latent_dim, hidden_dim=dec_hidden, num_blocks=num_blocks)
        self.latent_dim = latent_dim

    @staticmethod
    def reparameterize(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + std * eps

    @staticmethod
    def kl_divergence(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        return -0.5 * torch.mean(torch.sum(1 + log_var - mu.pow(2) - log_var.exp(), dim=1))

    def forward(self, y: torch.Tensor, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        y: (B, C, L)
        c: (B, 4C)
        returns: y_hat (B,C,L), mu (B,latent_dim), log_var (B,latent_dim)
        """
        mu, log_var = self.encoder(y, c)
        z = self.reparameterize(mu, log_var)
        y_hat = self.decoder(z, c)
        return y_hat, mu, log_var


# =============================================================================
# Training
# =============================================================================
def train_cvae_fixed_steps(
    *,
    Y_train: np.ndarray,           # (Ns, C, L)
    device: str,
    total_steps: int,
    batch: int,
    lr: float,
    latent_dim: int,
    beta_kl: float,
    enc_hidden: int,
    dec_hidden: int,
    num_blocks: int,
    loss_txt_path: str | None = None,
    print_every_steps: int = PRINT_EVERY_STEPS,
    loss_write_every_steps: int = LOSS_WRITE_EVERY_STEPS,
) -> SliceCVAE:
    if total_steps < 1:
        raise ValueError("total_steps must be >= 1")

    if loss_txt_path:
        os.makedirs(os.path.dirname(loss_txt_path) or ".", exist_ok=True)
        with open(loss_txt_path, "w", encoding="utf-8") as f:
            f.write("step\tloss\trec\tkl\n")

    Ns, C, L = Y_train.shape
    model = SliceCVAE(
        C=C, L=L, latent_dim=latent_dim,
        enc_hidden=enc_hidden, dec_hidden=dec_hidden, num_blocks=num_blocks,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    rec_fn = nn.SmoothL1Loss(reduction="mean")

    loss_ema = None
    beta = 0.98

    for step in range(1, total_steps + 1):
        model.train()

        idx = np.random.randint(0, Ns, size=(batch,))
        y_np = Y_train[idx]  # (B, C, L)

        # Compute conditioning moments from the target slice (same protocol as WPTSE)
        c_np = _moments_4(y_np)  # (B, 4C)

        y = torch.tensor(y_np, dtype=torch.float32, device=device)
        c = torch.tensor(c_np, dtype=torch.float32, device=device)

        y_hat, mu, log_var = model(y, c)

        L_rec = rec_fn(y_hat, y)
        L_kl = model.kl_divergence(mu, log_var)
        loss = L_rec + beta_kl * L_kl

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        opt.step()

        lv = float(loss.item())
        rv = float(L_rec.item())
        kv = float(L_kl.item())
        loss_ema = lv if loss_ema is None else (beta * loss_ema + (1.0 - beta) * lv)

        if print_every_steps and (step == 1 or step % print_every_steps == 0 or step == total_steps):
            print(f"step {step:7d}/{total_steps} | loss={lv:.6f} | rec={rv:.6f} | KL={kv:.4f} | ema={loss_ema:.6f}")

        if loss_txt_path and (step % loss_write_every_steps == 0 or step == total_steps):
            with open(loss_txt_path, "a", encoding="utf-8") as f:
                f.write(f"{step}\t{lv:.6f}\t{rv:.6f}\t{kv:.6f}\n")

    return model


# =============================================================================
# Save metadata + model
# =============================================================================
def _save_experiment_metadata(outdir: str, cfg: ExperimentConfig, extra: dict):
    os.makedirs(outdir, exist_ok=True)
    meta = {
        "timestamp_unix": time.time(),
        "model_type": "cVAE",
        "experiment_tag": cfg.tag(),
        "experiment_id": cfg.exp_id,
        "total_duration_sec": cfg.total_duration_sec,
        "slice_len_sec": cfg.slice_len_sec,
        "total_optimizer_steps": int(cfg.total_optimizer_steps),
        "batch": cfg.batch,
        "lr": cfg.lr,
        "seed": cfg.seed,
        "latent_dim": int(cfg.latent_dim),
        "beta_kl": float(cfg.beta_kl),
        "enc_hidden": int(cfg.enc_hidden),
        "dec_hidden": int(cfg.dec_hidden),
        "num_blocks": int(cfg.num_blocks),
        "constants": {
            "TPU_TXT_PATH": TPU_TXT_PATH,
            "TAP_START": TAP_START,
            "TAP_END": TAP_END,
            "FS_HZ": FS_HZ,
            "DISCARD_SEC": DISCARD_SEC,
            "TRAIN_START_SEC": TRAIN_START_SEC,
            "TRAIN_END_SEC": TRAIN_END_SEC,
            "GPU_ID": GPU_ID,
        },
        "derived": extra,
    }
    with open(os.path.join(outdir, "experiment_config.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def _save_model_checkpoint(outdir: str, model: SliceCVAE, cfg: ExperimentConfig, C: int, L: int):
    ckpt = {
        "model_state_dict": model.state_dict(),
        "cfg": {
            "experiment_tag": cfg.tag(),
            "total_duration_sec": cfg.total_duration_sec,
            "slice_len_sec": cfg.slice_len_sec,
            "total_optimizer_steps": int(cfg.total_optimizer_steps),
            "batch": cfg.batch,
            "lr": cfg.lr,
            "seed": cfg.seed,
            "latent_dim": int(cfg.latent_dim),
            "beta_kl": float(cfg.beta_kl),
            "enc_hidden": int(cfg.enc_hidden),
            "dec_hidden": int(cfg.dec_hidden),
            "num_blocks": int(cfg.num_blocks),
            "C_channels": int(C),
            "L_samples": int(L),
        },
    }
    path = os.path.join(outdir, "model.pt")
    torch.save(ckpt, path)
    with open(os.path.join(outdir, "model_path.txt"), "w", encoding="utf-8") as f:
        f.write(path + "\n")


def _mark_skipped(outdir: str, reason: str, cfg: ExperimentConfig):
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "SKIPPED.txt"), "w", encoding="utf-8") as f:
        f.write("SKIPPED EXPERIMENT\n")
        f.write(f"reason: {reason}\n\n")
        f.write("config:\n")
        f.write(json.dumps({"experiment_tag": cfg.tag(), "experiment_id": cfg.exp_id}, indent=2))
        f.write("\n")


# =============================================================================
# One experiment run
# =============================================================================
def run_one_experiment(cfg: ExperimentConfig, taps_all: np.ndarray):
    print(f"\n{'='*90}")
    print(f"TRAIN (cVAE) {cfg.exp_id:02d}/{EXPECTED_NUM_EXPERIMENTS}  |  {cfg.tag()}")
    print(f"{'='*90}")

    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    outdir = os.path.join(OUTROOT, cfg.tag())
    os.makedirs(outdir, exist_ok=True)

    fs = float(FS_HZ)
    n_taps_total = taps_all.shape[1]
    if TAP_START < 1 or TAP_END < TAP_START or TAP_END > n_taps_total:
        raise ValueError(f"Invalid tap range {TAP_START}..{TAP_END} (available 1..{n_taps_total})")

    n_use = int(round(float(cfg.total_duration_sec) * fs))
    n_use = min(n_use, taps_all.shape[0])
    U = taps_all[:n_use, (TAP_START - 1):TAP_END].copy()

    if DISCARD_SEC and float(DISCARD_SEC) > 0.0:
        n_dis = int(round(float(DISCARD_SEC) * fs))
        if n_dis >= U.shape[0]:
            _mark_skipped(outdir, "DISCARD_SEC discards all restricted samples.", cfg)
            print("[skip] DISCARD_SEC discards all restricted samples.")
            return
        U = U[n_dis:, :]

    N = U.shape[0]
    train_start_idx = int(round(float(TRAIN_START_SEC) * fs))
    train_end_idx = N if TRAIN_END_SEC is None else int(round(float(TRAIN_END_SEC) * fs))
    train_end_idx = min(train_end_idx, N)
    if train_start_idx < 0 or train_start_idx >= train_end_idx:
        _mark_skipped(outdir, "Invalid training interval.", cfg)
        print("[skip] Invalid training interval.")
        return

    L = int(round(float(cfg.slice_len_sec) * fs))
    if L < 8:
        _mark_skipped(outdir, f"Slice length too small: L={L}", cfg)
        print("[skip] Slice length too small.")
        return

    Ntrain = train_end_idx - train_start_idx
    if Ntrain < L:
        _mark_skipped(outdir, f"Training interval too short: Ntrain={Ntrain}, L={L}", cfg)
        print("[skip] Training interval too short.")
        return

    Utr = U[train_start_idx:train_end_idx, :]

    mu_data = Utr.mean(axis=0)
    std_data = Utr.std(axis=0) + 1e-8
    Utr_n = (Utr - mu_data[None, :]) / std_data[None, :]

    try:
        Y = _slice_contiguous(Utr_n, L=L)
    except Exception as e:
        _mark_skipped(outdir, f"Slicing failed: {e}", cfg)
        print(f"[skip] Slicing failed: {e}")
        return

    Ns, C, _ = Y.shape
    if Ns < 10:
        _mark_skipped(outdir, f"Too few slices: Ns={Ns}", cfg)
        print("[skip] Too few slices.")
        return

    device = torch.device(f"cuda:{GPU_ID}") if torch.cuda.is_available() else torch.device("cpu")

    derived = {
        "C_channels": int(C),
        "L_samples": int(L),
        "L_sec": float(L / fs),
        "Nslices": int(Ns),
        "N_samples_restricted": int(U.shape[0]),
        "TOTAL_DURATION_SEC_effective": float(U.shape[0] / fs),
        "train_start_idx": int(train_start_idx),
        "train_end_idx": int(train_end_idx),
        "train_samples": int(Ntrain),
        "normalization": {"mu_per_channel": mu_data.tolist(), "std_per_channel": std_data.tolist()},
    }
    _save_experiment_metadata(outdir, cfg, derived)

    print(
        f"\nTraining cVAE for taps {TAP_START}..{TAP_END} "
        f"(C={C}), slice L={L} samples ({L/fs:.4f}s), Nslices={Ns}, "
        f"latent_dim={cfg.latent_dim}, beta_KL={cfg.beta_kl}, "
        f"cond_dim=4*{C}={4*C}, "
        f"for {cfg.total_optimizer_steps} optimizer steps"
    )

    model = train_cvae_fixed_steps(
        Y_train=Y.astype(np.float32),
        device=str(device),
        total_steps=int(cfg.total_optimizer_steps),
        batch=int(cfg.batch),
        lr=float(cfg.lr),
        latent_dim=int(cfg.latent_dim),
        beta_kl=float(cfg.beta_kl),
        enc_hidden=int(cfg.enc_hidden),
        dec_hidden=int(cfg.dec_hidden),
        num_blocks=int(cfg.num_blocks),
        loss_txt_path=os.path.join(outdir, "loss.txt"),
    )

    model.eval()
    _save_model_checkpoint(outdir, model, cfg, C=C, L=L)
    print(f"Saved model checkpoint: {os.path.join(outdir, 'model.pt')}")


# =============================================================================
# Main
# =============================================================================
def main():
    os.makedirs(OUTROOT, exist_ok=True)
    grid = build_experiment_grid()

    print(f"\nPlanned {EXPECTED_NUM_EXPERIMENTS} cVAE training runs:")
    for cfg in grid:
        print(
            f"  {cfg.exp_id:02d}: {cfg.tag()}  |  "
            f"dur={cfg.total_duration_sec:g}s  "
            f"slice={cfg.slice_len_sec:g}s  "
            f"Z={cfg.latent_dim}  "
            f"β={cfg.beta_kl:g}  "
            f"steps={cfg.total_optimizer_steps}"
        )

    _, taps_all = read_multi_tap_txt(TPU_TXT_PATH)

    for cfg in grid:
        run_one_experiment(cfg, taps_all=taps_all)


if __name__ == "__main__":
    main()
