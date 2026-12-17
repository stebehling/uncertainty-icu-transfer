"""
architectures.py: the model families, the loss and the Monte Carlo dropout passes.

What it is for
    Defines the networks of the three model families (GRU, LSTM, Transformer) and the loss.
    It also holds the Monte Carlo dropout: passes of a trained model with every dropout
    layer that was active in training switched on, and the signals computed from them.
Checks
    mc_signale checks that U_total = U_alea + MI within 1e-9 and that MI >= -1e-9.
How to run
    This is a library module; it is not run on its own. common.py (model factory),
    uncertainty.py and mc_dropout.py import it.

Conventions
    - The models return LOGITS (one per patient).
    - input_size is 25 (12 standardised continuous variables + 13 one-hot GCS columns).
    - Monte Carlo dropout uses T = config.MC_PASSES passes of the trained model. Every
      dropout layer that was active in training is in train mode (config.MC_MASKS = "full":
      the nn.Dropout modules and the dropout between the layers of nn.GRU / nn.LSTM). The
      masks are drawn from torch's global random number generator. The caller seeds it
      with config.MC_SEED right before the passes of a cohort.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

SEED = 42            # module seed (also the seed of the TPE sampler; equals config.MC_SEED)
T_MC = config.MC_PASSES
GCS_INDEX = 12       # column index of gcs_total among the 13 variables
GCS_MIN, GCS_MAX = 3, 15
# GERAET (device): the GPU if one is available, otherwise the CPU.
GERAET = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Seed the random number generators when the module is imported. Every training run seeds
# again with common.seed_alles() ("seed everything") before it creates its first random
# object, so these two lines have no effect on the results.
torch.manual_seed(SEED)
np.random.seed(SEED)


# ============================================================================
# 1) DATA
# ============================================================================

def one_hot_gcs(X, mittelwert, std):
    """Turn 13 variables into 25 features: gcs_total (index 12) is one-hot encoded.

    gcs_total (the total score of the Glasgow Coma Scale, GCS) arrives standardised. It is
    put back on its original scale, rounded, clipped to [3, 15] and encoded into 13
    columns. The other 12 continuous columns stay standardised and unchanged."""
    X = np.asarray(X, dtype=np.float32)
    stetig = np.delete(X, GCS_INDEX, axis=2)                      # (N,48,12)
    gcs_std = X[:, :, GCS_INDEX]
    gcs = gcs_std * std[GCS_INDEX] + mittelwert[GCS_INDEX]        # de-standardise
    gcs = np.clip(np.round(gcs), GCS_MIN, GCS_MAX).astype(int)
    stufen = GCS_MAX - GCS_MIN + 1                                # 13
    onehot = np.zeros((*gcs.shape, stufen), dtype=np.float32)
    idx = gcs - GCS_MIN
    np.put_along_axis(onehot, idx[..., None], 1.0, axis=2)
    return np.concatenate([stetig, onehot], axis=2)              # (N,48,25)


def batches(X, y, batch_size, shuffle=True):
    """Yield mini-batches. With shuffle=True the random order comes from torch's global
    random number generator."""
    n = len(X)
    idx = torch.randperm(n) if shuffle else torch.arange(n)
    for i in range(0, n, batch_size):
        j = idx[i:i + batch_size]
        yield X[j], y[j]


# ============================================================================
# 2) MODELS
# ============================================================================

class RekurrentesModell(nn.Module):
    """LSTM or GRU with the initial hidden state h0 = 0 (the PyTorch default). The last
    hidden state goes into a linear output layer (`kopf`, the head). Dropout acts at the
    input, at the output and between the recurrent layers. The dropout between the layers
    sits inside nn.GRU / nn.LSTM and is active only when num_layers > 1. The Monte Carlo
    passes (mc_passes) sample all three."""

    def __init__(self, input_size, hidden_size, num_layers, dropout, zelle="LSTM"):
        super().__init__()
        zellen = {"LSTM": nn.LSTM, "GRU": nn.GRU}
        rec_dropout = dropout if num_layers > 1 else 0.0   # recurrent (inter-layer) dropout
        self.rnn = zellen[zelle](input_size, hidden_size, num_layers,
                                 batch_first=True, dropout=rec_dropout)
        self.drop_ein = nn.Dropout(dropout)                # input dropout
        self.drop_aus = nn.Dropout(dropout)                # output dropout
        self.kopf = nn.Linear(hidden_size, 1)              # logit

    def forward(self, x):
        x = self.drop_ein(x)
        ausgabe, zustand = self.rnn(x)                     # h0 implicitly 0
        h = zustand[0] if isinstance(zustand, tuple) else zustand  # LSTM -> (h, c)
        h_final = self.drop_aus(h[-1])                     # last layer
        return self.kopf(h_final).squeeze(-1)


class PositionsKodierung(nn.Module):
    """Sinusoidal positional encoding."""
    def __init__(self, d_model, max_len=48):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[:pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class EncoderSchicht(nn.Module):
    """Transformer encoder layer with layer normalisation after each sub-layer (post-LN, as
    in Vaswani et al.). The attention uses explicit linear layers for query, key, value and
    output (wq, wk, wv, wo) instead of nn.MultiheadAttention."""

    def __init__(self, d_model, nhead, dim_ff, dropout):
        super().__init__()
        if d_model % nhead:
            raise ValueError("d_model not divisible by nhead")
        self.nhead, self.dk = nhead, d_model // nhead
        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.wo = nn.Linear(d_model, d_model)
        self.ff1 = nn.Linear(d_model, dim_ff)
        self.ff2 = nn.Linear(dim_ff, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop_attn = nn.Dropout(dropout)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)
        self.drop_ff = nn.Dropout(dropout)

    # Multi-head self-attention. Dropout acts on the attention weights.
    def _mha(self, x):
        B, T, D = x.shape
        form = lambda z: z.view(B, T, self.nhead, self.dk).transpose(1, 2)
        q, k, v = form(self.wq(x)), form(self.wk(x)), form(self.wv(x))
        a = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(self.dk), dim=-1)
        z = (self.drop_attn(a) @ v).transpose(1, 2).reshape(B, T, D)
        return self.wo(z)

    def forward(self, x):
        x = self.norm1(x + self.drop1(self._mha(x)))
        x = self.norm2(x + self.drop2(self.ff2(self.drop_ff(
            torch.relu(self.ff1(x))))))
        return x


class TransformerNatural(nn.Module):
    """Transformer encoder of the model family T1_det. Steps: norm_ein (layer norm of the
    input) -> projection * sqrt(d_model) -> positional encoding -> encoder layers (post-LN,
    ReLU) -> norm_aus (layer norm of the output) -> mean over time -> dropout -> kopf (the
    output layer). Every dropout (four per encoder layer and drop_kopf, the dropout before
    the output layer) is an nn.Dropout module, and the Monte Carlo passes sample all of
    them."""

    def __init__(self, input_size, d_model, nhead, num_layers, dim_feedforward,
                 dropout):
        super().__init__()
        self.d_model = d_model
        self.norm_ein = nn.LayerNorm(input_size)
        self.projektion = nn.Linear(input_size, d_model)
        self.posenc = PositionsKodierung(d_model)
        self.schichten = nn.ModuleList([
            EncoderSchicht(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)])
        self.norm_aus = nn.LayerNorm(d_model)
        self.drop_kopf = nn.Dropout(dropout)
        self.kopf = nn.Linear(d_model, 1)

    def forward(self, x):
        x = self.norm_ein(x)
        x = self.projektion(x) * math.sqrt(self.d_model)
        x = self.posenc(x)
        for s in self.schichten:
            x = s(x)
        x = self.norm_aus(x)
        h = self.drop_kopf(x.mean(dim=1))
        return self.kopf(h).squeeze(-1)


def baue_modell(hp):
    """Build a recurrent model and move it to the device. `hp` holds 'arch' (LSTM | GRU) and
    the hyperparameters. The Transformer is built directly in common.baue_modell_natural."""
    arch = hp["arch"]
    if arch in ("LSTM", "GRU"):
        m = RekurrentesModell(hp["input_size"], hp["hidden_size"], hp["num_layers"],
                              hp["dropout"], zelle=arch)
    else:
        raise ValueError(arch)
    return m.to(GERAET)


# ============================================================================
# 3) LOSS  (binary cross-entropy with logits)
# ============================================================================

def bce_loss(logit, y):
    return F.binary_cross_entropy_with_logits(logit, y)


def verlust_fabrik(task):
    """Return the loss function for the task 'ihm' (in-hospital mortality): binary
    cross-entropy with logits. Any other task raises a ValueError."""
    if task != "ihm":
        raise ValueError(f"task {task!r} not supported by the package (only 'ihm').")
    return bce_loss


# ============================================================================
# 4) MONTE CARLO DROPOUT PASSES of a trained model, and the deterministic forward pass
# ============================================================================

MC_MASKS = config.MC_MASKS   # "full" (the setting of the reported results) or "module"
MC_EPS = 1e-12               # clipping of the probabilities inside the binary entropy


def _dropout_an(modell, masks=MC_MASKS):
    """Switch on the dropout that was active in training, for the Monte Carlo passes.

    Everything else stays in eval mode. masks="module" puts only the nn.Dropout modules in
    train mode. masks="full" also puts the recurrent encoder (nn.GRU / nn.LSTM) in train
    mode: its dropout between the layers is applied inside the RNN code and is active only
    in train mode. For the Transformer "full" and "module" are the same, because it has no
    recurrent encoder."""
    modell.eval()
    for m in modell.modules():
        if isinstance(m, nn.Dropout):
            m.train()
    if masks == "full" and hasattr(modell, "rnn"):
        modell.rnn.train()


@torch.no_grad()
def mc_passes(modell, X, T=T_MC, batch_size=512, masks=MC_MASKS):
    """Run T stochastic forward passes of a trained model with its dropout switched on.

    Returns the logits as a float64 array of shape (T, N). The dropout masks come from
    torch's global random number generator: seed it with config.MC_SEED right before the
    call, once per cohort. Batch size 512, no shuffling, and the model is set back to eval
    mode at the end. Do NOT change any of this; otherwise the passes of the reported
    results are not reproduced."""
    _dropout_an(modell, masks)
    out = []
    for _ in range(T):
        ms = []
        for xb, _yb in batches(X, torch.zeros(len(X)), batch_size, shuffle=False):
            ms.append(modell(xb.to(GERAET)).detach().cpu())
        out.append(torch.cat(ms))
    modell.eval()
    return torch.stack(out).double().numpy()


def binaere_entropie_mc(p, eps=MC_EPS):
    """Binary entropy in nats of probabilities clipped to [eps, 1 - eps]."""
    p = np.clip(np.asarray(p, float), eps, 1.0 - eps)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def mc_signale(M):
    """Compute the Monte Carlo signals from M, the (T, N) logits of mc_passes.

    The signals use the probability scale, as for the deep ensembles (H = binary entropy):
        p_t     = sigmoid(logit_t)
        p_mean  = mean of p_t over the passes
        U_total = H(p_mean)              (predictive entropy)
        U_alea  = mean_t H(p_t)          (aleatoric part)
        MI      = U_total - U_alea       (mutual information, epistemic part)
    The logit variance is taken across the passes (ddof 0); the result files call this
    signal 'mc_epistemisch'. The function checks the decomposition identity and that the
    MI is not negative."""
    P = 1.0 / (1.0 + np.exp(-M))
    p_mean = P.mean(0)
    u_total = binaere_entropie_mc(p_mean)
    u_alea = binaere_entropie_mc(P).mean(0)
    mi = u_total - u_alea
    if np.max(np.abs(u_total - (u_alea + mi))) > 1e-9 or mi.min() < -1e-9:
        raise SystemExit("ABORT (fail-fast): Monte Carlo decomposition violated "
                         f"(min MI {mi.min():.2e}).")
    return {"p_mean": p_mean, "u_total": u_total, "u_alea": u_alea, "mi": mi,
            "logit_var": M.var(0)}


@torch.no_grad()
def _det_vorhersage(modell, X, batch_size=512):
    """One deterministic pass (eval mode); returns the logits on the CPU."""
    modell.eval()
    out = []
    for xb, _ in batches(X, torch.zeros(len(X)), batch_size, shuffle=False):
        out.append(modell(xb.to(GERAET)).cpu())
    return torch.cat(out)
