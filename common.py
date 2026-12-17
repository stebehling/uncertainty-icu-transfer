"""
common.py: helpers shared by all pipeline stages (constants, table of model families, data
loading, model building, training loop, logging).

What it is for
    run_pipeline.py and the stage modules import this file. It loads the MIMIC-IV data with
    the fixed split, loads the eICU-CRD data, builds a model from its hyperparameters, trains
    it, and writes log lines and JSON manifests.
Reads
    config.DATASET_MIMIC, config.DATASET_EICU, config.SPLIT/split_v2.csv and
    manifest_split_v2.json, config.SEARCH/beste_hp_<family>.json (best hyperparameters)
Writes
    config.LOGS/<date>.log (function log) and JSON manifests (function manifest_schreiben)
Checks
    The SHA-256 of the split equals the value in the manifest.
    The split has 23,472 training and 5,878 validation sequences.
    The prevalences equal the values in the manifest.
    The one-hot block of the Glasgow Coma Scale (GCS) sums to 1 in every hour, and the model
    input has 25 columns (input_size 25).
    The eICU-CRD variable order equals the MIMIC-IV order.
    The eICU-CRD tensor has the shape (66934, 48, 13) and only finite values.
    The eICU-CRD prevalence lies in 0.105-0.115.
How to run
    Not run directly. run_pipeline.py and the stage modules import it.

Table of model families, FAMILIEN: name -> (architecture name, variant, build type)
  architecture name  GRU, LSTM or T1 (Transformer); it appears in the result tables
  build type "L"     recurrent model of models/architectures.py (GRU, LSTM)
  build type "T"     TransformerNatural (T1)
  variant            always "det" (deterministic). These three families are the only models
                     that are trained. The Monte Carlo dropout signals are sampled from these
                     models (mc_dropout.py). The field exists because the names of the
                     prediction files contain it (p_ihm_<family>_det_seed<n>_<domain>.npz).
Every family has its own hyperparameter search.
"""
from __future__ import annotations

import csv  # noqa: F401  (not needed here; the stage modules get csv through this module)
import datetime
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from models import architectures as A  # noqa: E402

# ------------------------------------------------------------------ constants
# PIPELINE_STAND (state of the pipeline): a label that is written into every manifest
PIPELINE_STAND = "2.0 / 2026-12-12 (three model families; Monte Carlo dropout of the trained models; GCS in eICU-CRD from all charted sources)"
TASK = "ihm"                        # prediction task: in-hospital mortality
SEEDS = list(config.SEEDS)
# MC_ZIEHUNGS_SEED (Ziehung = draw): seed of the Monte Carlo dropout masks. It is separate
# from the training seed.
MC_ZIEHUNGS_SEED = config.MC_SEED
FAMILIEN = {                      # name -> (architecture name, variant, build type)
    "GRU_det": ("GRU", "det", "L"),
    "LSTM_det": ("LSTM", "det", "L"),
    "T1_det": ("T1", "det", "T"),
}
if set(FAMILIEN) != set(config.ALL_FAMILIES):
    raise SystemExit(f"common.FAMILIEN {sorted(FAMILIEN)} != config.ALL_FAMILIES "
                     f"{sorted(config.ALL_FAMILIES)}.")
# SCHWELLEN (classification thresholds) as pairs of label and value
SCHWELLEN = [("0.1288", 0.1288), ("0.5", 0.5),      # main threshold, sensitivity threshold
             ("0.021", 0.021), ("0.060", 0.060),    # further thresholds for the robustness check
             ("0.090", 0.090), ("0.182", 0.182)]
if SCHWELLEN[0][1] != config.THRESHOLD or SCHWELLEN[1][1] != config.THRESHOLD_SENSITIVITY:
    raise SystemExit("common.SCHWELLEN does not match config.THRESHOLD / THRESHOLD_SENSITIVITY.")
N_TRIALS = config.N_TRIALS
# BAL_SEED: fixed seed for drawing the class-balanced fitting set of the representation density
BAL_SEED = 42
# ORDNER (folders): short name -> run folder
ORDNER = {"split": config.SPLIT, "suchen": config.SEARCH, "modelle": config.MODELS,
          "caches": config.CACHES, "signale": config.SIGNALS, "report": config.REPORT,
          "logs": config.LOGS}


def abbruch(t):
    """Stop the program with the message t (abbruch = abort)."""
    raise SystemExit("ABORT (fail-fast): " + t)


def _sicher(unterordner, dateiname):
    """Return the output path unterordner/dateiname (subfolder / file name) and create the
    folder. Abort if the path lies outside config.RUNS."""
    ziel = os.path.abspath(os.path.join(unterordner, dateiname))
    basis = os.path.abspath(config.RUNS)
    if os.path.commonpath([ziel, basis]) != basis:
        abbruch(f"{ziel} lies outside {config.RUNS}.")
    os.makedirs(os.path.dirname(ziel), exist_ok=True)
    return ziel


def _finde(pfad):
    """Return the path as a string if it exists, else None. The paths come from config;
    nothing is searched."""
    p = str(pfad)
    return p if os.path.exists(p) else None


def sha(b):
    """SHA-256 of the bytes b as a hex string."""
    return hashlib.sha256(b).hexdigest()


def manifest_schreiben(unterordner, name, inhalt, skript="run_pipeline.py"):
    """Write a JSON manifest (manifest_schreiben = write manifest). The time of writing, the
    script name and PIPELINE_STAND are added to the content `inhalt`."""
    inhalt = dict(inhalt)
    inhalt["erzeugt_am"] = datetime.datetime.now().isoformat(timespec="seconds")
    inhalt["skript"] = skript
    inhalt["pipeline_stand"] = PIPELINE_STAND
    with io.open(_sicher(unterordner, name), "w", encoding="utf-8") as f:
        json.dump(inhalt, f, ensure_ascii=False, indent=1)


def log(text):
    """Print a line and append it to the log file of the day."""
    print(text)
    with io.open(_sicher(ORDNER["logs"],
                         datetime.date.today().isoformat() + ".log"),
                 "a", encoding="utf-8") as f:
        f.write(text + "\n")


# ----------------------------------------------- end of a script
def exit_process(code=0):
    """End the script with the exit code `code` (0 = success).

    Why this function exists: on Windows, a script that ran a recurrent network (GRU, LSTM)
    on the GPU with dropout switched on used to end with the exit code 0xC0000409 although
    all its results were written. The C runtime aborts the process while the libraries are
    unloaded at its end. This was seen only after a recurrent network had run through cuDNN
    in training mode with dropout on the GPU. Training and the Monte Carlo dropout passes do
    this; prediction with dropout switched off does not. The probable cause is that the
    dropout state that cuDNN keeps for such a network is released after the CUDA driver has
    shut down; this was not traced in the PyTorch source.
    What the function does: it writes out the output streams. On Windows, if CUDA has been
    used, it then ends the process directly with the wanted exit code, so the libraries are
    not unloaded and the abort cannot happen. In every other case it calls sys.exit(code)."""
    if code is None:
        code = 0
    if not isinstance(code, int):          # a message, as raised by abbruch()
        print(code, file=sys.stderr)
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    if os.name == "nt" and torch.cuda.is_available() and torch.cuda.is_initialized():
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        kernel32.TerminateProcess(kernel32.GetCurrentProcess(), code)
    sys.exit(code)


def run_main(main_function):
    """Call main_function() and end the script with its return code (see exit_process). A
    SystemExit raised inside, for example by abbruch(), becomes the exit code in the same
    way as Python would handle it."""
    try:
        code = main_function()
    except SystemExit as e:
        code = e.code
    exit_process(code)


# ----------------------------------------------- seeds and determinism
def seed_alles(seed):
    """Seed Python, NumPy and PyTorch and make cuDNN deterministic (seed_alles = seed
    everything). Call it first in every search trial and every training run, BEFORE any
    model is created."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.initial_seed() != seed:
        abbruch(f"torch.initial_seed()={torch.initial_seed()} != {seed}.")


# ---------------------------------------------------------------------- data
def lade_natural():
    """Load the MIMIC-IV data (lade = load): dataset.npz plus the fixed split. Returns the
    training, validation and test tensors with 25 input columns. The Glasgow Coma Scale (GCS)
    is one-hot encoded, which turns the 13 variables into 25 columns. The function aborts if
    one of the checks listed in the module docstring fails."""
    p_npz = _finde(config.DATASET_MIMIC) or abbruch(f"{config.DATASET_MIMIC} missing.")
    p_spl = _finde(os.path.join(ORDNER["split"], "split_v2.csv")) \
        or abbruch(f"{ORDNER['split']}/split_v2.csv missing -- run data/mimic_dataset.py --split first.")
    p_man = _finde(os.path.join(ORDNER["split"], "manifest_split_v2.json")) \
        or abbruch("manifest_split_v2.json missing.")
    d = np.load(p_npz, allow_pickle=True)
    spl = pd.read_csv(p_spl)
    man = json.load(io.open(p_man, encoding="utf-8"))
    # The split as text, one line "stay_id,teil" per stay (teil = part of the split). Its
    # SHA-256 must equal the value stored in the manifest.
    kanon = "".join(f"{int(s)},{t}\n" for s, t in
                    zip(spl.stay_id, spl.teil)).encode()
    if sha(kanon) != man["zuordnung_sha256"]:
        abbruch("split SHA-256 differs from the manifest -- frozen split changed?")
    ids = np.asarray(d["stay_ids_train"], dtype=np.int64)
    X13 = np.asarray(d["X_train"], dtype=np.float32)
    y = np.asarray(d[f"y_{TASK}_train"], dtype=np.float32)
    mw, std = d["mittelwert"], d["std"]          # training mean (mittelwert) and SD
    # part of the split for every stay of the training pool; "val" marks the validation part
    teil = spl.set_index("stay_id").teil.reindex(ids)
    if teil.isna().any():
        abbruch("split does not cover stay_ids_train completely.")
    ist_val = (teil == "val").to_numpy()
    X25 = A.one_hot_gcs(X13, mw, std)
    if X25.shape[2] != 25:
        abbruch(f"one_hot_gcs returns {X25.shape[2]} instead of 25 columns.")
    # columns 12 to 24 are the one-hot block; it must sum to 1 in every hour
    oh = X25[:, :, 12:25].sum(axis=2)
    if not np.allclose(oh, 1.0, atol=1e-5):
        abbruch("one-hot block sum != 1 (MIMIC).")
    Xte = A.one_hot_gcs(np.asarray(d["X_test"], dtype=np.float32), mw, std)
    yte = np.asarray(d[f"y_{TASK}_test"], dtype=np.float32)
    n_tr, n_va = int((~ist_val).sum()), int(ist_val.sum())
    if (n_tr, n_va) != (23472, 5878):
        abbruch(f"split sizes {n_tr}/{n_va} instead of 23,472/5,878.")
    pt, pv = float(y[~ist_val].mean()), float(y[ist_val].mean())
    if (round(pt, 4), round(pv, 4)) != (round(man["praevalenz_stays"]["train"], 4),
                                        round(man["praevalenz_stays"]["val"], 4)):
        abbruch(f"prevalences {pt:.4f}/{pv:.4f} != manifest.")
    to = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float32)
    print(f"  [OK] data: train {n_tr:,} / val {n_va:,} / test {len(Xte):,}"
          f" | prevalence {pt:.4f}/{pv:.4f} | input_size 25 | split SHA ok")
    return {"Xtr": to(X25[~ist_val]), "ytr": to(y[~ist_val]),
            "Xval": to(X25[ist_val]), "yval": to(y[ist_val]),
            "Xte": to(Xte), "yte": to(yte), "input_size": 25,
            "mw": mw, "std": std}


def lade_eicu(daten, pflicht=True):
    """Load the eICU-CRD data: config.DATASET_EICU -> X_eicu (13 raw variables) ->
    standardise with the MIMIC-IV training statistics -> one-hot encode the GCS -> 25 columns.
    The measurement masks that the file also holds are never loaded. `daten` (data) is the
    dict returned by lade_natural. With pflicht=False (pflicht = required) a missing file is
    skipped and None is returned; with pflicht=True the function aborts."""
    p = _finde(config.DATASET_EICU)
    if p is None:
        if pflicht:
            abbruch(f"{config.DATASET_EICU} missing.")
        print("  [SKIP] eICU: tensor not present -- transfer part skipped.")
        return None
    e = np.load(p, allow_pickle=True)
    # the variables (variablen) must have the same order in both data files
    var_m = [str(v) for v in np.load(_finde(config.DATASET_MIMIC),
                                     allow_pickle=True)["variablen"]]
    var_e = [str(v) for v in e["variablen"]]
    if var_m != var_e:
        abbruch("variable order eICU != MIMIC.")
    Xr = np.asarray(e["X_eicu"], dtype=np.float32)
    if Xr.shape != (66934, 48, 13):
        abbruch(f"eICU shape {Xr.shape} instead of (66934, 48, 13).")
    # standardise the raw eICU-CRD values with the MIMIC-IV training mean and SD
    Xs = (Xr - daten["mw"]) / daten["std"]
    X25 = A.one_hot_gcs(Xs.astype(np.float32), daten["mw"], daten["std"])
    if not np.isfinite(X25).all():
        abbruch("eICU: non-finite values after standardisation.")
    oh = X25[:, :, 12:25].sum(axis=2)
    if not np.allclose(oh, 1.0, atol=1e-5):
        abbruch("one-hot block sum != 1 (eICU).")
    y = np.asarray(e[f"y_{TASK}_eicu"], dtype=np.float32).ravel()
    if not (0.105 <= y.mean() <= 0.115):
        abbruch(f"eICU prevalence {y.mean():.4f} outside 0.105-0.115.")
    print(f"  [OK] eICU: n {len(y):,} | prevalence {y.mean():.4f} | "
          "variable order ok | mask channels never loaded")
    return {"X": torch.tensor(X25, dtype=torch.float32), "y": y}


# ------------------------------------------------------------ model building
def baue_modell_natural(hp, familie):
    """Build the model of one `familie` (model family) from its hyperparameters `hp`
    (baue_modell = build model). FAMILIEN gives the build type, see the module docstring."""
    arch, _variante, bauart = FAMILIEN[familie]          # bauart = build type
    if bauart == "L":
        return A.baue_modell(dict(hp, arch=arch))
    m = A.TransformerNatural(hp["input_size"], hp["d_model"], hp["nhead"],
                             hp["num_layers"], hp["dim_feedforward"],
                             hp["dropout"])
    return m.to(A.GERAET)                                # GERAET = device


# ------------------------------------------------------------------- training
def val_bce(modell, X, y, batch=1024):
    """Validation loss: ONE deterministic pass (dropout off), binary cross-entropy (BCE) on
    the logits, averaged over all sequences."""
    modell.eval()
    s, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = X[i:i + batch].to(A.GERAET)
            yb = y[i:i + batch].to(A.GERAET)
            s += float(F.binary_cross_entropy_with_logits(
                modell(xb), yb, reduction="sum"))
            n += len(yb)
    return s / n


def trainiere_mit_val(modell, daten, hp, familie, trial=None):
    """Train a model and measure the validation loss after every epoch (trainiere_mit_val =
    train with validation). The mini-batches come from A.batches(). The optimiser is Adam
    with hp['learning_rate']. The loss is the BCE on the logits. The number of epochs is
    fixed (hp['num_epochs']); there is NO early stopping. The validation BCE is only
    measured; it does not change the training. Inside a hyperparameter search (`trial`
    given) it is reported to Optuna, which may then stop (prune) the trial.
    Returns (model, validation history, seconds per epoch)."""
    import optuna
    if familie not in FAMILIEN:
        abbruch(f"unknown family {familie}.")
    verlust = A.verlust_fabrik(TASK)             # verlust = loss
    opt = torch.optim.Adam(modell.parameters(), lr=hp["learning_rate"])
    Xtr, ytr = daten["Xtr"], daten["ytr"]
    verlauf, t0 = [], time.time()                # verlauf = history of the validation BCE
    for ep in range(hp["num_epochs"]):
        modell.train()
        for xb, yb in A.batches(Xtr, ytr, hp["batch_size"]):
            xb, yb = xb.to(A.GERAET), yb.to(A.GERAET)
            opt.zero_grad()
            Lv = verlust(modell(xb), yb)
            Lv.backward()
            opt.step()
        vb = val_bce(modell, daten["Xval"], daten["yval"])
        verlauf.append(round(vb, 6))
        if trial is not None:
            trial.report(vb, ep)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return modell, verlauf, (time.time() - t0) / hp["num_epochs"]


# ------------------------------------------------------------ hyperparameters
def hp_fuer(familie):
    """Return the hyperparameters that the search found for this family (hp_fuer =
    hyperparameters for). They are stored in config.SEARCH/beste_hp_<family>.json."""
    p_hp = _finde(os.path.join(ORDNER["suchen"], f"beste_hp_{familie}.json")) \
        or abbruch(f"beste_hp_{familie}.json missing -- run --search {familie} first.")
    return json.load(io.open(p_hp, encoding="utf-8"))["hp"]
