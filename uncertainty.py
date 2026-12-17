"""
uncertainty.py: prediction caches, representation density, and the uncertainty signals of the
single models at level 1 (cohort separation) and level 2 (error detection).

What it is for
    Step one stores the predicted probabilities and the last-layer representations of every
    trained model (the "caches"). Step two fits the representation density, computes the
    predictive entropy, and scores each signal at level 1 and level 2. These values are
    shown in the figure of the uncertainty measures at the three levels.
Reads
    The model checkpoints in config.MODELS.
    The data sets config.DATASET_MIMIC and config.DATASET_EICU (loaded through common.py).
Writes
    config.CACHES/p_ihm_*.npz and features_*.npz (one row per patient; they stay on the
    local machine).
    config.SIGNALS/scores_*.npz (one row per patient) and ddu_seeds_natural.csv.
    The Monte Carlo dropout signals and mc_seeds_natural.csv come from mc_dropout.py.
Checks
    Each checkpoint must have input_size 25.
    If ddu_seeds_natural.csv exists already, each of its rows must appear unchanged in the
    new rows.
How to run
    python uncertainty.py --caches      (GPU, minutes)
    python uncertainty.py --signals     (CPU, about 25 min for the three base families)
    or through run_pipeline.py --caches / --signals / --all
"""
from __future__ import annotations

import argparse
import csv
import numpy as np
import os
import sys
import torch
from pathlib import Path
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402,F401
import common as C  # noqa: E402
from models import architectures as A  # noqa: E402


# ==========================================================================================
# Part 1: representation density, entropy and AUROC helpers
# ------------------------------------------------------------------------------------------
# The representation density is a Gaussian model with one component per outcome class. It
# is fitted to the last-layer representations of a model (the input of its output layer).
# This part also holds the entropy of a prediction and the AUROCs for level 1 and level 2.
# It reads and writes no files. Parts 2 and 3 below and run_pipeline.py (for its input
# check) use these functions.
#
# Functions:
#   extrahiere_features  ("extract features") captures the input of modell.kopf (the output
#                        layer of the model) with a forward pre-hook; eval mode, batch 512;
#                        returns the representations as float64
#   fit_gda              fits one Gaussian per class with empirical log priors; tied=True
#                        shares the covariance between the classes (Mahalanobis variant),
#                        tied=False fits one covariance per class
#   neg_log_dichte       ("negative log density") -log q(z), marginalised over the classes
#                        (logsumexp); Cholesky with jitter 1e-6; if the matrix is not
#                        positive definite, the jitter is increased tenfold and the step is
#                        tried again (six tries)
#   binaere_entropie     ("binary entropy") entropy of a Bernoulli prediction (clipped at EPS)
#   ood_auroc            AUROC of a score, internal test set (0) against external cohort (1)
#   fehler_auroc         ("error AUROC") AUROC of a score against the error label (None if
#                        only one class is present)
#   kennzahlen           ("summary numbers") mean, SD and 95 % t-interval over the seeds
# ==========================================================================================

EPS = 1e-7


# 97.5 % quantile of the t distribution with n - 1 degrees of freedom. If scipy.stats cannot
# be used, a small table gives the value (1.96 for an n that is not in the table).
def _t_quantil(n):
    try:
        from scipy.stats import t
        return float(t.ppf(0.975, n - 1))
    except Exception:
        tab = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447,
               8: 2.365, 9: 2.306, 10: 2.262, 11: 2.228, 12: 2.201}
        return tab.get(n, 1.96)


def kennzahlen(werte):
    """Return (mean, SD, lower bound, upper bound, n, flag) of the given values.

    The two bounds form the 95 % t-interval. The flag is True if the interval excludes
    zero. Values that are None are left out."""
    a = np.asarray([w for w in werte if w is not None], dtype=float)
    n = len(a)
    if n < 2:
        return (float(a.mean()) if n else float("nan"),
                float("nan"), float("nan"), float("nan"), n, False)
    mittel, std = float(a.mean()), float(a.std(ddof=1))
    halb = _t_quantil(n) * std / np.sqrt(n)
    lo, hi = mittel - halb, mittel + halb
    return mittel, std, lo, hi, n, bool(lo > 0 or hi < 0)


# ==========================================================================
# core computations
# ==========================================================================
def extrahiere_features(modell, X, batch=512):
    """Return the last-layer representations of X as a float64 array.

    A forward pre-hook captures the input of `modell.kopf` (the output layer). The model
    runs in eval mode, so this is one deterministic pass with dropout off, as the DDU
    method (deep deterministic uncertainty) requires."""
    modell.eval()
    speicher = {}

    def vorhaken(_modul, eingang):
        speicher["h"] = eingang[0].detach()

    handle = modell.kopf.register_forward_pre_hook(vorhaken)
    feats = []
    try:
        with torch.no_grad():
            for i in range(0, len(X), batch):
                modell(X[i:i + batch].to(A.GERAET))
                feats.append(speicher["h"].cpu().numpy())
    finally:
        handle.remove()
    return np.concatenate(feats, axis=0).astype(np.float64)


# Log density of a Gaussian at the rows of Z. The covariance gets a small value (jitter) on
# its diagonal before the Cholesky factorisation. If the factorisation fails, the jitter is
# multiplied by ten and the step is tried again, six tries in total.
def _gauss_logpdf(Z, mu, cov, jitter):
    d = Z.shape[1]
    diff = Z - mu
    j = jitter
    for _ in range(6):
        try:
            cf = cho_factor(cov + j * np.eye(d), lower=True)
            logdet = 2.0 * np.sum(np.log(np.diag(cf[0])))
            sol = cho_solve(cf, diff.T).T
            quad = np.einsum("nd,nd->n", diff, sol)
            return -0.5 * (d * np.log(2.0 * np.pi) + logdet + quad)
        except np.linalg.LinAlgError:
            j *= 10.0
    raise SystemExit("ABORT (fail-fast): covariance not positive definite even with increased jitter.")


# Fit one Gaussian per class. The result holds `klassen` (the classes), `mus` (the class
# means), `covs` (the covariances), `logpriors` (log of the class shares) and the jitter.
def fit_gda(F, y, tied=False, jitter=1e-6):
    klassen = np.unique(y)
    n, d = F.shape
    mus = [F[y == c].mean(axis=0) for c in klassen]
    logpriors = [np.log(len(F[y == c]) / n) for c in klassen]
    if tied:
        pooled = np.zeros((d, d))
        for c in klassen:
            diff = F[y == c] - F[y == c].mean(axis=0)
            pooled += diff.T @ diff
        covs = [pooled / n for _ in klassen]
    else:
        covs = [np.cov(F[y == c], rowvar=False) for c in klassen]
    return {"klassen": klassen, "mus": mus, "covs": covs,
            "logpriors": logpriors, "jitter": jitter}


def neg_log_dichte(F, gda):
    terme = [lp + _gauss_logpdf(F, mu, cov, gda["jitter"])
             for mu, cov, lp in zip(gda["mus"], gda["covs"], gda["logpriors"])]
    return -logsumexp(np.stack(terme, axis=1), axis=1)


def ood_auroc(score_id, score_ood):
    y = np.concatenate([np.zeros(len(score_id)), np.ones(len(score_ood))])
    s = np.concatenate([score_id, score_ood])
    return roc_auc_score(y, s)


def binaere_entropie(p, eps=EPS):
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def fehler_auroc(score, e):
    """Return the AUROC of the score against the error label (1 = wrong prediction).
    Return None if only one class is present."""
    if score is None or len(np.unique(e)) < 2:
        return None
    return roc_auc_score(e, score)


# ==========================================================================
_SIGNAL_NAMEN = ["extrahiere_features", "_gauss_logpdf", "fit_gda",
                 "neg_log_dichte", "ood_auroc", "binaere_entropie",
                 "fehler_auroc", "kennzahlen", "_t_quantil"]


def signal_funktionen():
    """Return the density, entropy and AUROC functions as a dict (name -> function), and a
    label that names their source. Parts 2 and 3 store this label in their manifest files."""
    fkt = {n: globals()[n] for n in _SIGNAL_NAMEN}
    return fkt, "uncertainty.py"



# ==========================================================================================
# Part 2: prediction caches
# ------------------------------------------------------------------------------------------
# Stores the predicted probabilities and the last-layer representations of every trained
# model: the predictions on the internal test set (MIMIC-IV) and on the external cohort
# (eICU-CRD), and the representations that the representation density needs.
#
# Reads:    config.MODELS/modell_ihm_<family>_seed<n>.pt of the model families whose
#           variant is "det" (deterministic);
#           data via common.lade_natural / common.lade_eicu (they load the two data sets)
# Writes:   config.CACHES/p_ihm_<family>_det_seed<n>_<domain>.npz (keys p, y),
#           config.CACHES/features_<family>_seed<n>.npz (keys fit, test, y_fit, eicu; float16),
#           config.CACHES/manifest_caches.json
#           The .npz files hold one row per patient. All files stay inside the RUNS folder.
# Checks:   the checkpoint must have input_size == 25; existing files are kept, so an
#           interrupted run can continue
# Run:      python uncertainty.py --caches   (or run_pipeline.py --caches)
# ==========================================================================================

def caches(daten, eicu):
    """Store the predictions and the last-layer representations of every model.

    For each cohort the model makes one deterministic pass; the sigmoid of the logit is the
    stored probability. The representations are taken at the input of the output layer for
    three sets: fit (the training part of the split), test (the internal test set) and eicu
    (the external cohort)."""
    fkt, quelle = signal_funktionen()
    dom_X = {"in_domain": daten["Xte"], "transfer": eicu["X"] if eicu else None}
    dom_y = {"in_domain": daten["yte"].numpy(),
             "transfer": eicu["y"] if eicu else None}
    for familie, (arch, variante, _) in C.FAMILIEN.items():
        # Skip a `familie` (model family) whose `variante` (variant) is not "det"
        # (deterministic).
        if variante != "det":
            continue
        for seed in C.SEEDS:
            ck = C._finde(os.path.join(C.ORDNER["modelle"],
                                       f"modell_{C.TASK}_{familie}_seed{seed}.pt"))
            if ck is None:
                continue
            c = torch.load(ck, map_location="cpu", weights_only=False)
            if c["best_hp"].get("input_size") != 25:
                C.abbruch(f"{ck}: input_size != 25.")
            C.seed_alles(seed)
            modell = C.baue_modell_natural(c["best_hp"], familie)
            modell.load_state_dict(c["state_dict"])
            modell.eval()
            fertig = True
            for dom in ("in_domain", "transfer"):
                if dom_X[dom] is None:
                    fertig = False
                    continue
                ziel = C._sicher(C.ORDNER["caches"],
                                 f"p_{C.TASK}_{familie}_det_seed{seed}_{dom}.npz")
                if not os.path.exists(ziel):
                    p = torch.sigmoid(A._det_vorhersage(
                        modell, dom_X[dom])).numpy()
                    np.savez_compressed(ziel, p=p, y=dom_y[dom])
            zf = C._sicher(C.ORDNER["caches"],
                           f"features_{familie}_seed{seed}.npz")
            if not os.path.exists(zf):
                Ffit = fkt["extrahiere_features"](modell, daten["Xtr"])
                Fte = fkt["extrahiere_features"](modell, daten["Xte"])
                bl = {"fit": Ffit.astype(np.float16),
                      "test": Fte.astype(np.float16),
                      "y_fit": daten["ytr"].numpy().astype(np.int8)}
                if eicu:
                    bl["eicu"] = fkt["extrahiere_features"](
                        modell, eicu["X"]).astype(np.float16)
                np.savez_compressed(zf, **bl)
            C.log(f"[CACHES] {familie}/seed {seed}: caches "
                  f"{'complete' if fertig and eicu else 'without eICU part'}.")
            del modell
    C.manifest_schreiben(C.ORDNER["caches"], "manifest_caches.json",
                         {"signal_quelle": quelle,
                          "hinweis": "features float16; fit = training part of the split."},
                         skript="uncertainty.py")


def main_caches(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args(argv)
    config.ensure_run_folders()
    daten = C.lade_natural()
    caches(daten, C.lade_eicu(daten))



# ==========================================================================================
# Part 3: uncertainty signals per seed
# ------------------------------------------------------------------------------------------
# Scores the signals of the single models at level 1 (cohort separation) and level 2 (error
# detection): the representation density, its variants and the predictive entropy. These
# values are shown in the figure of the uncertainty measures at the three levels; the density
# variants are supplementary results. mc_dropout.py computes the Monte Carlo dropout signals.
#
# Reads:    config.CACHES/features_<family>_seed<n>.npz and p_ihm_<family>_det_seed<n>_<dom>.npz
# Writes:   config.SIGNALS/ddu_seeds_natural.csv (columns arch, seed, fit_menge, kovarianz,
#           ebene, signal, domaene, schwelle, wert),
#           config.SIGNALS/scores_<family>_seed<n>.npz (scores per patient; the file stays
#           inside the RUNS folder; mc_dropout.py later adds the Monte Carlo logit variance
#           mc_epistemisch_<dom>),
#           config.SIGNALS/manifest_signale.json
# Checks:   if the CSV exists already, each of its rows must appear in the new rows with
#           exactly the same value (the messages call this check the superset watchdog)
# Run:      python uncertainty.py --signals   (or run_pipeline.py --signals); CPU
#
# Column names: fit_menge = fitting set, kovarianz = covariance, ebene = level, domaene =
# cohort (in_domain = internal test set, transfer = external cohort), schwelle = threshold,
# wert = value.
#
# Signals:
#   dichte ("density")  Gaussian with one component per class. Fitting sets: voll_natuerlich
#                       = the training part of the split, mukhoti_balanciert = a
#                       class-balanced subset. Covariances: klassenspezifisch = one per
#                       class, tied_mahalanobis = one shared by the classes.
#   rmd                 relative density score: class density minus background density
#   gmm_klasse          Gaussian mixture per class, 3 components
#   gda_l2              density on L2-normalised representations
#   softmax_entropie    predictive entropy of the single model
# The level 2 error labels use the six thresholds of common.SCHWELLEN.
# ==========================================================================================

# ---------------------- density variants
GMM_SEED = 42
VARIANTEN_SIGNALE = ("rmd", "gmm_klasse", "gda_l2")


# Scale every row of F to length 1 (L2 norm).
def _l2norm(F):
    F = np.asarray(F, dtype=np.float64)
    return F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)


def fit_varianten(Ffit, y_fit, fkt, nur=None):
    """Fit the density variants on the given fitting set.

    The variants are: a background Gaussian for the relative density score (rmd), a Gaussian
    mixture with 3 components per class (gmm_klasse), and a Gaussian per class on
    L2-normalised representations (gda_l2). Returns a dict that maps each signal name to a
    function; the function takes representations F and returns one score per row. `nur`
    ("only") restricts the variants that are fitted."""
    from sklearn.mixture import GaussianMixture
    Ffit = np.asarray(Ffit, dtype=np.float64)
    y_fit = np.asarray(y_fit, dtype=int)
    gda = fkt["fit_gda"](Ffit, y_fit, tied=False)
    mu_bg = Ffit.mean(axis=0)
    zent = Ffit - mu_bg
    cov_bg = zent.T @ zent / len(Ffit) + 1e-6 * np.eye(Ffit.shape[1])
    gmms, logpri = {}, {}
    n_ges = len(y_fit)
    for c in ((0, 1) if (nur is None or "gmm_klasse" in nur) else ()):
        Fc = Ffit[y_fit == c]
        gmms[c] = GaussianMixture(
            n_components=3, covariance_type="full", reg_covar=1e-6,
            max_iter=200, n_init=1, init_params="kmeans",
            random_state=GMM_SEED).fit(Fc)
        logpri[c] = float(np.log(len(Fc) / n_ges))
    gda_l2 = (fkt["fit_gda"](_l2norm(Ffit), y_fit, tied=False)
              if (nur is None or "gda_l2" in nur) else None)

    def s_rmd(F):
        F = np.asarray(F, dtype=np.float64)
        nll_k = fkt["neg_log_dichte"](F, gda)
        d = F - mu_bg
        L = np.linalg.cholesky(cov_bg)
        from scipy.linalg import cho_solve
        maha = np.einsum("ij,ij->i", d, cho_solve((L, True), d.T).T)
        logdet = 2.0 * float(np.log(np.diag(L)).sum())
        k = F.shape[1]
        nll_bg = 0.5 * (maha + logdet + k * np.log(2 * np.pi))
        return nll_k - nll_bg

    def s_gmm(F):
        F = np.asarray(F, dtype=np.float64)
        from scipy.special import logsumexp
        lg = np.stack([logpri[c] + gmms[c].score_samples(F)
                       for c in (0, 1)], axis=1)
        return -logsumexp(lg, axis=1)

    def s_l2(F):
        return fkt["neg_log_dichte"](_l2norm(F), gda_l2)

    alle = {"rmd": s_rmd, "gmm_klasse": s_gmm, "gda_l2": s_l2}
    return alle if nur is None else {k: v for k, v in alle.items()
                                     if k in nur}


# ---------------------------------------------------------------- uncertainty signals
def signale(daten, eicu):
    """Compute the level 1 and level 2 AUROCs of every signal, per model family and seed.

    Writes ddu_seeds_natural.csv, one scores file per model and a manifest."""
    fkt, quelle = signal_funktionen()
    # Two fitting sets: the whole training part of the split, and a class-balanced subset
    # (all positive patients plus a random sample of the same number of negative patients).
    y_fit = daten["ytr"].numpy().astype(int)
    pos = np.flatnonzero(y_fit == 1)
    neg = np.flatnonzero(y_fit == 0)
    rng = np.random.default_rng(C.BAL_SEED)
    bal_idx = np.sort(np.concatenate([pos, rng.choice(neg, size=len(pos),
                                                      replace=False)]))
    fit_mengen = {"voll_natuerlich": np.arange(len(y_fit)),
                  "mukhoti_balanciert": bal_idx}
    zeilen_ddu = []
    for familie, (arch, variante, _) in C.FAMILIEN.items():
        if variante != "det":
            continue
        for seed in C.SEEDS:
            zf = C._finde(os.path.join(C.ORDNER["caches"],
                                       f"features_{familie}_seed{seed}.npz"))
            if zf is None:
                continue
            F_ = np.load(zf)
            if "eicu" not in F_.files:
                C.log(f"[SIGNALS] {familie}/seed {seed}: no eICU features -- skipped.")
                continue
            Fd = {"in_domain": F_["test"].astype(np.float64),
                  "transfer": F_["eicu"].astype(np.float64)}
            Ffit = F_["fit"].astype(np.float64)
            # `etikett` (label): the error label per cohort and threshold. It is 1 if the
            # prediction of the model at that threshold is wrong.
            etikett, p_dom = {}, {}
            for dom in ("in_domain", "transfer"):
                pc = C._finde(os.path.join(
                    C.ORDNER["caches"],
                    f"p_{C.TASK}_{familie}_det_seed{seed}_{dom}.npz"))
                if pc is None:
                    C.abbruch(f"det cache missing: {familie}/seed{seed}/{dom}.")
                dnp = np.load(pc)
                p_dom[dom] = np.asarray(dnp["p"], float).ravel()
                yv = np.asarray(dnp["y"], float).ravel()
                etikett[dom] = {s_name: ((p_dom[dom] > t).astype(int)
                                         != yv.astype(int)).astype(int)
                                for s_name, t in C.SCHWELLEN}
            # Density for each fitting set and each type of covariance.
            for fitname, idx in fit_mengen.items():
                for kovname, tied in (("klassenspezifisch", False),
                                      ("tied_mahalanobis", True)):
                    gda = fkt["fit_gda"](Ffit[idx], y_fit[idx], tied=tied)
                    s = {d_: fkt["neg_log_dichte"](Fd[d_], gda)
                         for d_ in Fd}
                    zeilen_ddu.append([arch, seed, fitname, kovname,
                                       "ebene1_ood", "dichte",
                                       "mimic_vs_eicu", "",
                                       round(fkt["ood_auroc"](
                                           s["in_domain"], s["transfer"]), 5)])
                    for dom in Fd:
                        for s_name, _t in C.SCHWELLEN:
                            a = fkt["fehler_auroc"](s[dom],
                                                    etikett[dom][s_name])
                            zeilen_ddu.append([arch, seed, fitname, kovname,
                                               "ebene2_fehler", "dichte", dom,
                                               s_name,
                                               round(a, 5) if a else ""])
            # Density variants: fit all of them on the primary fitting set. On the balanced
            # fitting set fit only the relative density score, as a sensitivity analysis.
            var_scores = {}
            for fitname, idx in fit_mengen.items():
                nur = None if fitname == "voll_natuerlich" else ("rmd",)
                fn_ = fit_varianten(Ffit[idx], y_fit[idx], fkt, nur=nur)
                for sig, f_ in fn_.items():
                    var_scores[(fitname, sig)] = {d_: f_(Fd[d_]) for d_ in Fd}
            for (fitname, sig), s in var_scores.items():
                zeilen_ddu.append([arch, seed, fitname, "",
                                   "ebene1_ood", sig, "mimic_vs_eicu", "",
                                   round(fkt["ood_auroc"](
                                       s["in_domain"], s["transfer"]), 5)])
                for dom in Fd:
                    for s_name, _t in C.SCHWELLEN:
                        a_ = fkt["fehler_auroc"](s[dom], etikett[dom][s_name])
                        zeilen_ddu.append([arch, seed, fitname, "",
                                           "ebene2_fehler", sig, dom, s_name,
                                           round(a_, 5) if a_ else ""])
            # Predictive entropy of the single model.
            ent = {d_: fkt["binaere_entropie"](p_dom[d_]) for d_ in p_dom}
            zeilen_ddu.append([arch, seed, "", "", "ebene1_ood",
                               "softmax_entropie", "mimic_vs_eicu", "",
                               round(fkt["ood_auroc"](ent["in_domain"],
                                                      ent["transfer"]), 5)])
            for dom in ent:
                for s_name, _t in C.SCHWELLEN:
                    a = fkt["fehler_auroc"](ent[dom], etikett[dom][s_name])
                    zeilen_ddu.append([arch, seed, "", "", "ebene2_fehler",
                                       "softmax_entropie", dom, s_name,
                                       round(a, 5) if a else ""])
            # Scores per patient: primary density, density variants, entropy, p and y. An
            # existing file is kept.
            zs = C._sicher(C.ORDNER["signale"],
                           f"scores_{familie}_seed{seed}.npz")
            if not os.path.exists(zs):
                bl = {}
                for dom in Fd:
                    gda_p = fkt["fit_gda"](Ffit, y_fit, tied=False)
                    bl[f"dichte_{dom}"] = fkt["neg_log_dichte"](
                        Fd[dom], gda_p).astype(np.float32)
                    for sig in VARIANTEN_SIGNALE:
                        bl[f"{sig}_{dom}"] = var_scores[
                            ("voll_natuerlich", sig)][dom].astype(np.float32)
                    bl[f"entropie_{dom}"] = ent[dom].astype(np.float32)
                    bl[f"p_{dom}"] = p_dom[dom].astype(np.float32)
                    bl[f"y_{dom}"] = np.load(C._finde(os.path.join(
                        C.ORDNER["caches"],
                        f"p_{C.TASK}_{familie}_det_seed{seed}_{dom}.npz"))
                        )["y"].astype(np.int8)
                np.savez_compressed(zs, **bl)
            C.log(f"[SIGNALS] {familie}/seed {seed}: signals computed.")
    if not zeilen_ddu:
        C.abbruch("signals: no signals computed (features / caches missing?).")
    for name, kopf, zeilen in (
            ("ddu_seeds_natural.csv",
             ["arch", "seed", "fit_menge", "kovarianz", "ebene", "signal",
              "domaene", "schwelle", "wert"], zeilen_ddu),):
        ziel = C._sicher(C.ORDNER["signale"], name)
        # An existing CSV must be reproduced: each of its rows must be among the new rows
        # with the same value. Otherwise the run stops and the file stays as it is.
        if os.path.exists(ziel):
            with open(ziel, newline="", encoding="utf-8") as f:
                alte = {tuple(r[:-1]): r[-1] for r in list(csv.reader(f))[1:]}
            neue = {tuple(str(x) for x in z[:-1]): str(z[-1]) for z in zeilen}
            verletzt = [k for k, v in alte.items()
                        if k in neue and neue[k] != v]
            fehlend = [k for k in alte if k not in neue]
            if verletzt or fehlend:
                C.abbruch(f"{name}: superset watchdog -- {len(verletzt)} "
                          f"differing / {len(fehlend)} missing old rows. "
                          "Frozen signals would be changed.")
            C.log(f"[SIGNALS] {name}: {len(alte)} old rows contained bit-identically "
                  "(superset ok), file is extended.")
        with open(ziel, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(kopf)
            w.writerows(zeilen)
        C.log(f"[SIGNALS] written: {ziel} ({len(zeilen)} rows)")
    C.manifest_schreiben(C.ORDNER["signale"], "manifest_signale.json",
                         {"signal_quelle": quelle,
                          "schwellen": dict(C.SCHWELLEN),
                          "fit_mengen": {k: int(len(v))
                                         for k, v in fit_mengen.items()},
                          "bal_seed": C.BAL_SEED,
                          "hinweis": "Monte Carlo signals: mc_dropout.py (manifest_mc_dropout.json)"},
                         skript="uncertainty.py")
    kernreport(zeilen_ddu, fkt)


def kernreport(zeilen_ddu, fkt):
    """Print a summary: mean and 95 % t-interval over the seeds, at the primary threshold."""
    print("\n" + "=" * 78)
    print("CORE REPORT  (mean [95 % t-CI] over seeds; primary threshold 0.1288)")
    print("=" * 78)
    def zeige(zeilen, sig_idx, wert_idx, filt):
        gruppen = {}
        for z in zeilen:
            if not filt(z) or z[wert_idx] == "":
                continue
            gruppen.setdefault((z[0], z[sig_idx]), []).append(float(z[wert_idx]))
        for (arch, sig), v in sorted(gruppen.items()):
            m, sd, lo, hi, n, _ = fkt["kennzahlen"](v)
            print(f"  {arch:<11}{sig:<20}{m:>8.4f}  [{lo:.4f}, {hi:.4f}]  n={n}")
    print("-- level 1 (cohort separation), primary density + entropy --")
    zeige(zeilen_ddu, 5, 8, lambda z: z[4] == "ebene1_ood" and
          (z[5] == "softmax_entropie" or (z[2] == "voll_natuerlich"
                                          and z[3] == "klassenspezifisch")))
    print("-- level 2 transfer, threshold 0.1288 --")
    zeige(zeilen_ddu, 5, 8, lambda z: z[4] == "ebene2_fehler"
          and z[6] == "transfer" and z[7] == "0.1288"
          and (z[5] == "softmax_entropie" or (z[2] == "voll_natuerlich"
                                              and z[3] == "klassenspezifisch")))
    print("   (Monte Carlo signals: mc_dropout.py)")
    print("=" * 78)


def main_signals(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args(argv)
    config.ensure_run_folders()
    daten = C.lade_natural()
    signale(daten, C.lade_eicu(daten))



def main(argv=None):
    ap = argparse.ArgumentParser(description="Prediction caches and level-1 / level-2 signals.")
    ap.add_argument("--caches", action="store_true")
    ap.add_argument("--signals", action="store_true")
    a = ap.parse_args(argv)
    if not (a.caches or a.signals):
        ap.print_help()
        return 0
    config.ensure_run_folders()
    daten = C.lade_natural()
    eicu = C.lade_eicu(daten)
    if a.caches:
        caches(daten, eicu)
    if a.signals:
        signale(daten, eicu)
    return 0


if __name__ == "__main__":
    sys.exit(main())
