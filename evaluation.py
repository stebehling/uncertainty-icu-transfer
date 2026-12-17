"""
evaluation.py: computes performance, calibration and selective prediction and writes the tables.

What it is for
    The models predict in-hospital mortality. This file measures how good the predictions are
    on the internal test set (MIMIC-IV) and on the external cohort (eICU-CRD): AUROC, AUPRC
    lift, Brier score, expected calibration error (ECE) and calibration slope, for the single
    models and for their deep ensembles. It also computes level 3 (selective prediction): the
    errors that remain when the most uncertain patients are deferred. Last, it writes Table 3
    (discrimination and calibration of the models and their deep ensembles) and the values
    shown in the levels figure (nine uncertainty measures at level 1 (cohort separation), level 2 (error
    detection) and level 3, for three model families).
Reads
    The trained models (checkpoints) in config.MODELS.
    The patient-level files config.SIGNALS/scores_*.npz and mc_mi_*.npz. They stay on the
    local machine.
    The summary CSV files in config.SIGNALS and config.REPORT.
Writes
    In config.REPORT: leistung_natural.csv, reliability_bins_natural.csv, ebene3_natural.csv,
    kurven_natural.npz, kalibrierung_kennzahlen.csv, kalibrierung_dezile.csv,
    auprc_natural.csv, ebene3_e14.csv, mc_mi_share_natural.csv.
    In config.APPENDIX: table_2_ensemble_rows.csv/.md (the deep-ensemble rows of Table 3),
    table_3.csv/.md (Table 3) and table_3_cells.csv/.md (the values shown in the levels
    figure).
Checks
    The Brier score recomputed from the stored predictions must match leistung_natural.csv.
    Temperature scaling must multiply the calibration slope by T and keep the intercept.
    The logistic regression must converge.
    The labels must be the same for all seeds, and the cohorts must have the expected size.
    The ensemble AUROC and the mean single-model AUROC must match the stored files.
    Every scores file must hold the Monte Carlo logit variance for both cohorts.
    The level 3 values recomputed for the entropy must match ebene3_natural.csv.
    The total uncertainty must equal the aleatoric part plus the mutual information.
    The table of the values of the levels figure must have ten seeds per cell and all 81 cells, and the
    aleatoric part must be almost equal to the total uncertainty.
    The section comments below give the tolerances.
How to run
    python evaluation.py --evaluate       (performance and calibration, then level 3)
    python evaluation.py --performance    (AUPRC, calibration slope, ensemble performance)
    python evaluation.py --levels         (level 3 of the deep ensembles and of the Monte
                                           Carlo mutual information; share of the mutual
                                           information in the total uncertainty)
    python evaluation.py --tables         (Table 3 and the values shown in the levels figure)
    or through run_pipeline.py --evaluate / --performance / --levels / --tables / --all
"""
from __future__ import annotations

import argparse
import csv
import numpy as np
import os
import pandas as pd
import re
import sys
import torch
import torch.nn.functional as F
from pathlib import Path
from sklearn.metrics import average_precision_score
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import common as C  # noqa: E402
from models import architectures as A  # noqa: E402


# ==========================================================================================
# Section 1: discrimination and calibration of the single models
# ------------------------------------------------------------------------------------------
# This section computes, for every deterministic model: AUROC, Brier score, expected
# calibration error (ECE) before and after temperature scaling, and the reliability bins.
# The numbers go into Table 3 (discrimination and calibration of the models and their deep
# ensembles) and into the calibration figure (before and after transfer). The deterministic
# model families are the entries of common.FAMILIEN with the variant "det".
#
# Reads:    config.MODELS/modell_ihm_<family>_seed<n>.pt of the deterministic model families;
#           the data through common.lade_natural (MIMIC-IV) and common.lade_eicu (eICU-CRD)
# Writes:   config.REPORT/leistung_natural.csv with the columns familie (model family), seed,
#           domaene (cohort), auroc, brier, ece_roh (ECE of the raw probabilities),
#           ece_temperatur (ECE after temperature scaling), temperatur (temperature T);
#           config.REPORT/reliability_bins_natural.csv with the columns familie, domaene,
#           skala (scale: "roh" = raw, "temperatur" = temperature-scaled), seed, bin,
#           kante_lo, kante_hi (lower and upper bin edge), mean_pred, obs_rate, n
# Run:      python evaluation.py --evaluate   (or run_pipeline.py --evaluate)
#
# The cohort is named in_domain (internal test set, MIMIC-IV) or transfer (external cohort,
# eICU-CRD) in all files.
#
# Temperature: T > 0 is found by minimising the binary cross-entropy on the validation part
# of the split (LBFGS on log T). ECE: the bin edges are the deciles of the probabilities
# pooled over the seeds, per family and cohort. The outer edges are set to 0 and 1. The raw
# and the temperature-scaled probabilities use the same edges.
# ==========================================================================================

def _logits(modell, X, batch=1024):
    """Return the logits of the model for X, computed in batches without gradients."""
    modell.eval()
    raus = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            raus.append(modell(X[i:i + batch].to(A.GERAET)).cpu())
    return torch.cat(raus)


def _temperatur(logits_val, y_val):
    """Find the temperature T > 0 that minimises the negative log-likelihood on the
    validation part. This measures and corrects the calibration; it never changes the labels."""
    logT = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=60)
    lv, yv = logits_val.detach(), y_val.detach()

    def schritt():
        opt.zero_grad()
        v = F.binary_cross_entropy_with_logits(lv / torch.exp(logT), yv)
        v.backward()
        return v
    opt.step(schritt)
    return float(torch.exp(logT).item())


def _ece(p, y, kanten):
    """Expected calibration error of the probabilities p for the bin edges `kanten`."""
    idx = np.clip(np.searchsorted(kanten, p, side="right") - 1, 0,
                  len(kanten) - 2)
    e, N = 0.0, len(p)
    for b in range(len(kanten) - 1):
        m = idx == b
        if m.any():
            e += m.sum() / N * abs(y[m].mean() - p[m].mean())
    return float(e)


def s6_leistung(daten, eicu):
    """Compute performance and calibration for every deterministic model family, seed and
    cohort. Writes leistung_natural.csv and reliability_bins_natural.csv."""
    from sklearn.metrics import roc_auc_score
    dom_X = {"in_domain": daten["Xte"], "transfer": eicu["X"]}
    dom_y = {"in_domain": daten["yte"].numpy().astype(int),
             "transfer": eicu["y"].astype(int)}
    z_l, z_r = [], []
    for familie, (arch, variante, _) in C.FAMILIEN.items():
        if variante != "det":
            continue
        roh, ska, temps = {d: {} for d in dom_X}, {d: {} for d in dom_X}, {}
        for seed in C.SEEDS:
            ck = C._finde(os.path.join(C.ORDNER["modelle"],
                                       f"modell_{C.TASK}_{familie}_seed{seed}.pt"))
            if ck is None:
                continue
            c = torch.load(ck, map_location="cpu", weights_only=False)
            C.seed_alles(seed)
            m = C.baue_modell_natural(c["best_hp"], familie)
            m.load_state_dict(c["state_dict"])
            Tw = _temperatur(_logits(m, daten["Xval"]), daten["yval"])
            temps[seed] = Tw
            for dom in dom_X:
                lg = _logits(m, dom_X[dom])
                roh[dom][seed] = torch.sigmoid(lg).numpy()
                ska[dom][seed] = torch.sigmoid(lg / Tw).numpy()
            del m
        if not temps:
            continue
        for dom in dom_X:
            y = dom_y[dom]
            pool = np.concatenate(list(roh[dom].values()))
            kanten = np.unique(np.quantile(pool, np.linspace(0, 1, 11)))
            kanten[0], kanten[-1] = 0.0, 1.0
            for seed in roh[dom]:
                pr, ps = roh[dom][seed], ska[dom][seed]
                z_l.append([familie, seed, dom,
                            round(roc_auc_score(y, pr), 5),
                            round(float(np.mean((pr - y) ** 2)), 5),
                            round(_ece(pr, y, kanten), 5),
                            round(_ece(ps, y, kanten), 5),
                            round(temps[seed], 4)])
                for skala, pp in (("roh", pr), ("temperatur", ps)):
                    idx = np.clip(np.searchsorted(kanten, pp, side="right")
                                  - 1, 0, len(kanten) - 2)
                    for b in range(len(kanten) - 1):
                        msk = idx == b
                        if msk.any():
                            z_r.append([familie, dom, skala, seed, b,
                                        round(float(kanten[b]), 5),
                                        round(float(kanten[b + 1]), 5),
                                        round(float(pp[msk].mean()), 5),
                                        round(float(y[msk].mean()), 5),
                                        int(msk.sum())])
        C.log(f"[PERFORMANCE] {familie}: performance / calibration over "
              f"{len(temps)} seeds (decile edges per family x domain, "
              "pooled over seeds).")
    for name, kopf, zeilen in (
            ("leistung_natural.csv",
             ["familie", "seed", "domaene", "auroc", "brier", "ece_roh",
              "ece_temperatur", "temperatur"], z_l),
            ("reliability_bins_natural.csv",
             ["familie", "domaene", "skala", "seed", "bin", "kante_lo",
              "kante_hi", "mean_pred", "obs_rate", "n"], z_r)):
        ziel = C._sicher(C.ORDNER["report"], name)
        with open(ziel, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(kopf)
            w.writerows(zeilen)
        C.log(f"[PERFORMANCE] written: {ziel} ({len(zeilen)} rows)")


def main_metrics(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args(argv)
    config.ensure_run_folders()
    daten = C.lade_natural()
    s6_leistung(daten, C.lade_eicu(daten))



# ==========================================================================================
# Section 2: calibration slope, intercept and decile table
# ------------------------------------------------------------------------------------------
# This section computes calibration measures at patient level: slope, intercept and
# calibration-in-the-large (CITL). It also writes a decile table that shows where the models
# over- or under-estimate the risk. The slope goes into Table 3. The decile table is the
# numerical basis of the reliability curves in the calibration figure.
#
# Reads:    config.SIGNALS/scores_<family>_seed<seed>.npz   (p_<cohort>, y_<cohort>; patient
#                                                             level)
#           config.REPORT/leistung_natural.csv               (brier, temperatur, ece_roh,
#                                                             ece_temperatur)
# Writes:   config.REPORT/kalibrierung_kennzahlen.csv        (regression results, long format)
#           config.REPORT/kalibrierung_dezile.csv            (decile detail, pooled over seeds)
# Checks:   - The Brier score recomputed from p and y must match the column `brier` of
#             leistung_natural.csv. The tolerance is 6e-6, which fits the five stored
#             decimals. (The messages call this check A1.)
#           - The temperature scaling must be consistent: dividing the logit by T must
#             multiply the slope by T and leave the intercept unchanged. This holds for any T.
#             It tests the logit arithmetic, the scaling and the regression against each
#             other, not T itself. (A2)
#           - IRLS must converge: change < 1e-10 within 100 iterations. (A3)
# Run:      python evaluation.py --performance
#
# What is computed (per family, seed, cohort and scale "roh" / "temperatur")
#   slope, intercept   logistic regression y ~ 1 + logit(p), fitted by IRLS without
#                      regularisation. Slope = 1 and intercept = 0 are ideal. A slope < 1
#                      means that the predictions are spread too wide (under-estimation at
#                      the bottom, over-estimation at the top).
#   citl               calibration-in-the-large: the intercept of the offset model with the
#                      slope fixed at 1
#   pred_mittel, obs_mittel, ece_dezil, n
#                      mean prediction, observed rate, decile ECE, number of patients
#   decile table       per decile of the pooled raw predictions: n, mean prediction, observed
#                      rate and their ratio. This is the numerical basis of the reliability
#                      curves.
#
# Diagnostic (printed only, never aborts): the decile ECE computed here is compared with
# `ece_roh` and `ece_temperatur` of leistung_natural.csv. A difference is expected, because
# section 1 may set its bin edges differently (edges from the raw deciles for both scales).
#
# Only summary values are written. The patient-level files are read on the local machine.
# ==========================================================================================

SKRIPT_STAND_CAL = "2.0 / 2026-12-12"
SEEDS = config.SEEDS
DOMS = ("in_domain", "transfer")
EPS = 1e-7
ANKER_TOLERANZ = 6e-6
T9 = 2.262          # 97.5 % quantile of the t distribution, 9 degrees of freedom (ten seeds)
N_BINS = 10


def abbruch(t):
    """Stop the run with an error message (abbruch = abort)."""
    raise SystemExit("ABORT (fail-fast): " + t)


def _sicher(name):
    """Return the output path for `name` inside config.REPORT. Abort if the path would lie
    outside this folder."""
    config.REPORT.mkdir(parents=True, exist_ok=True)
    ziel = (config.REPORT / name).resolve()
    if config.REPORT.resolve() not in ziel.parents:
        abbruch("output path outside of " + str(config.REPORT))
    return ziel


def logit(p):
    """Logit of p, with p clipped to [EPS, 1 - EPS]."""
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def irls(X, y, offset=None, max_iter=100):
    """Fit a logistic regression by iteratively reweighted least squares (IRLS).
    There is no regularisation term, so that the slope stays unbiased."""
    n, k = X.shape
    beta = np.zeros(k)
    off = np.zeros(n) if offset is None else np.asarray(offset, float)
    for _ in range(max_iter):
        eta = X @ beta + off
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(mu * (1 - mu), 1e-10, None)
        z = eta - off + (y - mu) / w
        A = X.T @ (w[:, None] * X)
        b = X.T @ (w * z)
        try:
            neu = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            abbruch("A3: IRLS singular (degenerate predictions?).")
        if np.max(np.abs(neu - beta)) < 1e-10:
            return neu
        beta = neu
    abbruch("A3: IRLS did not converge.")


def kalibrierung(p, y):
    """Return the slope and the intercept of the free model, and the CITL (the intercept
    when the slope is fixed at 1)."""
    L = logit(p)
    X = np.column_stack([np.ones_like(L), L])
    b = irls(X, y)
    citl = irls(np.ones((len(L), 1)), y, offset=L)[0]
    return float(b[1]), float(b[0]), float(citl)


def ece_dezil(p, y, kanten):
    """Expected calibration error over ten bins with the given bin edges `kanten` (quantiles
    of the predictions)."""
    idx = np.clip(np.digitize(p, kanten[1:-1]), 0, N_BINS - 1)
    e = 0.0
    for b in range(N_BINS):
        m = idx == b
        if m.sum():
            e += m.sum() / len(p) * abs(y[m].mean() - p[m].mean())
    return float(e)


def skaliere(p, T):
    """Apply temperature scaling to probabilities: sigmoid(logit(p) / T)."""
    return 1.0 / (1.0 + np.exp(-logit(p) / float(T)))


def mki(w):
    """Return the mean and the half-width of the 95 % t-interval over the seeds."""
    w = np.asarray(w, float)
    m = float(w.mean())
    return m, T9 * float(w.std(ddof=1)) / np.sqrt(len(w))


def main_calibration(argv=None):
    print("=" * 78)
    print("CALIBRATION METRICS  (patient level)")
    print(f"  script version: {SKRIPT_STAND_CAL}")
    print("=" * 78)
    pfad_le = config.REPORT / "leistung_natural.csv"
    if not pfad_le.exists():
        abbruch(f"{pfad_le} is missing (run run_pipeline.py --evaluate first).")
    le = pd.read_csv(pfad_le)

    fam = {}
    for pf in config.SIGNALS.glob("scores_*_seed*.npz"):
        m = re.match(r"scores_(.+)_seed(\d+)\.npz$", pf.name)
        if m:
            fam.setdefault(m.group(1), []).append(int(m.group(2)))
    # keep the model families of this package that have the complete set of seeds, in
    # alphabetical order
    familien = sorted(f for f, s in fam.items()
                      if sorted(s) == SEEDS and f in config.ALL_FAMILIES)
    if not familien:
        abbruch("no family with the complete set of 10 seeds found.")
    print(f"  families: {', '.join(familien)}")

    zeilen, dez_zeilen = [], []
    for familie in familien:
        pool = {dom: {"p": [], "y": []} for dom in DOMS}
        for seed in SEEDS:
            z = np.load(config.SIGNALS / f"scores_{familie}_seed{seed}.npz")
            for dom in DOMS:
                p = np.asarray(z[f"p_{dom}"], float).ravel()
                y = np.asarray(z[f"y_{dom}"], float).ravel()
                r = le[(le.familie == familie) & (le.seed == seed)
                       & (le.domaene == dom)]
                if len(r) != 1:
                    abbruch(f"leistung: {len(r)} rows for "
                            f"{familie}/{seed}/{dom}.")
                d_ = abs(float(((p - y) ** 2).mean()) - float(r.brier.iloc[0]))
                if d_ > ANKER_TOLERANZ:
                    abbruch(f"A1: Brier {familie}/{seed}/{dom} deviates by "
                            f"{d_:.2e} -- not the same predictions.")
                T = float(r.temperatur.iloc[0])
                pool[dom]["p"].append(p)
                pool[dom]["y"].append(y)

                for skala, pp in (("roh", p), ("temperatur", skaliere(p, T))):
                    s_, i_, c_ = kalibrierung(pp, y)
                    kanten = np.quantile(pp, np.linspace(0, 1, N_BINS + 1))
                    zeilen.append({
                        "familie": familie, "seed": seed, "domaene": dom,
                        "skala": skala, "n": len(p), "temperatur": round(T, 4),
                        "slope": round(s_, 5), "intercept": round(i_, 5),
                        "citl": round(c_, 5),
                        "pred_mittel": round(float(pp.mean()), 5),
                        "obs_mittel": round(float(y.mean()), 5),
                        "ece_dezil": round(ece_dezil(pp, y, kanten), 5)})
                # check (A2): temperature scaling must multiply the slope by T and leave the
                # intercept unchanged
                s_roh = zeilen[-2]["slope"]
                s_tmp = zeilen[-1]["slope"]
                if abs(s_tmp - s_roh * T) > 1e-4 * max(1.0, abs(s_tmp)):
                    abbruch(f"A2: {familie}/{seed}/{dom}: slope_temp "
                            f"{s_tmp:.5f} != slope_roh*T "
                            f"{s_roh * T:.5f} -- scaling or regression "
                            "is faulty.")
                if abs(zeilen[-1]["intercept"] - zeilen[-2]["intercept"]) > 1e-3:
                    abbruch(f"A2: {familie}/{seed}/{dom}: intercept changes "
                            "under scaling.")

        # decile table of the raw predictions, pooled over the seeds
        for dom in DOMS:
            p = np.concatenate(pool[dom]["p"])
            y = np.concatenate(pool[dom]["y"])
            kanten = np.quantile(p, np.linspace(0, 1, N_BINS + 1))
            idx = np.clip(np.digitize(p, kanten[1:-1]), 0, N_BINS - 1)
            for b in range(N_BINS):
                m = idx == b
                if not m.sum():
                    continue
                pm, om = float(p[m].mean()), float(y[m].mean())
                dez_zeilen.append({
                    "familie": familie, "domaene": dom, "dezil": b + 1,
                    "n": int(m.sum()), "kante_lo": round(float(kanten[b]), 6),
                    "kante_hi": round(float(kanten[b + 1]), 6),
                    "pred_mittel": round(pm, 6), "obs_rate": round(om, 6),
                    "verhaeltnis": round(om / pm, 4) if pm > 0 else np.nan})
        print(f"  [OK] {familie}  (A1-A3 passed)")

    df = pd.DataFrame(zeilen)
    dz = pd.DataFrame(dez_zeilen)
    df.to_csv(_sicher("kalibrierung_kennzahlen.csv"), index=False)
    dz.to_csv(_sicher("kalibrierung_dezile.csv"), index=False)
    print(f"\n  written: kalibrierung_kennzahlen.csv ({len(df)} rows)")
    print(f"           kalibrierung_dezile.csv ({len(dz)} rows)")

    print("\n" + "-" * 78)
    print("SLOPE and INTERCEPT, raw, mean +- 95 % interval over 10 seeds")
    print(f"{'Family':<12}{'Domain':<11}{'Slope':>18}{'Intercept':>18}"
          f"{'CITL':>10}{'ECE':>9}")
    for familie in familien:
        for dom in DOMS:
            g = df[(df.familie == familie) & (df.domaene == dom)
                   & (df.skala == "roh")]
            s, hs = mki(g.slope)
            i_, hi = mki(g.intercept)
            print(f"{familie:<12}{dom:<11}{s:>10.4f} ±{hs:>6.4f}"
                  f"{i_:>10.4f} ±{hi:>6.4f}{g.citl.mean():>10.4f}"
                  f"{g.ece_dezil.mean():>9.4f}")

    print("\n" + "-" * 78)
    print("OVER- and UNDER-ESTIMATION: lowest 3 deciles and top decile "
          "(raw, pooled)")
    print(f"{'Family':<12}{'Domain':<11}{'low pred':>12}{'low obs':>11}"
          f"{'factor':>8}{'top pred':>11}{'top obs':>10}{'factor':>8}")
    for familie in familien:
        for dom in DOMS:
            g = dz[(dz.familie == familie) & (dz.domaene == dom)]
            lo = g[g.dezil <= 3]
            hi = g[g.dezil == N_BINS]
            lp = (lo.pred_mittel * lo.n).sum() / lo.n.sum()
            lo_ = (lo.obs_rate * lo.n).sum() / lo.n.sum()
            hp = float(hi.pred_mittel.iloc[0])
            ho = float(hi.obs_rate.iloc[0])
            print(f"{familie:<12}{dom:<11}{lp:>12.4f}{lo_:>11.4f}"
                  f"{lo_ / lp:>7.1f}x{hp:>11.4f}{ho:>10.4f}{ho / hp:>7.2f}x")

    print("\n" + "-" * 78)
    print("DIAGNOSTIC: own decile ECE against the stored values "
          "(a deviation is expected)")
    print(f"{'Family':<12}{'Domain':<11}{'raw own':>11}{'raw stored':>11}"
          f"{'diff':>9}{'temp own':>12}{'temp stored':>12}{'diff':>9}")
    for familie in familien:
        for dom in DOMS:
            g = df[(df.familie == familie) & (df.domaene == dom)]
            gr = le[(le.familie == familie) & (le.domaene == dom)]
            er = g[g.skala == "roh"].ece_dezil.mean()
            et = g[g.skala == "temperatur"].ece_dezil.mean()
            sr, st = gr.ece_roh.mean(), gr.ece_temperatur.mean()
            print(f"{familie:<12}{dom:<11}{er:>11.4f}{sr:>11.4f}{er - sr:>+9.4f}"
                  f"{et:>12.4f}{st:>12.4f}{et - st:>+9.4f}")

    print("\n  Slope 1 and intercept 0 are ideal. Slope < 1 means predictions")
    print("  spread too wide: under-estimation at the bottom, over-estimation")
    print("  at the top. CITL measures location alone (slope fixed at 1).")
    print("  The decile table is the numerical basis of the reliability curves.")
    print("=" * 78)



# ==========================================================================================
# Section 3: AUPRC, prevalence and lift
# ------------------------------------------------------------------------------------------
# This section computes the AUPRC (average precision), the prevalence and the AUPRC lift on
# the internal test set (MIMIC-IV) and on the external cohort (eICU-CRD). The values feed the
# AUPRC columns of Table 3 (performance after transfer).
#
# Reads:    config.SIGNALS/scores_<family>_seed<seed>.npz   (p_<cohort>, y_<cohort>; patient
#                                                             level)
#           config.REPORT/leistung_natural.csv               (brier, auroc)
# Writes:   config.REPORT/auprc_natural.csv                  (one row per family, seed, cohort)
# Checks:   The Brier score recomputed from the same p and y must match the column `brier` of
#           leistung_natural.csv. The tolerance is 6e-6, which fits the five stored decimals.
# Run:      python evaluation.py --performance
#
# What is computed (per family, seed, cohort)
#   auprc        average precision (sklearn average_precision_score, the step-wise area under
#                the precision-recall curve)
#   praevalenz   prevalence: the share of positive cases. It equals the AUPRC of a random
#                ranking of the same cohort (the baseline). Raw AUPRC values can be compared
#                across cohorts only together with this baseline.
#   auprc_lift   auprc / praevalenz: the factor over chance. It can be compared across
#                cohorts, in the same way as the skill of the cross-entropy.
#
# Only summary values are written. The patient-level files are read on the local machine.
# ==========================================================================================

SKRIPT_STAND_AUPRC = "2.0 / 2026-12-12"








def main_auprc(argv=None):
    print("=" * 78)
    print("AUPRC  MIMIC test set and eICU  (Table 3)")
    print(f"  script version: {SKRIPT_STAND_AUPRC}")
    print("=" * 78)
    pfad_le = config.REPORT / "leistung_natural.csv"
    if not pfad_le.exists():
        abbruch(f"{pfad_le} is missing (run run_pipeline.py --evaluate first).")
    le = pd.read_csv(pfad_le)

    fam = {}
    for pf in config.SIGNALS.glob("scores_*_seed*.npz"):
        m = re.match(r"scores_(.+)_seed(\d+)\.npz$", pf.name)
        if m:
            fam.setdefault(m.group(1), []).append(int(m.group(2)))
    # keep the model families of this package that have the complete set of seeds, in
    # alphabetical order
    familien = sorted(f for f, s in fam.items()
                      if sorted(s) == SEEDS and f in config.ALL_FAMILIES)
    if not familien:
        abbruch("no family with the complete set of 10 seeds found.")
    print(f"  families: {', '.join(familien)}")

    zeilen = []
    for familie in familien:
        for seed in SEEDS:
            z = np.load(config.SIGNALS / f"scores_{familie}_seed{seed}.npz")
            for dom in DOMS:
                p = np.asarray(z[f"p_{dom}"], float).ravel()
                y = np.asarray(z[f"y_{dom}"], float).ravel()
                r = le[(le.familie == familie) & (le.seed == seed)
                       & (le.domaene == dom)]
                if len(r) != 1:
                    abbruch(f"leistung: {len(r)} rows for "
                            f"{familie}/{seed}/{dom}.")
                d_ = abs(float(((p - y) ** 2).mean()) - float(r.brier.iloc[0]))
                if d_ > ANKER_TOLERANZ:
                    abbruch(f"check: Brier {familie}/{seed}/{dom} deviates by "
                            f"{d_:.2e} -- not the same predictions.")
                ap = float(average_precision_score(y, p))
                prev = float(y.mean())
                zeilen.append({"familie": familie, "seed": seed,
                               "domaene": dom, "n": len(p),
                               "praevalenz": round(prev, 5),
                               "auprc": round(ap, 5),
                               "auprc_lift": round(ap / prev, 4),
                               "auroc": float(r.auroc.iloc[0])})
        print(f"  [OK] {familie}  (Brier check passed)")

    df = pd.DataFrame(zeilen)
    df.to_csv(_sicher("auprc_natural.csv"), index=False)
    print(f"\n  written: auprc_natural.csv ({len(df)} rows)")
    print("\n" + "-" * 78)
    print("AUPRC, mean +- 95 % interval over 10 seeds")
    print(f"{'Family':<11}{'Domain':<11}{'AUPRC':>17}{'Baseline':>12}"
          f"{'Lift':>8}{'AUROC':>9}")
    for familie in familien:
        for dom in DOMS:
            g = df[(df.familie == familie) & (df.domaene == dom)]
            m, h = mki(g.auprc)
            print(f"{familie:<11}{dom:<11}{m:>10.4f} ±{h:>5.4f}"
                  f"{g.praevalenz.mean():>12.4f}{g.auprc_lift.mean():>8.2f}"
                  f"{g.auroc.mean():>9.4f}")
    print("\n  Baseline = prevalence of the cohort (AUPRC of a random ranking).")
    print("  Compare raw AUPRC across cohorts only together with the baseline;")
    print("  the lift (AUPRC / prevalence) is the comparable quantity.")
    print("=" * 78)



# ==========================================================================================
# Section 4: performance of the deep ensembles
# ------------------------------------------------------------------------------------------
# This section computes the deep-ensemble rows of Table 3: AUROC, AUPRC lift, calibration
# slope and ECE. An ensemble predicts with the mean probability of the ten seed models of one
# model family. The section also gives the loss of each ensemble after transfer.
#
# Reads:    config.SIGNALS/scores_<family>_seed<seed>.npz   (p_<cohort>, y_<cohort>; patient
#                                                             level)
#           config.REPORT/mi_ensemble_natural.csv            (deep-ensemble results, for the
#                                                             second check)
#           config.REPORT/leistung_natural.csv               (written by section 1, for the
#                                                             third check)
# Writes:   config.APPENDIX/table_2_ensemble_rows.csv / .md  (the deep-ensemble rows of
#                                                             Table 3)
# Checks:   - The labels y must be identical across the seeds, that is, the test set has the
#             same order (printed as A1).
#           - The ensemble AUROC per family and cohort must reproduce mi_ensemble_natural.csv
#             (rows with ebene 'leistung' and groesse 'p_quer_leistung', column wert_voll)
#             within 1e-4 (A2).
#           - The mean single-model AUROC (a control) must reproduce leistung_natural.csv
#             within 1e-4 (A3).
#           If the second or the third check fails, nothing is written. The results must
#           agree with the files that the same run wrote before.
# Run:      python evaluation.py --performance
#
# Column names: ebene = level (here 'leistung' = performance), groesse = quantity,
# wert_voll = value of the full ensemble, p_quer = ensemble mean probability.
#
# For each base model family (GRU, LSTM, Transformer) the code forms the ensemble mean p_quer
# of the ten seed models. Per cohort it then computes: auroc, auprc, lift = AUPRC /
# prevalence, slope and intercept of the logistic recalibration (IRLS without
# regularisation), ece_roh (ECE over the deciles of the ensemble prediction), and the
# transfer loss (in_domain minus transfer) for AUROC and lift. It also gives the jackknife
# range for AUROC and slope: the smallest and the largest value over the ten ensembles of
# nine members.
# ==========================================================================================

SKRIPT_STAND_ENS = "2.0 / 2026-12-12"
# pairs (display name, family name in the files)
FAM = [(config.LABELS[f], f) for f in config.BASE_FAMILIES]   # (GRU, GRU_det), (LSTM, LSTM_det), (Transformer, T1_det)
DOMS_PAIRS = [("in_domain", "in-domain"), ("transfer", "transfer")]

# results (True or False) of the checks of this section
pruefungen = []




def pruefe(k, text, ok, detail=""):
    """Store the result of one check and print PASS or FAIL (pruefe = check)."""
    pruefungen.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {k}  {text}" + (f"   ({detail})" if detail else ""))


def logit_ens(p):
    """Logit of p, with p clipped to [EPS, 1 - EPS]."""
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def irls_ens(z, y, iters=50):
    """Fit the logistic recalibration y ~ 1 + z by Newton (IRLS) steps.
    Returns (intercept, slope)."""
    X = np.column_stack([np.ones_like(z), z])
    beta = np.zeros(2)
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-(X @ beta)))
        w = mu * (1 - mu)
        step = np.linalg.solve((X * w[:, None]).T @ X + 1e-10 * np.eye(2), X.T @ (y - mu))
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(beta[0]), float(beta[1])


def ece_dezile(p, y):
    """Expected calibration error over ten bins. The bin edges are the deciles of p."""
    kanten = np.quantile(p, np.linspace(0, 1, 11))
    ix = np.clip(np.digitize(p, kanten[1:-1]), 0, 9)
    return float(sum((ix == b).mean() * abs(y[ix == b].mean() - p[ix == b].mean())
                     for b in range(10) if (ix == b).any()))


def kennzahlen(p, y):
    """Return AUROC, AUPRC, lift, slope, intercept and decile ECE of one probability vector
    (kennzahlen = key figures)."""
    pi = y.mean()
    a, b = irls_ens(logit_ens(p), y)
    return {"auroc": float(roc_auc_score(y, p)), "auprc": float(average_precision_score(y, p)),
            "lift": float(average_precision_score(y, p)) / pi, "slope": b, "intercept": a,
            "ece_roh": ece_dezile(p, y)}


def main_ensemble_performance(argv=None):
    print("=" * 78)
    print("TABLE 3  ensemble rows from the member predictions")
    print(f"  script version: {SKRIPT_STAND_ENS}")
    print("=" * 78)
    config.APPENDIX.mkdir(parents=True, exist_ok=True)
    ens = pd.read_csv(config.REPORT / "mi_ensemble_natural.csv", dtype={"schwelle": str})
    le = pd.read_csv(config.REPORT / "leistung_natural.csv")
    zeilen = []
    a2, a3 = 0.0, 0.0
    for name, fam in FAM:
        P, Y = {d: [] for d, _ in DOMS_PAIRS}, {d: None for d, _ in DOMS_PAIRS}
        for seed in SEEDS:
            z = np.load(config.SIGNALS / f"scores_{fam}_seed{seed}.npz")
            for dom, _ in DOMS_PAIRS:
                p = np.asarray(z[f"p_{dom}"], float).ravel()
                y = np.asarray(z[f"y_{dom}"], float).ravel()
                if Y[dom] is not None and not np.array_equal(y, Y[dom]):
                    abbruch(f"A1: {fam}/{dom}: y differs between seeds.")
                Y[dom] = y
                P[dom].append(p)
        zeile = {"familie": name}
        for dom, dname in DOMS_PAIRS:
            Pm = np.stack(P[dom])
            k = kennzahlen(Pm.mean(0), Y[dom])
            # jackknife: leave out one member at a time, which gives ten ensembles of nine
            jk = [kennzahlen(np.delete(Pm, i, 0).mean(0), Y[dom]) for i in range(len(SEEDS))]
            for kk, v in k.items():
                zeile[f"{kk}_{dom}"] = v
            zeile[f"auroc_jack_{dom}"] = f"{min(j['auroc'] for j in jk):.3f}-{max(j['auroc'] for j in jk):.3f}"
            zeile[f"slope_jack_{dom}"] = f"{min(j['slope'] for j in jk):.3f}-{max(j['slope'] for j in jk):.3f}"
            r = ens[(ens.familie == fam) & (ens.ebene == "leistung") & (ens.domaene == dom)]
            if len(r) != 1:
                abbruch(f"A2: mi_ensemble leistung {fam}/{dom}: {len(r)} rows.")
            a2 = max(a2, abs(float(r.wert_voll.iloc[0]) - k["auroc"]))
            einzel = float(le[(le.familie == fam) & (le.domaene == dom)].auroc.mean())
            a3 = max(a3, abs(einzel - float(np.mean([roc_auc_score(Y[dom], p) for p in P[dom]]))))
            zeile[f"einzel_auroc_{dom}"] = einzel
        zeile["auroc_verlust"] = zeile["auroc_in_domain"] - zeile["auroc_transfer"]
        zeile["lift_in_domain_minus_transfer"] = zeile["lift_in_domain"] - zeile["lift_transfer"]
        zeilen.append(zeile)
        print(f"  {name:<12} AUROC {zeile['auroc_in_domain']:.3f} -> {zeile['auroc_transfer']:.3f} "
              f"(loss {zeile['auroc_verlust']:.3f})  lift {zeile['lift_in_domain']:.2f} -> "
              f"{zeile['lift_transfer']:.2f}  slope {zeile['slope_in_domain']:.2f} -> "
              f"{zeile['slope_transfer']:.2f}  ECE {zeile['ece_roh_in_domain']:.3f} -> "
              f"{zeile['ece_roh_transfer']:.3f}")
    pruefe("A1", "y identical across seeds in both cohorts", True)
    pruefe("A2", "ensemble AUROC reproduces mi_ensemble_natural.csv (< 1e-4)", a2 < 1e-4, f"{a2:.2e}")
    pruefe("A3", "single-model mean reproduces leistung_natural.csv (< 1e-4)", a3 < 1e-4, f"{a3:.2e}")
    if not all(pruefungen):
        print("\nRESULT: consistency checks failed, NOTHING written.")
        raise SystemExit(1)
    df = pd.DataFrame(zeilen)
    df.to_csv(config.APPENDIX / "table_2_ensemble_rows.csv", index=False)
    with open(config.APPENDIX / "table_2_ensemble_rows.md", "w", encoding="utf-8") as f:
        f.write("| Model | AUROC, in-domain | AUROC, transfer | Paired loss | AUPRC lift, in-domain / transfer | Slope, in-domain | Slope, transfer |\n|---|---|---|---|---|---|---|\n")
        for _, r in df.iterrows():
            f.write(f"| Deep ensemble of the {r.familie} | {r.auroc_in_domain:.3f} | {r.auroc_transfer:.3f} | "
                    f"{r.auroc_verlust:.3f} | {r.lift_in_domain:.2f} / {r.lift_transfer:.2f} | "
                    f"{r.slope_in_domain:.2f} | {r.slope_transfer:.2f} |\n")
        f.write("\nEnsemble = mean of the ten seed models' probabilities (6); one ensemble per family, "
                "no seed interval. Jackknife ranges (nine-member ensembles) in the CSV.\n")
    print(f"  written: {config.APPENDIX.name}/table_2_ensemble_rows.csv / .md")
    print("=" * 78)



# ==========================================================================================
# Section 5: level 3 (selective prediction) of the single models
# ------------------------------------------------------------------------------------------
# This section computes the risk-coverage curves, the area under the risk-coverage curve
# (AURC), the excess AURC (E-AURC) and the risk at 80 % coverage. The results feed the level 3
# values shown in the levels figure and the curves (risk-coverage) of the deferral figure.
#
# Reads:    config.SIGNALS/scores_<family>_seed<n>.npz: the patient-level uncertainty scores,
#           with the Monte Carlo logit variance mc_epistemisch_<cohort> that mc_dropout.py
#           adds
# Writes:   config.REPORT/ebene3_natural.csv with the columns arch (architecture), familie,
#           seed, signal (uncertainty measure), domaene, schwelle (threshold), aurc, eaurc,
#           risiko80 (risk at 80 % coverage);
#           config.REPORT/kurven_natural.npz with the risk-coverage curves on the coverage
#           grid of 96 points, under the keys <family>__<signal>__<cohort>, plus the key
#           'coverage'
# Checks:   Every scores file must hold mc_epistemisch_<cohort> for both cohorts. Otherwise
#           the level 3 rows of the logit variance would be missing without any notice. Run
#           mc_dropout.py first.
# Run:      python evaluation.py --evaluate   (or run_pipeline.py --evaluate)
#           This section itself needs no raw data.
#
# Convention: patients are accepted in ascending order of the uncertainty score. The risk is
# the error rate of the accepted patients (error = the prediction at the primary threshold
# 0.1288 differs from the label). AURC is the exact mean over all ranks. E-AURC = AURC minus
# the AURC of the oracle ordering (the best possible order). The risk at 80 % coverage is
# read off the curve.
# ==========================================================================================

# coverage grid of the stored curves (Gitter = grid): 96 points from 0.05 to 1.0
COVERAGE_GITTER = np.round(np.linspace(0.05, 1.0, 96), 6)


def _risk_coverage(score, fehler):
    """Risk-coverage metrics of one uncertainty score (`fehler` = error, 0 or 1 per patient).
    Patients are accepted in ascending order of uncertainty; risk = error rate of the
    accepted patients. AURC is exact over all ranks; E-AURC = AURC - AURC_optimal.
    Returns (aurc, eaurc, risk at 80 % coverage, curve on COVERAGE_GITTER as float32)."""
    o = np.argsort(score, kind="stable")
    f = fehler[o].astype(np.float64)
    kum = np.cumsum(f) / np.arange(1, len(f) + 1)
    aurc = float(kum.mean())
    f_opt = np.sort(fehler.astype(np.float64))
    aurc_opt = float((np.cumsum(f_opt) / np.arange(1, len(f) + 1)).mean())
    ks = np.maximum((COVERAGE_GITTER * len(f)).astype(int), 1) - 1
    kurve = kum[ks]
    r80 = float(kum[max(int(0.8 * len(f)) - 1, 0)])
    return aurc, aurc - aurc_opt, r80, kurve.astype(np.float32)


def s7_ebene3():
    """Compute level 3 for every uncertainty score stored in the scores files, per model
    family, seed and cohort. Writes ebene3_natural.csv and kurven_natural.npz."""
    z3, kurven = [], {}
    prim = C.SCHWELLEN[0][1]
    for familie, (arch, variante, _) in C.FAMILIEN.items():
        if variante != "det":
            continue
        for seed in C.SEEDS:
            zs = C._finde(os.path.join(C.ORDNER["signale"],
                                       f"scores_{familie}_seed{seed}.npz"))
            if zs is None:
                continue
            S_ = np.load(zs)
            fehlt = [d for d in ("in_domain", "transfer")
                     if f"mc_epistemisch_{d}" not in S_.files]
            if fehlt:
                C.abbruch(f"{os.path.basename(zs)} carries no Monte Carlo logit variance "
                          f"for {fehlt} -- run mc_dropout.py (run_pipeline.py --mc) "
                          "before --evaluate.")
            for dom in ("in_domain", "transfer"):
                y = S_[f"y_{dom}"].astype(int)
                fehler = ((S_[f"p_{dom}"] > prim).astype(int) != y).astype(int)
                sig = {"dichte": S_[f"dichte_{dom}"],
                       "softmax_entropie": S_[f"entropie_{dom}"]}
                for v_ in ("rmd", "gmm_klasse", "gda_l2"):
                    k_ = f"{v_}_{dom}"
                    if k_ in S_.files:
                        sig[v_] = S_[k_]
                sig["mc_epistemisch"] = S_[f"mc_epistemisch_{dom}"]   # Monte Carlo logit variance
                for name, sc in sig.items():
                    aurc, eaurc, r80, kurve = _risk_coverage(
                        np.asarray(sc, float), fehler)
                    z3.append([arch, familie, seed, name, dom, "0.1288",
                               round(aurc, 5), round(eaurc, 5),
                               round(r80, 5)])
                    kurven.setdefault(
                        f"{familie}|{name}|{dom}", []).append(kurve)
            C.log(f"[LEVEL 3] {familie}/seed {seed}: level 3 computed.")
    if not z3:
        C.abbruch("level 3: no scores found -- run --signals first.")
    ziel = C._sicher(C.ORDNER["report"], "ebene3_natural.csv")
    with open(ziel, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arch", "familie", "seed", "signal", "domaene",
                    "schwelle", "aurc", "eaurc", "risiko80"])
        w.writerows(z3)
    C.log(f"[LEVEL 3] written: {ziel} ({len(z3)} rows)")
    npz = {k.replace("|", "__"): np.stack(v) for k, v in kurven.items()}
    npz["coverage"] = COVERAGE_GITTER.astype(np.float32)
    np.savez_compressed(C._sicher(C.ORDNER["report"], "kurven_natural.npz"),
                        **npz)
    C.log(f"[LEVEL 3] written: kurven_natural.npz ({len(kurven)} curve families "
          f"x {len(COVERAGE_GITTER)} grid points)")


def main_selective(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args(argv)
    config.ensure_run_folders()
    s7_ebene3()



# ==========================================================================================
# Section 6: level 3 of the deep ensembles and of the Monte Carlo dropout mutual information
# ------------------------------------------------------------------------------------------
# This section repeats level 3 for two more groups of uncertainty measures: those of the deep
# ensembles and the mutual information (MI) from Monte Carlo dropout. The results feed the
# level 3 values of these measures shown in the levels figure.
#
# Reads:    config.SIGNALS/scores_<family>_seed<n>.npz and mc_mi_<family>_seed<n>.npz
#           (patient level, they stay on the local machine); config.REPORT/ebene3_natural.csv
# Writes:   config.REPORT/ebene3_e14.csv (summary values only)
# Checks:   - The cohorts must have the expected size (7,298 in_domain / 66,934 transfer) and
#             the labels must be identical across the seeds. (The messages call this A1.)
#           - The risk-coverage computation repeated here must reproduce the softmax_entropie
#             (predictive entropy) rows of ebene3_natural.csv for every family, seed and
#             cohort to 6e-6. This tolerance covers the rounding of the stored values to 5
#             decimals. (A2)
#           - The identity U_total = U_aleatoric + U_epistemic must hold to 1e-9, and
#             U_epistemic >= -1e-9. (A3)
# Run:      python evaluation.py --levels
#
# What it computes. The analysis is descriptive. It was declared post hoc, after the level 1
# and level 2 results were known.
#   (a) Deep ensemble, for every reported family with ten complete seeds and for both
#       cohorts. The predictor is p_bar = mean of the ten member probabilities. The error
#       label is e = 1[1(p_bar > threshold) != y]. The uncertainty measures are
#       U_total = H(p_bar), U_aleatoric and U_epistemic (the mutual information). The metrics
#       are AURC, E-AURC and the risk at 80 % coverage. Variability: a leave-one-member-out
#       jackknife (ten ensembles of nine), reported as a range. This range is NOT a
#       confidence interval.
#   (b) Monte Carlo dropout MI, for the families GRU, LSTM and T1 (the Transformer), per
#       seed. The measures come from mc_mi_*.npz, which mc_dropout.py writes: the
#       decomposition, on the probability scale, of the Monte Carlo passes of the same model.
#       The error label is that of the deterministic prediction of the same family and seed
#       (the same convention as in section 5). The results are compared, paired by seed,
#       with the softmax entropy from ebene3_natural.csv.
#
# Metric convention: risk_coverage repeats _risk_coverage of section 5 exactly. Stable
# ascending sort by the uncertainty measure; patients are accepted from the bottom; risk =
# error rate of the accepted patients; AURC = mean of the cumulative error rate over ALL
# ranks; E-AURC = AURC minus the oracle AURC (errors sorted ascending); risk@80 = cumulative
# rate at rank floor(0.8 n) - 1.
# ==========================================================================================

SKRIPT_STAND_L3 = "2.0 / 2026-12-12"
SEEDS_L3 = list(config.SEEDS)
N_SOLL = {"in_domain": 7298, "transfer": 66934}  # expected number of patients per cohort
SCHWELLE = config.THRESHOLD                      # classification threshold
MC_FAMILIEN = tuple(config.BASE_FAMILIES)        # GRU_det, LSTM_det, T1_det
EPS_L3 = 1e-12




def _sicher_l3(name):
    """Return the output path for `name` inside config.REPORT. Abort if the path would lie
    outside this folder."""
    config.REPORT.mkdir(parents=True, exist_ok=True)
    ziel = (config.REPORT / name).resolve()
    if config.REPORT.resolve() not in ziel.parents:
        abbruch("output path outside of " + str(config.REPORT))
    return ziel


def H(p):
    """Binary entropy in nats. The probabilities are clipped to [EPS_L3, 1 - EPS_L3]."""
    p = np.clip(np.asarray(p, float), EPS_L3, 1 - EPS_L3)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def risk_coverage(score, fehler):
    """Same computation as _risk_coverage of section 5, without the curve on the grid.
    Returns (AURC, E-AURC, risk@80)."""
    o = np.argsort(score, kind="stable")
    f = fehler[o].astype(np.float64)
    kum = np.cumsum(f) / np.arange(1, len(f) + 1)
    aurc = float(kum.mean())
    f_opt = np.sort(fehler.astype(np.float64))
    aurc_opt = float((np.cumsum(f_opt) / np.arange(1, len(f) + 1)).mean())
    r80 = float(kum[max(int(config.COVERAGE * len(f)) - 1, 0)])
    return aurc, aurc - aurc_opt, r80


def mi_groessen(P):
    """Split the uncertainty of an ensemble, given a probability matrix of shape (members, n).
    Returns p_bar, U_total, U_aleatoric and U_epistemic. Aborts if the identity
    U_total = U_aleatoric + U_epistemic or U_epistemic >= 0 is violated (tolerance 1e-9)."""
    p_quer = P.mean(0)
    u_ges = H(p_quer)
    u_alea = H(P).mean(0)
    u_epi = u_ges - u_alea
    if np.max(np.abs(u_ges - (u_alea + u_epi))) > 1e-9 \
            or np.min(u_epi) < -1e-9:
        abbruch("A3: MI identity / non-negativity violated.")
    return p_quer, u_ges, u_alea, u_epi


def main_level3(argv=None):
    ap = argparse.ArgumentParser(description="Level 3 (AURC, E-AURC, risk@80) for deep ensembles and MC-dropout MI; "
                                             "writes REPORT/ebene3_e14.csv.")
    ap.parse_args(argv)

    print("=" * 78)
    print("LEVEL 3 FOR DEEP ENSEMBLES AND MC-MI")
    print(f"  Script version: {SKRIPT_STAND_L3}")
    print("=" * 78)

    pfad_e3 = config.REPORT / "ebene3_natural.csv"
    if not pfad_e3.exists():
        abbruch(f"{pfad_e3} missing (run the pipeline's evaluate stage first).")
    e3 = pd.read_csv(pfad_e3)

    fam = {}
    for pf in config.SIGNALS.glob("scores_*_seed*.npz"):
        m = re.match(r"scores_(.+)_seed(\d+)\.npz$", pf.name)
        if m:
            fam.setdefault(m.group(1), []).append(int(m.group(2)))
    familien = sorted(f for f, s in fam.items()
                      if sorted(s) == SEEDS_L3 and f in config.REPORTED_FAMILIES)
    if not familien:
        abbruch("no reported family with ten complete seeds found.")
    print(f"  Families: {', '.join(familien)}\n")

    zeilen = []
    for familie in familien:
        P = {dom: [] for dom in DOMS}
        Y = {}
        ENT = {dom: [] for dom in DOMS}
        for seed in SEEDS_L3:
            z = np.load(config.SIGNALS / f"scores_{familie}_seed{seed}.npz")
            for dom in DOMS:
                p = np.asarray(z[f"p_{dom}"], float).ravel()
                y = np.asarray(z[f"y_{dom}"], float).ravel()
                if len(p) != N_SOLL[dom]:
                    abbruch(f"A1: {familie}/{seed}/{dom}: {len(p)} rows.")
                if dom in Y:
                    if not np.array_equal(Y[dom], y):
                        abbruch(f"A1: y differs ({familie}/{seed}/{dom}).")
                else:
                    Y[dom] = y
                P[dom].append(p)
                ENT[dom].append(np.asarray(z[f"entropie_{dom}"],
                                           float).ravel())

        # check (A2): the level 3 values recomputed here for the entropy must match the rows
        # of ebene3_natural.csv, per seed
        for dom in DOMS:
            for i, seed in enumerate(SEEDS_L3):
                fe = ((P[dom][i] > SCHWELLE).astype(int)
                      != Y[dom].astype(int)).astype(int)
                aurc, eaurc, r80 = risk_coverage(ENT[dom][i], fe)
                r = e3[(e3.familie == familie) & (e3.seed == seed)
                       & (e3.signal == "softmax_entropie")
                       & (e3.domaene == dom)]
                if len(r) != 1:
                    abbruch(f"A2: ebene3_natural has no unique row for "
                            f"{familie}/{seed}/{dom}.")
                for name, ist, soll in (("aurc", aurc, r.aurc),
                                        ("eaurc", eaurc, r.eaurc),
                                        ("risiko80", r80, r.risiko80)):
                    if abs(ist - float(soll.iloc[0])) > 6e-6:
                        abbruch(f"A2: {name} {familie}/{seed}/{dom}: "
                                f"{ist:.5f} vs {float(soll.iloc[0]):.5f} -- "
                                "metric convention differs.")

        # (a) deep ensemble: all ten members ("voll" = full), then the ten jackknife
        # ensembles that leave out one member each
        P_ = {dom: np.stack(P[dom]) for dom in DOMS}
        mengen = [("voll", list(range(10)))] + \
                 [(f"jack_ohne_{SEEDS_L3[i]}", [j for j in range(10) if j != i])
                  for i in range(10)]
        for name, idx in mengen:
            for dom in DOMS:
                p_quer, u_ges, u_alea, u_epi = mi_groessen(P_[dom][idx])
                fe = ((p_quer > SCHWELLE).astype(int)
                      != Y[dom].astype(int)).astype(int)
                for sig, werte in (("mi_gesamt", u_ges),
                                   ("mi_aleatorisch", u_alea),
                                   ("mi_epistemisch", u_epi)):
                    aurc, eaurc, r80 = risk_coverage(werte, fe)
                    zeilen.append(["ensemble", familie, name, sig, dom,
                                   SCHWELLE, round(aurc, 5), round(eaurc, 5),
                                   round(r80, 5),
                                   round(float(fe.mean()), 5)])
        print(f"  [OK] {familie}  (A1-A3 passed, ensemble computed)")

    # (b) Monte Carlo dropout MI against the error label of the deterministic prediction,
    # paired per seed
    for familie in MC_FAMILIEN:
        if familie not in familien:
            continue
        fehlend = [s for s in SEEDS_L3
                   if not (config.SIGNALS / f"mc_mi_{familie}_seed{s}.npz").exists()]
        if fehlend:
            print(f"  [!] {familie}: mc_mi missing for seeds {fehlend}, "
                  "MC-MI part skipped.")
            continue
        for seed in SEEDS_L3:
            zmi = np.load(config.SIGNALS / f"mc_mi_{familie}_seed{seed}.npz")
            zsc = np.load(config.SIGNALS / f"scores_{familie}_seed{seed}.npz")
            for dom in DOMS:
                p_det = np.asarray(zsc[f"p_{dom}"], float).ravel()
                y = np.asarray(zsc[f"y_{dom}"], float).ravel()
                fe = ((p_det > SCHWELLE).astype(int)
                      != y.astype(int)).astype(int)
                for sig, schluessel in (("mi_gesamt", "mi_ges"),
                                        ("mi_aleatorisch", "mi_alea"),
                                        ("mi_epistemisch", "mi_epi")):
                    werte = np.asarray(zmi[f"{schluessel}_{dom}"],
                                       float).ravel()
                    aurc, eaurc, r80 = risk_coverage(werte, fe)
                    zeilen.append(["mc_mi", familie, str(seed), sig, dom,
                                   SCHWELLE, round(aurc, 5), round(eaurc, 5),
                                   round(r80, 5), round(float(fe.mean()), 5)])
        print(f"  [OK] {familie}  (MC-MI level 3 computed)")

    df = pd.DataFrame(zeilen, columns=["verfahren", "familie", "mitglied",
                                       "signal", "domaene", "schwelle",
                                       "aurc", "eaurc", "risiko80",
                                       "fehlerrate_voll"])
    df.to_csv(_sicher_l3("ebene3_e14.csv"), index=False)
    print(f"\n  written: ebene3_e14.csv ({len(df)} rows)")

    print("\n" + "-" * 78)
    print("TRANSFER: ensemble (H(p_bar) as signal) against single-model entropy")
    print(f"{'Family':<12}{'E-AURC ens.':>13}{'jack range':>20}"
          f"{'E-AURC det':>12}{'R@80 ens.':>11}{'R@80 det':>10}"
          f"{'error ens.':>12}{'det':>7}")
    for familie in familien:
        g = df[(df.verfahren == "ensemble") & (df.familie == familie)
               & (df.domaene == "transfer") & (df.signal == "mi_gesamt")]
        voll = g[g.mitglied == "voll"].iloc[0]
        jack = g[g.mitglied != "voll"]
        d = e3[(e3.familie == familie) & (e3.signal == "softmax_entropie")
               & (e3.domaene == "transfer")]
        print(f"{familie:<12}{voll.eaurc:>13.4f}"
              f"   [{jack.eaurc.min():.4f}; {jack.eaurc.max():.4f}] "
              f"{d.eaurc.mean():>12.4f}{voll.risiko80:>11.4f}"
              f"{d.risiko80.mean():>10.4f}{voll.fehlerrate_voll:>12.4f}"
              f"{'':>7}")
    print("\n  (the deterministic error rate at full coverage is not a column of ebene3_natural;\n"
          "  the mc_mi rows of ebene3_e14.csv carry it as fehlerrate_voll.)")

    print("\nTRANSFER: MC-MI against entropy, paired per seed "
          "(E-AURC difference, negative = MI better)")
    for familie in MC_FAMILIEN:
        g = df[(df.verfahren == "mc_mi") & (df.familie == familie)
               & (df.domaene == "transfer")]
        if not len(g):
            continue
        ent = e3[(e3.familie == familie) & (e3.signal == "softmax_entropie")
                 & (e3.domaene == "transfer")].sort_values("seed")
        for sig in ("mi_gesamt", "mi_epistemisch"):
            s_ = g[g.signal == sig].copy()
            s_["seed"] = s_.mitglied.astype(int)
            s_ = s_.sort_values("seed")
            d = np.asarray(s_.eaurc) - np.asarray(ent.eaurc)
            h = T9 * d.std(ddof=1) / np.sqrt(len(d))
            print(f"  {familie:<12}{sig:<16} E-AURC {s_.eaurc.mean():.4f}  "
                  f"diff {d.mean():+.4f} [{d.mean() - h:+.4f}; "
                  f"{d.mean() + h:+.4f}]")
    print("\n  Metric convention: mirror of the pipeline's level 3, check A2 passed per family/seed/domain.")
    print("  Jackknife ranges are correlated re-uses of the same members, not confidence intervals.")
    print("=" * 78)



# ==========================================================================================
# Section 6b: share of the mutual information in the total predictive uncertainty
# ------------------------------------------------------------------------------------------
# This section gives the share that the text of the article states for Monte Carlo dropout:
# mean mutual information divided by mean total uncertainty, both taken over all patients of
# a cohort.
#
# Reads:    config.SIGNALS/mc_mi_<family>_seed<n>.npz (patient level, they stay on the local
#           machine; written by mc_dropout.py)
# Writes:   config.REPORT/mc_mi_share_natural.csv with the columns familie (model family),
#           seed, domaene (cohort), mi_mittel (mean mutual information), gesamt_mittel (mean
#           total uncertainty), mi_anteil (share = mi_mittel / gesamt_mittel)
# Checks:   Every file must hold the expected number of patients. The share must lie between
#           0 and 1.
# Run:      python evaluation.py --levels
#
# The article reports the mean of the share over the ten seeds, per model family and cohort.
# ==========================================================================================

def mi_share(mi, total):
    """Mean mutual information divided by mean total uncertainty."""
    return float(np.mean(mi) / np.mean(total))


def main_mi_share(argv=None):
    """Write the share of the mutual information per model family, seed and cohort."""
    rows = []
    for family in MC_FAMILIEN:
        for seed in SEEDS_L3:
            path = config.SIGNALS / f"mc_mi_{family}_seed{seed}.npz"
            if not path.exists():
                abbruch(f"{path} missing (run the Monte Carlo stage first).")
            with np.load(path) as z:
                for dom in DOMS:
                    mi = np.asarray(z[f"mi_epi_{dom}"], float).ravel()
                    total = np.asarray(z[f"mi_ges_{dom}"], float).ravel()
                    if len(mi) != N_SOLL[dom] or len(total) != N_SOLL[dom]:
                        abbruch(f"{family}/{seed}/{dom}: {len(mi)} rows.")
                    share = mi_share(mi, total)
                    if not 0.0 <= share <= 1.0:
                        abbruch(f"{family}/{seed}/{dom}: share {share:.4f} outside of [0, 1].")
                    rows.append([family, seed, dom, round(float(mi.mean()), 7), round(float(total.mean()), 7), round(share, 7)])
    table = pd.DataFrame(rows, columns=["familie", "seed", "domaene", "mi_mittel", "gesamt_mittel", "mi_anteil"])
    table.to_csv(_sicher_l3("mc_mi_share_natural.csv"), index=False)
    print("SHARE OF THE MUTUAL INFORMATION IN THE TOTAL UNCERTAINTY (Monte Carlo dropout, mean over the seeds)")
    for (family, dom), group in table.groupby(["familie", "domaene"], sort=False):
        print(f"  {family:<10}{dom:<11}{100 * group.mi_anteil.mean():.2f} %")
    print(f"  written: mc_mi_share_natural.csv ({len(table)} rows)")
    return 0



# ==========================================================================================
# Section 7: Table 3
# ------------------------------------------------------------------------------------------
# This section writes Table 3 of the paper: discrimination and calibration of the models
# (GRU, LSTM, Transformer) and of their deep ensembles, on the internal test set and after
# transfer. The text of the paper on model performance after transfer quotes the same cells.
#
# Reads:    config.REPORT/leistung_natural.csv        (AUROC per family, seed and cohort)
#           config.REPORT/auprc_natural.csv           (AUPRC lift)
#           config.REPORT/kalibrierung_kennzahlen.csv (calibration slope, raw scale)
#           config.APPENDIX/table_2_ensemble_rows.csv (deep-ensemble rows from section 4;
#               optional: when this file is missing, the ensemble rows are left out)
# Writes:   config.APPENDIX/table_3.md, config.APPENDIX/table_3.csv
# Checks:   none beyond the arithmetic. A cell without data is written as "n/a" instead of a
#           value.
# Run:      python evaluation.py --tables
#
# Cells: means over the ten seeds. The paired AUROC loss (in_domain minus transfer, per seed)
# carries a 95 % t-interval across the seeds. AUROC and loss have three decimals, lift and
# slope have two. Python's string formatting does the rounding.
# ==========================================================================================

# pairs (display name, family name in the files)
BASE = [(config.LABELS[f], f) for f in config.BASE_FAMILIES]  # ("GRU", "GRU_det"), ("LSTM", "LSTM_det"), ("Transformer", "T1_det")
ENSEMBLE_NAME = {"GRU": "GRU", "LSTM": "LSTM", "Transformer": "transformer"}   # "Deep ensemble of the ..."
# header row of Table 3 (Kopf = header)
KOPF = ["Model", "AUROC, in-domain", "AUROC, transfer", "Paired loss [seed interval]",
        "AUPRC lift, in-domain / transfer", "Slope, in-domain", "Slope, transfer"]


def interval(v):
    """Return (mean, lower, upper) with a 95 % t-interval across the seeds; nan for no data."""
    v = np.asarray(pd.to_numeric(pd.Series(v), errors="coerce").dropna(), float)
    if len(v) == 0:
        return (np.nan, np.nan, np.nan)
    if len(v) == 1:
        return (float(v[0]),) * 3
    h = T9 * v.std(ddof=1) / np.sqrt(len(v))
    return (float(v.mean()), float(v.mean() - h), float(v.mean() + h))


def f(x, d=3):
    """Format x with d decimals; a missing value becomes the text 'n/a'."""
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def table_rows():
    """Return the rows of Table 3 as lists of formatted cells: first the three base model
    families, then their deep ensembles."""
    leist = pd.read_csv(config.REPORT / "leistung_natural.csv")
    auprc = pd.read_csv(config.REPORT / "auprc_natural.csv")
    kal = pd.read_csv(config.REPORT / "kalibrierung_kennzahlen.csv")
    p_ens = config.APPENDIX / "table_2_ensemble_rows.csv"
    ensr = pd.read_csv(p_ens) if p_ens.exists() else None

    rows = []
    for name, fam in BASE:
        r = {}
        for dom in ("in_domain", "transfer"):
            g = leist[(leist.familie == fam) & (leist.domaene == dom)]
            r[f"auroc_{dom}"] = interval(g.auroc)
            ga = auprc[(auprc.familie == fam) & (auprc.domaene == dom)]
            r[f"lift_{dom}"] = interval(ga.auprc_lift)
            gk = kal[(kal.familie == fam) & (kal.domaene == dom) & (kal.skala == "roh")]
            r[f"slope_{dom}"] = interval(gk.slope)
        w = leist[leist.familie == fam].pivot_table(index="seed", columns="domaene", values="auroc")
        r["loss"] = interval(w["in_domain"] - w["transfer"])
        rows.append([name, f(r["auroc_in_domain"][0]), f(r["auroc_transfer"][0]),
                     f"{f(r['loss'][0])} [{f(r['loss'][1])}; {f(r['loss'][2])}]",
                     f"{f(r['lift_in_domain'][0], 2)} / {f(r['lift_transfer'][0], 2)}",
                     f(r["slope_in_domain"][0], 2), f(r["slope_transfer"][0], 2)])
    if ensr is None:
        print(f"  [!] {p_ens.name} not found; the deep-ensemble rows are left out.")
    else:
        for _, r in ensr.iterrows():
            nm = ENSEMBLE_NAME.get(r.familie, r.familie)
            rows.append([f"Deep ensemble of the {nm}", f"{float(r.auroc_in_domain):.3f}",
                         f"{float(r.auroc_transfer):.3f}", f"{float(r.auroc_verlust):.3f}",
                         f"{float(r.lift_in_domain):.2f} / {float(r.lift_transfer):.2f}",
                         f"{float(r.slope_in_domain):.2f}", f"{float(r.slope_transfer):.2f}"])
    return rows


def main_table3(argv=None):
    ap = argparse.ArgumentParser(
        description="Write Table 3 (discrimination and calibration in-domain and after transfer) "
                    "as table_3.md and table_3.csv into config.APPENDIX.")
    ap.parse_args(argv)
    rows = table_rows()
    config.APPENDIX.mkdir(parents=True, exist_ok=True)
    md = ["# Table 3. Mortality discrimination and calibration in-domain and after external transfer", "",
          "| " + " | ".join(KOPF) + " |", "|" + "---|" * len(KOPF)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    md += ["", "Means over ten training seeds; paired loss = AUROC in-domain minus AUROC transfer per seed, "
           "with the 95 % t-interval across the seeds. Deep ensembles: mean-probability ensemble of the ten "
           "seed models, no seed interval."]
    with open(config.APPENDIX / "table_3.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    with open(config.APPENDIX / "table_3.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(KOPF)
        for r in rows:
            w.writerow(r)
    print(f"written: {config.APPENDIX / 'table_3.md'} and table_3.csv ({len(rows)} rows)")
    return 0



# ==========================================================================================
# Section 8: the values shown in the levels figure
# ------------------------------------------------------------------------------------------
# The levels figure shows the uncertainty measures at the three levels. This section builds the table
# of its values: nine uncertainty measures x three levels x three base model families. The
# cells are the means over ten seeds (deep ensembles: one value), rounded once to three
# decimals. Names that end in _T4 or _t4, and main_table4, belong to this section.
#
# Reads:    config.SIGNALS/ddu_seeds_natural.csv, mc_seeds_natural.csv;
#           config.REPORT/mc_mi_seeds_natural.csv, mi_ensemble_natural.csv,
#           ebene3_natural.csv, ebene3_e14.csv
# Writes:   config.APPENDIX/table_3_cells.csv and .md (these two files hold the values shown
#           in the levels figure)
# Checks:   - There must be ten seeds per uncertainty measure, family and level (deep
#             ensembles: one row for the full ensemble plus the jackknife range), and all 81
#             cells must be present. (The messages call this A1.)
#           - The aleatoric part must lie within ALEA_TOL of the total uncertainty, for Monte
#             Carlo dropout and for the deep ensemble. (A3)
# Run:      python evaluation.py --tables
# ==========================================================================================
from decimal import Decimal, ROUND_HALF_UP  # noqa: E402

# ALEA_TOL: largest allowed |aleatoric - total| per cell. The limit was set on 2026-10-06,
# before level 3 was inspected.
ALEA_TOL = 0.001
# Name used inside the code -> name shown in the table (ZEILEN_T4 below gives the row order).
SIGNALNAMEN = {
    "Predictive entropy": "Single model: predictive entropy",
    "MC dropout: predictive entropy": "MC dropout: predictive entropy (U_total)",
    "MC dropout: aleatoric part": "MC dropout: aleatoric part (U_alea)",
    "MC-dropout MI (epistemic)": "MC dropout: mutual information (MI)",
    "MC dropout: logit variance": "MC dropout: logit variance (epistemic)",
    "Deep ensemble (total)": "Deep ensemble: predictive entropy (U_total)",
    "Deep ensemble: aleatoric part": "Deep ensemble: aleatoric part (U_alea)",
    "Deep ensemble: mutual information": "Deep ensemble: mutual information (MI)",
    "Mahalanobis density (class-specific)": "Density: class-conditional Gaussian",
}


def _dez(x):
    """Return x as a Decimal in its shortest decimal form: 0.76247 stays 0.76247 and does
    not become the binary fraction 0.762469999..."""
    return Decimal(repr(float(x)))


def intervall(w):
    """Return the mean and the bounds of the 95 % t-interval across the seeds. The mean is
    computed exactly in decimal arithmetic (the stored values have five decimals), so that
    the rounding in runde() does not depend on binary rounding errors. The difference to
    numpy.mean is of order 1e-16."""
    w = np.asarray(w, float)
    h = float(T9 * w.std(ddof=1) / np.sqrt(len(w)))
    m = float(sum(_dez(v) for v in w) / Decimal(len(w)))
    return m, m - h, m + h


def runde(x, nk=3):
    """Round x half-up to nk decimals, on its decimal form (runde = round). Apply this ONCE
    to the unrounded value. Never round a cell that is already rounded: 0.76247 -> 0.7625 ->
    0.763 would be wrong; the correct cell is 0.762."""
    x = float(x)
    if not np.isfinite(x):
        return "nan"
    q = _dez(x).quantize(Decimal(1).scaleb(-nk), rounding=ROUND_HALF_UP)
    if q == 0:
        q = abs(q)                      # never print "-0.000"
    return f"{q:.{nk}f}"


SIG_T4 = str(config.SIGNALS)
REP_T4 = str(config.REPORT)
APP_T4 = str(config.APPENDIX)
# (row label, architecture name in the seed files, family name in the ensemble and level 3
# files). The seed files are the *_seeds_natural.csv files, with one value per training seed.
ARCH_T4 = [("GRU", "GRU", "GRU_det"), ("LSTM", "LSTM", "LSTM_det"), ("Transformer", "T1", "T1_det")]
if [f for _, _, f in ARCH_T4] != list(config.BASE_FAMILIES):
    raise SystemExit("evaluation.py (values of the levels figure): ARCH_T4 and config.BASE_FAMILIES name different families.")
TAU_T4 = str(config.THRESHOLD)            # "0.1288"; the seed files store the threshold as text
# rows (Zeilen) by the name used inside the code, from bottom to top as the figure draws
# them (the table lists them from top to bottom)
ZEILEN_T4 = ["Mahalanobis density (class-specific)", "MC dropout: logit variance", "Deep ensemble: mutual information",
             "Deep ensemble: aleatoric part", "Deep ensemble (total)", "MC-dropout MI (epistemic)",
             "MC dropout: aleatoric part", "MC dropout: predictive entropy", "Predictive entropy"]
EBENEN_T4 = ["E1", "E2", "E3"]            # level (Ebene) 1, 2 and 3
# pairs (total, aleatoric part) of the entropy decomposition, for the check that the two
# are almost equal (A3)
ALEA_PAARE_T4 = [("MC dropout", "MC dropout: predictive entropy", "MC dropout: aleatoric part"),
                 ("Deep ensemble", "Deep ensemble (total)", "Deep ensemble: aleatoric part")]
# results (True or False) of the checks of this section
pruefungen_t4 = []


def pruefe_t4(k, text, ok, detail=""):
    """Store the result of one check and print PASS or FAIL."""
    pruefungen_t4.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {k}  {text}" + (f"   ({detail})" if detail else ""))


def tabellenname(sname):
    """Return the name of the uncertainty measure as the table shows it (plain text)."""
    return SIGNALNAMEN[sname]


def lies_csv_t4(name, ordner):
    """Read one summary CSV file from its folder (`ordner`). In the text columns schwelle
    (threshold), fit_menge (fit set), kovarianz (covariance) and mitglied (ensemble member),
    NaN becomes ''. The column schwelle stays text."""
    p = os.path.join(ordner, name)
    if not os.path.exists(p):
        abbruch(f"{p} is missing.")
    d = pd.read_csv(p, dtype={"schwelle": str})
    for c in ("schwelle", "fit_menge", "kovarianz", "mitglied"):
        if c in d.columns:
            d[c] = d[c].fillna("").astype(str)
    return d


def nur_hauptdichte(g):
    """Keep the main variant of the representation density: the one with a class-specific
    covariance. Rows with a 'tied' covariance are dropped."""
    if "kovarianz" in g.columns:
        k = g.kovarianz.astype(str).str.lower()
        g2 = g[~k.str.contains("tied")]
        if len(g2) != 10 and len(g2) > 0:
            g2 = g2[(k.loc[g2.index] == "") | k.loc[g2.index].str.contains("klass|class|voll|full")]
        return g2
    return g


def seeds10(g, was):
    """Abort unless g has exactly ten rows (one per seed). Return the mean and the 95 %
    t-interval of its values. `was` (what) names the cell in the abort message."""
    if len(g) != 10:
        extra = ""
        if "kovarianz" in g.columns:
            extra = f"; kovarianz values: {sorted(g.kovarianz.astype(str).unique())}"
        abbruch(f"A1: {was}: {len(g)} instead of 10 seeds{extra}.")
    return intervall(g.wert if "wert" in g.columns else g.eaurc)


def main_table4(argv=None):
    """Build the values shown in the levels figure from the summary files and write them as
    table_3_cells.csv / .md."""
    print("=" * 78)
    print(f"VALUES OF {config.figure_label('levels').upper()}  Uncertainty measures across the three levels, three families (cells)")
    print("=" * 78)
    os.makedirs(APP_T4, exist_ok=True)
    dd = lies_csv_t4("ddu_seeds_natural.csv", SIG_T4)
    mm = lies_csv_t4("mc_mi_seeds_natural.csv", REP_T4)
    mc = lies_csv_t4("mc_seeds_natural.csv", SIG_T4)
    en = lies_csv_t4("mi_ensemble_natural.csv", REP_T4)
    e3 = lies_csv_t4("ebene3_natural.csv", REP_T4)
    e14 = lies_csv_t4("ebene3_e14.csv", REP_T4)

    def e14_diagnose(was):
        sp = [c for c in ("verfahren", "familie", "mitglied", "signal", "domaene") if c in e14.columns]
        print(f"  [DIAGNOSIS] {was} -- columns: {list(e14.columns)}")
        print("  combinations (verfahren, familie, signal, domaene), first 40:")
        print(e14[sp].drop_duplicates().head(40).to_string())
        abbruch("A1: ebene3_e14 filter is empty, see the diagnosis above.")

    D = {}  # D[(family label, uncertainty measure, level)] = (mean, lower, upper)
    for anz, kurz, fam in ARCH_T4:
        # entropy and representation density (dichte): levels 1 and 2 from
        # ddu_seeds_natural.csv, level 3 from ebene3_natural.csv
        for sname, sig in (("Predictive entropy", "softmax_entropie"),
                           ("Mahalanobis density (class-specific)", "dichte")):
            g = dd[(dd.arch == kurz) & (dd.signal == sig) & (dd.ebene == "ebene1_ood") & (dd.schwelle == "")]
            if sig == "dichte":
                g = nur_hauptdichte(g[(g.fit_menge == "voll_natuerlich")])
            D[(anz, sname, "E1")] = seeds10(g, f"{sig} E1 {kurz}")
            g = dd[(dd.arch == kurz) & (dd.signal == sig) & (dd.ebene == "ebene2_fehler")
                   & (dd.domaene == "transfer") & (dd.schwelle == TAU_T4)]
            if sig == "dichte":
                g = nur_hauptdichte(g[(g.fit_menge == "voll_natuerlich")])
            D[(anz, sname, "E2")] = seeds10(g, f"{sig} E2 {kurz}")
            g = e3[(e3.familie == fam) & (e3.signal == sig) & (e3.domaene == "transfer")]
            D[(anz, sname, "E3")] = seeds10(g, f"{sig} E3 {fam}")
        # Monte Carlo dropout, total / aleatoric part / MI: levels 1 and 2 from
        # mc_mi_seeds_natural.csv (rows with variante (variant) "mittel" = mean), level 3
        # from ebene3_e14.csv (rows with verfahren (method) "mc_mi")
        for sname, sig in (("MC dropout: predictive entropy", "mi_gesamt"),
                           ("MC dropout: aleatoric part", "mi_aleatorisch"),
                           ("MC-dropout MI (epistemic)", "mi_epistemisch")):
            g = mm[(mm.arch == kurz) & (mm.variante == "mittel") & (mm.signal == sig) & (mm.ebene == "ebene1_ood")]
            D[(anz, sname, "E1")] = seeds10(g, f"{sig} E1 {kurz}")
            g = mm[(mm.arch == kurz) & (mm.variante == "mittel") & (mm.signal == sig)
                   & (mm.ebene == "ebene2_fehler") & (mm.domaene == "transfer") & (mm.schwelle == TAU_T4)]
            D[(anz, sname, "E2")] = seeds10(g, f"{sig} E2 {kurz}")
            g = e14[(e14.verfahren == "mc_mi") & (e14.familie == fam) & (e14.signal == sig)
                    & (e14.domaene == "transfer")]
            if "mitglied" in g.columns:
                g = g[~g.mitglied.str.startswith("jack")]      # MC dropout: one row per seed
            if len(g) == 0:
                e14_diagnose(f"mc_mi {sig} E3 {fam}")
            D[(anz, sname, "E3")] = seeds10(g, f"mc_mi {sig} E3 {fam}")
        # logit variance of the Monte Carlo passes: levels 1 and 2 from mc_seeds_natural.csv,
        # level 3 from ebene3_natural.csv
        g = mc[(mc.arch == kurz) & (mc.signal == "mc_epistemisch") & (mc.ebene == "ebene1_ood")]
        D[(anz, "MC dropout: logit variance", "E1")] = seeds10(g, f"mc_epistemisch E1 {kurz}")
        g = mc[(mc.arch == kurz) & (mc.signal == "mc_epistemisch") & (mc.ebene == "ebene2_fehler")
               & (mc.domaene == "transfer") & (mc.schwelle == TAU_T4)]
        D[(anz, "MC dropout: logit variance", "E2")] = seeds10(g, f"mc_epistemisch E2 {kurz}")
        g = e3[(e3.familie == fam) & (e3.signal == "mc_epistemisch") & (e3.domaene == "transfer")]
        D[(anz, "MC dropout: logit variance", "E3")] = seeds10(g, f"mc_epistemisch E3 {fam}")
        # deep ensembles: one value plus the jackknife range (smallest and largest value)
        for sname, sig in (("Deep ensemble (total)", "mi_gesamt"),
                           ("Deep ensemble: aleatoric part", "mi_aleatorisch"),
                           ("Deep ensemble: mutual information", "mi_epistemisch")):
            g = en[(en.familie == fam) & (en.groesse == sig) & (en.ebene == "ebene1_ood")]
            if len(g) != 1:
                abbruch(f"A1: ensemble {sig} E1 {fam}: {len(g)} rows.")
            r = g.iloc[0]; D[(anz, sname, "E1")] = (float(r.wert_voll), float(r.jack_min), float(r.jack_max))
            g = en[(en.familie == fam) & (en.groesse == sig) & (en.ebene == "ebene2_fehler")
                   & (en.domaene == "transfer") & (en.schwelle == TAU_T4)]
            if len(g) != 1:
                abbruch(f"A1: ensemble {sig} E2 {fam}: {len(g)} rows.")
            r = g.iloc[0]; D[(anz, sname, "E2")] = (float(r.wert_voll), float(r.jack_min), float(r.jack_max))
            g = e14[(e14.verfahren == "ensemble") & (e14.familie == fam) & (e14.signal == sig)
                    & (e14.domaene == "transfer")]
            voll = g[g.mitglied == "voll"] if "mitglied" in g.columns else g
            if len(voll) == 0:
                e14_diagnose(f"ensemble {sig} E3 {fam}")
            if len(voll) != 1:
                abbruch(f"A1: ensemble {sig} E3 {fam}: {len(voll)} full-ensemble rows.")
            jack = g[g.mitglied.str.startswith("jack")] if "mitglied" in g.columns else g.iloc[0:0]
            m = float(voll.eaurc.iloc[0])
            lo, hi = (float(jack.eaurc.min()), float(jack.eaurc.max())) if len(jack) else (m, m)
            D[(anz, sname, "E3")] = (m, lo, hi)
        print(f"  {anz:<12} read")

    erwartet = {(a, z, eb) for a, _, _ in ARCH_T4 for z in ZEILEN_T4 for eb in EBENEN_T4}
    if set(D) != erwartet:
        abbruch(f"A1: cells incomplete or superfluous: missing {sorted(erwartet - set(D))[:3]}, "
                f"surplus {sorted(set(D) - erwartet)[:3]}.")

    # check (A3): the aleatoric part against the total uncertainty, per family and level
    for kurzname, n_ges, n_alea in ALEA_PAARE_T4:
        for eb in EBENEN_T4:
            abw = {a: abs(D[(a, n_alea, eb)][0] - D[(a, n_ges, eb)][0]) for a, _, _ in ARCH_T4}
            wo = max(abw, key=abw.get)
            pruefe_t4(f"A3_{eb}_{kurzname}", f"aleatoric = total within {ALEA_TOL}",
                      abw[wo] <= ALEA_TOL, f"largest deviation {abw[wo]:.5f} at {wo}")
    # print every cell
    print("\n  [EXTRACT] cells (GRU / LSTM / Transformer), three decimals, rounded once:")
    for sname in ZEILEN_T4[::-1]:
        for eb in EBENEN_T4:
            print(f"    {tabellenname(sname):<46} {eb}: "
                  + " / ".join(runde(D[(a, sname, eb)][0], 3) for a, _, _ in ARCH_T4))

    # write the cells to a file (in any case, also when a check has failed)
    rows = []
    for sname in ZEILEN_T4[::-1]:
        row = {"signal": tabellenname(sname)}
        for eb in EBENEN_T4:
            row[eb] = " / ".join(runde(D[(a, sname, eb)][0], 3) for a, _, _ in ARCH_T4)
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(APP_T4, "table_3_cells.csv"), index=False)
    with open(os.path.join(APP_T4, "table_3_cells.md"), "w", encoding="utf-8") as f:
        f.write("| Signal | Cohort separation | Error detection | Deferral (excess area) |\n|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['signal']} | {r['E1']} | {r['E2']} | {r['E3']} |\n")
        f.write("\nCells: GRU / LSTM / Transformer, means over ten seeds (ensembles: one value); "
                "rounded once, from the unrounded mean, to three decimals.\n")
    print(f"  written: {os.path.join(APP_T4, 'table_3_cells.csv')} / .md")
    n_fail = sum(1 for p in pruefungen_t4 if not p)
    if n_fail:
        print(f"\nRESULT: {n_fail} of {len(pruefungen_t4)} structural checks FAIL; the table was written nonetheless.")
        return 1
    print(f"\nRESULT: all {len(pruefungen_t4)} checks PASS.")
    return 0


def main(argv=None):
    """Read the command line and run the chosen parts in a fixed order."""
    ap = argparse.ArgumentParser(description=f"Performance, level 3, AUPRC / calibration / ensembles, Table 3 and the values of {config.figure_label('levels')}.")
    ap.add_argument("--evaluate", action="store_true", help="performance and calibration, then level 3 (needs the checkpoints and scores)")
    ap.add_argument("--performance", action="store_true", help="AUPRC and lift, calibration slope, ensemble performance (Table 3 inputs)")
    ap.add_argument("--levels", action="store_true", help="level 3 of the deep ensembles and the Monte Carlo mutual information (ebene3_e14.csv); "
                                                           "share of the mutual information (mc_mi_share_natural.csv)")
    ap.add_argument("--tables", action="store_true", help=f"Table 3 and the values of {config.figure_label('levels')} from the aggregate files")
    a = ap.parse_args(argv)
    if not (a.evaluate or a.performance or a.levels or a.tables):
        ap.print_help()
        return 0
    config.ensure_run_folders()
    if a.evaluate:
        daten = C.lade_natural()
        eicu = C.lade_eicu(daten)
        s6_leistung(daten, eicu)
        s7_ebene3()
    for flag, steps in ((a.performance, (main_auprc, main_calibration, main_ensemble_performance)),
                        (a.levels, (main_level3, main_mi_share)), (a.tables, (main_table3, main_table4))):
        if flag:
            for step in steps:
                rc = step([])
                if rc not in (None, 0):
                    return int(rc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
