"""
ensembles.py: uncertainty of the deep ensembles (the ten seed models of a model family), split
into an aleatoric part and the mutual information.

What it is for
    The ten seed models of a model family form a deep ensemble. The file computes the
    uncertainty of each ensemble per patient and scores it at level 1 (cohort separation)
    and level 2 (error detection). These are the deep-ensemble values of the figure that
    shows the uncertainty measures at the three levels; the rows at threshold 0.5 belong to the
    sensitivity analysis at that threshold. The file also reports how well the mean
    prediction of each ensemble performs.
Reads
    config.SIGNALS/scores_<family>_seed<seed>.npz   (p_<domain>, y_<domain>; one row per
                                                     patient)
    config.REPORT/leistung_natural.csv              (performance table; column auroc)
Writes
    config.REPORT/mi_ensemble_natural.csv           (long format, all numbers)
    Columns: familie = model family, groesse = quantity, ebene = level, domaene = cohort
    (in_domain = internal test set, transfer = external cohort), schwelle = threshold,
    wert_voll = value of the full ensemble, jack_min and jack_max = jackknife range,
    urteil = verdict.
    Only aggregates are written. The patient-level files are read on the local machine.
Checks
    The messages of the script name each check by the label in parentheses.
    (A1) y is identical across the ten seeds of a family (same test set).
    (A2) Per seed, the AUROC computed from p and y reproduces the column `auroc` of
         leistung_natural.csv. That file stores five decimals, so the tolerance is 6e-6.
    (A3) U_ges = U_alea + U_epi within 1e-9, and U_epi >= -1e-9 everywhere.
How to run
    python ensembles.py

Method
    For every model family the ten seeds form a deep ensemble (Lakshminarayanan et al. 2017:
    random initialisation plus data shuffling; the seed controls both). The file takes the
    STORED p of each seed and computes per patient:
        p_quer  = mean of the 10 member probabilities
        U_ges   = H(p_quer)                      (predictive entropy, nats)
        U_alea  = mean of H(p_m)                 (expected entropy)
        U_epi   = U_ges - U_alea                 (mutual information, >= 0)
    Evaluation:
        level 1: AUROC eICU vs MIMIC per quantity (eICU = positive class)
        level 2: AUROC against the ensemble error label e = 1[1(p_quer > t) != y],
                 t = config.THRESHOLD (primary) and config.THRESHOLD_SENSITIVITY
        performance: AUROC / AUPRC of the ensemble mean p_quer, as a baseline next to the
                 mean of the single models (rows 'p_quer_leistung': wert_voll = AUROC,
                 jack_min = AUPRC, jack_max = prevalence)
    Variability: a leave-one-member-out jackknife (10 ensembles of nine members each). It
    is reported as a range and is explicitly NOT a confidence interval. The column `urteil`
    (verdict) follows a fixed rule: kohortenerhoeht (cohort-elevated) = mean >= 0.55 and
    the whole range above 0.5; invertiert (inverted) = the whole range below 0.5; abwesend
    (absent) otherwise.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

# Constants. SKRIPT_STAND = version label of this script, DOMS = cohorts (in_domain =
# internal test set, transfer = external cohort), SCHWELLEN = thresholds.
SKRIPT_STAND = "2.0 / 2026-12-12"
SEEDS = config.SEEDS
DOMS = ("in_domain", "transfer")
SCHWELLEN = (config.THRESHOLD, config.THRESHOLD_SENSITIVITY)   # (0.1288, 0.5)
EPS = 1e-12
SCHRANKE = 0.55     # bound for the verdict "kohortenerhoeht" (cohort-elevated)


def abbruch(t):
    raise SystemExit("ABORT (fail-fast): " + t)


def _sicher(name):
    """Return the output path for `name` inside config.REPORT. Abort if the path would lie
    outside that folder."""
    config.REPORT.mkdir(parents=True, exist_ok=True)
    ziel = (config.REPORT / name).resolve()
    if config.REPORT.resolve() not in ziel.parents:
        abbruch("output path outside of " + str(config.REPORT))
    return ziel


def H(p):
    """Binary entropy in nats."""
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def ood_auroc(score_id, score_ood):
    """Level 1 (cohort separation): AUROC of the score, eICU (positive class) against MIMIC."""
    y = np.concatenate([np.zeros(len(score_id)), np.ones(len(score_ood))])
    return float(roc_auc_score(y, np.concatenate([score_id, score_ood])))


def fehler_auroc(score, e):
    """Level 2 (error detection): AUROC of the score against the error label. Returns None
    if e is constant."""
    if len(np.unique(e)) < 2:
        return None
    return float(roc_auc_score(e, score))


def mi_groessen(P):
    """Compute the ensemble quantities from P, the (M, N) member probabilities.

    Returns (p_quer, u_ges, u_alea, u_epi): the mean probability, the predictive entropy,
    the expected entropy and the mutual information, each per patient."""
    p_quer = P.mean(0)
    u_ges = H(p_quer)
    u_alea = H(P).mean(0)
    u_epi = u_ges - u_alea
    return p_quer, u_ges, u_alea, u_epi


def urteil(werte):
    """Return the verdict for the level 1 AUROC values (full ensemble plus jackknife
    ensembles)."""
    lo, hi, m = min(werte), max(werte), float(np.mean(werte))
    if m >= SCHRANKE and lo > 0.5:
        return "kohortenerhoeht"
    if hi < 0.5:
        return "invertiert"
    return "abwesend"


def main():
    print("=" * 78)
    print("DEEP ENSEMBLES  mutual-information decomposition")
    print(f"  script version: {SKRIPT_STAND}")
    print("=" * 78)
    le = pd.read_csv(config.REPORT / "leistung_natural.csv")
    fam = {}
    for pf in config.SIGNALS.glob("scores_*_seed*.npz"):
        m = re.match(r"scores_(.+)_seed(\d+)\.npz$", pf.name)
        if m:
            fam.setdefault(m.group(1), []).append(int(m.group(2)))
    # Model families of this package that have the complete set of seeds, in alphabetical
    # order.
    familien = sorted(f for f, s in fam.items()
                      if sorted(s) == SEEDS and f in config.ALL_FAMILIES)
    if not familien:
        abbruch("no family with the complete set of 10 seeds found.")
    print(f"  families: {', '.join(familien)}\n")

    zeilen = []
    for familie in familien:
        P = {dom: [] for dom in DOMS}
        Y = {}
        for seed in SEEDS:
            z = np.load(config.SIGNALS / f"scores_{familie}_seed{seed}.npz")
            for dom in DOMS:
                p = np.asarray(z[f"p_{dom}"], float).ravel()
                y = np.asarray(z[f"y_{dom}"], float).ravel()
                # Check: every seed must have the same outcomes y.
                if dom in Y:
                    if not np.array_equal(Y[dom], y):
                        abbruch(f"A1: y differs ({familie}/seed{seed}/{dom}).")
                else:
                    Y[dom] = y
                # Check: p and y must reproduce the AUROC stored in leistung_natural.csv.
                r = le[(le.familie == familie) & (le.seed == seed)
                       & (le.domaene == dom)]
                if len(r) != 1:
                    abbruch(f"leistung: {len(r)} rows for "
                            f"{familie}/{seed}/{dom}.")
                d_ = abs(float(roc_auc_score(y, p)) - float(r.auroc.iloc[0]))
                if d_ > 6e-6:
                    abbruch(f"A2: AUROC {familie}/{seed}/{dom} deviates by "
                            f"{d_:.2e} -- not the same predictions.")
                P[dom].append(p)
        P = {dom: np.stack(P[dom]) for dom in DOMS}          # (10, N)

        # Index sets: the full ensemble ("voll") and the ten jackknife ensembles, each
        # without one seed ("jack_ohne_<seed>").
        mengen = [("voll", list(range(10)))] + \
                 [(f"jack_ohne_{SEEDS[i]}", [j for j in range(10) if j != i])
                  for i in range(10)]
        G = {}
        for name, idx in mengen:
            G[name] = {}
            for dom in DOMS:
                p_quer, u_ges, u_alea, u_epi = mi_groessen(P[dom][idx])
                # Check: U_ges = U_alea + U_epi, and U_epi is not negative.
                if np.max(np.abs(u_ges - (u_alea + u_epi))) > 1e-9 \
                        or np.min(u_epi) < -1e-9:
                    abbruch(f"A3: identity / non-negativity violated "
                            f"({familie}/{name}/{dom}).")
                G[name][dom] = {"p": p_quer, "ges": u_ges, "alea": u_alea,
                                "epi": u_epi}

        # level 1 per quantity: full ensemble plus jackknife values
        for kurz, lang in (("epi", "mi_epistemisch"), ("ges", "mi_gesamt"),
                           ("alea", "mi_aleatorisch")):
            e1 = {name: ood_auroc(G[name]["in_domain"][kurz],
                                  G[name]["transfer"][kurz])
                  for name, _ in mengen}
            jack = [v for n, v in e1.items() if n != "voll"]
            zeilen.append({"familie": familie, "groesse": lang,
                           "ebene": "ebene1_ood", "domaene": "mimic_vs_eicu",
                           "schwelle": "", "wert_voll": round(e1["voll"], 5),
                           "jack_min": round(min(jack), 5),
                           "jack_max": round(max(jack), 5),
                           "urteil": urteil(jack + [e1["voll"]])})
        # level 2 against the ensemble error label
        for dom in DOMS:
            for t in SCHWELLEN:
                e = ((G["voll"][dom]["p"] > t).astype(int)
                     != Y[dom].astype(int)).astype(int)
                for kurz, lang in (("epi", "mi_epistemisch"),
                                   ("ges", "mi_gesamt"),
                                   ("alea", "mi_aleatorisch")):
                    a = fehler_auroc(G["voll"][dom][kurz], e)
                    jack = [fehler_auroc(G[n][dom][kurz],
                                         ((G[n][dom]["p"] > t).astype(int)
                                          != Y[dom].astype(int)).astype(int))
                            for n, _ in mengen if n != "voll"]
                    zeilen.append({"familie": familie, "groesse": lang,
                                   "ebene": "ebene2_fehler", "domaene": dom,
                                   "schwelle": str(t),
                                   "wert_voll": round(a, 5) if a else "",
                                   "jack_min": round(min(jack), 5),
                                   "jack_max": round(max(jack), 5),
                                   "urteil": ""})
        # Performance of the ensemble mean, as a baseline next to the single models.
        for dom in DOMS:
            p_quer = G["voll"][dom]["p"]
            einzel = le[(le.familie == familie)
                        & (le.domaene == dom)].auroc.mean()
            zeilen.append({"familie": familie, "groesse": "p_quer_leistung",
                           "ebene": "leistung", "domaene": dom, "schwelle": "",
                           "wert_voll": round(float(
                               roc_auc_score(Y[dom], p_quer)), 5),
                           "jack_min": round(float(average_precision_score(
                               Y[dom], p_quer)), 5),
                           "jack_max": round(float(Y[dom].mean()), 5),
                           "urteil": f"einzel_auroc_mittel={einzel:.5f}"})
        print(f"  [OK] {familie}  (A1-A3 passed)")

    df = pd.DataFrame(zeilen)
    df.to_csv(_sicher("mi_ensemble_natural.csv"), index=False)
    print(f"\n  written: mi_ensemble_natural.csv ({len(df)} rows)")
    print("  (rows 'p_quer_leistung': wert_voll=AUROC, jack_min=AUPRC, "
          "jack_max=prevalence)")

    print("\n" + "-" * 78)
    print("PRIMARY ENDPOINT: level-1 AUROC of the mutual information")
    print(f"{'Family':<12}{'MI (full)':>10}{'Jackknife range':>22}{'Verdict':>18}")
    for familie in familien:
        r = df[(df.familie == familie) & (df.groesse == "mi_epistemisch")
               & (df.ebene == "ebene1_ood")].iloc[0]
        print(f"{familie:<12}{r.wert_voll:>10.4f}"
              f"   [{r.jack_min:.4f}; {r.jack_max:.4f}]  "
              f"{r.urteil:>18}")
    print("\n  Verdict: 'kohortenerhoeht' = mean "
          f">= {SCHRANKE}\n  AND range entirely above 0.5. The range is a "
          "leave-one-member-out\n  jackknife (correlated reuse of the same members), "
          "NOT a confidence interval.")
    print("=" * 78)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Mutual-information decomposition of the ten-seed deep ensembles "
                    "(levels 1 and 2, jackknife range, ensemble performance baseline); "
                    "writes mi_ensemble_natural.csv to config.REPORT.")
    ap.parse_args()
    main()
