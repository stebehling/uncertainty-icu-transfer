"""
hospitals.py: results for single eICU-CRD hospitals.

What it is for
    eICU-CRD pools stays from many hospitals. This script repeats the main measures for
    each hospital that has enough stays and deaths:
      - discrimination (AUROC) with a bootstrap interval, and its difference to the
        internal test set,
      - cohort separation: how well an uncertainty measure tells the stays of the hospital
        from the stays of the internal test set (AUROC; 0.5 = not at all),
      - the deferral curve: the stays with the highest predictive entropy are set aside
        and the errors among the remaining stays are counted,
      - the position of the hospital in the representation of the model (the input of the
        output layer): along the decision direction w, orthogonal to it, and the distance
        between non-survivors and survivors along w,
      - the errors by class, without deferral and after deferral: survivors with a false
        alarm, non-survivors who were missed, and all misclassified patients (only the
        family config.HOSPITAL_POSITION_FAMILY),
      - Spearman correlations of these quantities across the hospitals.
    The outputs are the values behind the four hospital figures; figures.py draws them.
Reads
    EICU_DIR/patient                      hospital of each stay (credentialed PhysioNet
                                          access; patient-level, local only)
    config.DATASET_EICU                   stay IDs and labels in cohort order
    config.SIGNALS/scores_<family>_seed<n>.npz     predictions and entropy per stay
    config.CACHES/features_<family>_seed<n>.npz    representations per stay
    config.MODELS/modell_ihm_<family>_seed<n>.pt   weights of the output layer
                                          (only the family config.HOSPITAL_POSITION_FAMILY)
Writes
    config.HOSPITALS (09_hospitals), aggregates only. A hospital appears only under a
    pseudonym (K01, K02, ...). No file holds a hospital ID, a stay or a count per hospital.
      hospital_selection.csv        how many hospitals and stays were selected
      hospital_metrics.csv          AUROC, cohort separation and deferral per hospital
      hospital_deferral.csv         deferral curves per hospital and their median
      hospital_positions.csv        position of each hospital, per seed model and as mean
      hospital_class_positions.csv  position of non-survivors and survivors on two axes
                                    that are the same for every hospital
      hospital_common_axis.csv      share of the variance orthogonal to w that lies along
                                    the second of these axes
      hospital_errors_by_class.csv  false alarms, missed deaths and all errors per hospital,
                                    without deferral and after deferral, in whole percent
      hospital_errors_summary.csv   medians and counts of these errors across the hospitals
      hospital_correlations.csv     Spearman correlations across the hospitals
Checks
    Every stay ID of the tensor is found exactly once in the patient table, and the label
    there equals the label of the tensor. The scores files have the same labels in every
    seed. The rank-based AUROC used in the bootstrap equals scikit-learn's AUROC. The
    deferral curve equals the risk-coverage curve of evaluation.py on their common grid.
    The output layer applied to the stored representations gives the stored predictions.
    False alarms and missed deaths add up to all errors, without deferral and after it.
    Any failure aborts before a file is written.
How to run
    python hospitals.py --self-test       (seconds, synthetic data, no files needed)
    python hospitals.py                   (after run_pipeline.py --caches --signals;
                                           the README gives the run time)

Pseudonyms. The hospitals with at least config.HOSPITAL_MIN_STAYS stays are sorted by their
number of stays (largest first; ties by number of deaths, then by hospital ID) and named
K01, K02, ... in that order. Of these, the hospitals with at least
config.HOSPITAL_MIN_DEATHS deaths are analysed. The names are rebuilt in memory on every
run; the link between a name and a hospital ID is never written to disk.

Seed models. Each model family was trained ten times (seeds 42 to 51). A value "per
hospital" is the mean over the ten seed models unless a column says otherwise.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import uncertainty as U  # noqa: E402
from evaluation import COVERAGE_GITTER, _risk_coverage  # noqa: E402
# German names from the other modules: binaere_entropie = entropy of a binary prediction,
# fit_gda = fit one Gaussian per class, neg_log_dichte = negative log-density under that
# fit, ood_auroc = AUROC for telling two sets of stays apart, COVERAGE_GITTER = grid of
# coverage values, _risk_coverage = risk-coverage curve.

VERSION = "2.1 / 2026-12-26"
ALL_EICU = "eICU_all"                     # name of the unit "all eICU-CRD stays"
INTERNAL_TEST = "MIMIC_internal_test"     # name of the unit "internal test set"
HOSPITAL_MEDIAN = "hospitals_median"      # name of the median curve across hospitals
BOOTSTRAP_BLOCK = 250                     # draws per random stream (see bootstrap_auroc)
INTERVAL = (0.025, 0.975)                 # quantiles of the 95% percentile interval
# Share of stays deferred at which the deferral curves are evaluated: 0, 0.005, ..., 0.98.
# Beyond 0.98 a hospital of 500 stays would retain fewer than 10 stays.
DEFERRED = np.round(np.linspace(0.0, 1.0, 201), 6)
DEFERRED = DEFERRED[DEFERRED <= 0.98 + 1e-9]
DEFERRED_REPORTED = 0.20                  # the text reports the error rate at 20% deferred
POSITION_SEED = 42                        # seed model whose class positions are written and drawn
# Errors by class: columns of hospital_errors_by_class.csv, each with the key under which
# fehler_je_klasse() and unit_errors() return the value. The first three are without
# deferral, the last three after deferral of the share DEFERRED_REPORTED. The denominator is
# always the number of all survivors, of all non-survivors or of all stays of the hospital.
# errors_share_of_patients is the error_rate of hospital_metrics.csv.
ERRORS_BY_CLASS = {
    "false_alarms_share_of_survivors": "FA0",
    "missed_deaths_share_of_non_survivors": "MD0",
    "errors_share_of_patients": "E0",
    "false_alarms_share_of_survivors_at_20pct_deferred": "FA20",
    "missed_deaths_share_of_non_survivors_at_20pct_deferred": "MD20",
    "errors_share_of_patients_at_20pct_deferred": "E20",
}
KL_STELLEN = 2                            # decimals of a rate per hospital as a share: 2 = whole percent


# ------------------------------------------------------------------ utilities
def abort(message):
    """Print the message and stop with exit code 1."""
    print("ABORT: " + message)
    raise SystemExit(1)


def log(message):
    """Print a message with the time of day."""
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def auroc_by_ranks(y, score):
    """AUROC from ranks (Mann-Whitney statistic with mean ranks for ties). It equals
    scikit-learn's roc_auc_score and is much faster for the many bootstrap draws. Returns
    NaN if y holds only one class."""
    positive = y > 0.5
    n1 = int(positive.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((rankdata(score)[positive].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def pooled_sd(values, y):
    """Standard deviation within the two classes, pooled (denominator n - 2)."""
    total = 0.0
    for c in (0, 1):
        v = values[y == c]
        total += float(((v - v.mean()) ** 2).sum())
    return math.sqrt(total / (len(values) - 2))


def class_midpoint(values, y):
    """Midpoint between the mean of class 0 and the mean of class 1."""
    return 0.5 * (float(values[y == 0].mean()) + float(values[y == 1].mean()))


def spearman(x, y):
    """Spearman rank correlation. NaN for fewer than three points or a constant input."""
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y)[0])


def spearman_with_interval(x, y):
    """Spearman correlation across hospitals with a 95% percentile interval from
    config.HOSPITAL_BOOTSTRAP_DRAWS bootstrap samples of hospitals (drawn with
    replacement; the value of each hospital stays fixed)."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    n = len(x)
    draws = np.random.default_rng(config.HOSPITAL_BOOTSTRAP_SEED_HOSPITALS).integers(
        0, n, size=(config.HOSPITAL_BOOTSTRAP_DRAWS, n))
    boot = np.array([spearman(x[i], y[i]) for i in draws])
    low, high = np.nanquantile(boot, INTERVAL)
    return spearman(x, y), float(low), float(high)


# ------------------------------------------------------- selection of hospitals
def name_hospitals(hospital_id, y):
    """Group the stays by hospital and name the hospitals (see "Pseudonyms" in the header).

    hospital_id: hospital of each stay, in cohort order. y: label of each stay (1 = died).
    Returns (hospitals, totals). `hospitals` is a list in name order; each entry is a dict
    with the name, the row positions of the stays (rows) and whether the hospital has enough
    deaths to be analysed. `totals` holds the counts for hospital_selection.csv."""
    table = (pd.DataFrame({"hospital": hospital_id, "y": y}).groupby("hospital")["y"]
             .agg(stays="size", deaths="sum").reset_index())
    table = table.sort_values(["stays", "deaths", "hospital"], ascending=[False, False, True],
                              kind="mergesort").reset_index(drop=True)
    large = table[table["stays"] >= config.HOSPITAL_MIN_STAYS].reset_index(drop=True)
    width = max(2, len(str(len(large))))
    hospitals = []
    for i, row in enumerate(large.itertuples()):
        hospitals.append({"name": f"K{i + 1:0{width}d}",
                          "rows": np.flatnonzero(hospital_id == row.hospital),
                          "analysed": bool(row.deaths >= config.HOSPITAL_MIN_DEATHS)})
    analysed = [h for h in hospitals if h["analysed"]]
    totals = {
        "hospitals_in_cohort": int(len(table)),
        "hospitals_with_min_stays": int(len(large)),
        "hospitals_analysed": int(len(analysed)),
        "stays_in_cohort": int(len(y)),
        "stays_in_hospitals_with_min_stays": int(large["stays"].sum()),
        "stays_in_analysed_hospitals": int(sum(len(h["rows"]) for h in analysed)),
        "min_stays": int(config.HOSPITAL_MIN_STAYS),
        "min_deaths": int(config.HOSPITAL_MIN_DEATHS),
    }
    return hospitals, totals


def select_hospitals(eicu_dir):
    """Read the hospital of every cohort stay from the patient table and name the
    hospitals. Returns (hospitals, totals, y) as in name_hospitals; y in cohort order."""
    with np.load(config.DATASET_EICU, allow_pickle=True) as data:
        stay_ids = np.asarray(data["stay_ids_eicu"])
        y = np.asarray(data["y_ihm_eicu"]).astype(int).ravel()
    path = next((os.path.join(eicu_dir, n) for n in ("patient.csv.gz", "patient.csv")
                 if os.path.exists(os.path.join(eicu_dir, n))), None)
    if path is None:
        abort(f"patient.csv(.gz) not found in {eicu_dir}")
    patient = pd.read_csv(path, usecols=["patientunitstayid", "hospitalid", "hospitaldischargestatus"])
    if not patient["patientunitstayid"].is_unique or len(np.unique(stay_ids)) != len(stay_ids):
        abort("stay IDs are not unique in the patient table or in the tensor")
    patient = patient.set_index("patientunitstayid").reindex(stay_ids)
    if patient["hospitalid"].isna().any():
        abort(f"{int(patient['hospitalid'].isna().sum())} stays of the tensor have no hospital in the patient table")
    died = (patient["hospitaldischargestatus"].astype(str).str.strip().str.lower() == "expired").to_numpy().astype(int)
    if not np.array_equal(died, y):
        abort("the labels of the patient table differ from the labels of the tensor")
    hospitals, totals = name_hospitals(patient["hospitalid"].to_numpy().astype(np.int64), y)
    return hospitals, totals, y


# ------------------------------------------------------------- data per family
def load_family(family, y_eicu, with_positions):
    """Load what the analysis needs from the ten seed models of one family.

    Returns a dict. Arrays with the first axis "seed model" (10 entries):
        p[cohort]          predicted probability per stay (float64)
        entropy[cohort]    predictive entropy, recomputed from p (used for cohort separation)
        stored[cohort]     predictive entropy as stored in the scores file (used to order
                           the stays for deferral, as in the rest of the package)
        density[cohort]    negative log-density of the representation under one Gaussian
                           per class, fitted on the training part
    cohort is "test" (internal test set) or "eicu". y[cohort] holds the labels.
    With with_positions, positions[seed] holds the result of position_frame()."""
    out = {k: {"test": [], "eicu": []} for k in ("p", "entropy", "stored", "density")}
    out["y"], out["positions"] = {}, {}
    names = {"test": "in_domain", "eicu": "transfer"}      # cohort names in the scores files
    for seed in config.SEEDS:
        with np.load(config.SIGNALS / f"scores_{family}_seed{seed}.npz") as scores:
            for cohort, name in names.items():
                y = np.asarray(scores[f"y_{name}"]).astype(int).ravel()
                if cohort in out["y"] and not np.array_equal(out["y"][cohort], y):
                    abort(f"{family}, seed {seed}: labels of the {cohort} cohort differ between seeds")
                out["y"][cohort] = y
                p = np.asarray(scores[f"p_{name}"], dtype=np.float64).ravel()
                out["p"][cohort].append(p)
                out["entropy"][cohort].append(U.binaere_entropie(p))
                out["stored"][cohort].append(np.asarray(scores[f"entropie_{name}"], dtype=np.float64).ravel())
        with np.load(config.CACHES / f"features_{family}_seed{seed}.npz") as features:
            fit = features["fit"].astype(np.float64)
            y_fit = features["y_fit"].astype(int)
            h = {"test": features["test"].astype(np.float64), "eicu": features["eicu"].astype(np.float64)}
        gaussians = U.fit_gda(fit, y_fit, tied=False)
        for cohort in names:
            out["density"][cohort].append(U.neg_log_dichte(h[cohort], gaussians))
        if with_positions:
            w, b = output_layer(family, seed)
            out["positions"][seed] = position_frame(w, b, fit, y_fit, h, out["p"]["test"][-1], out["p"]["eicu"][-1],
                                                    name=f"{family}, seed {seed}")
        del fit, h
    if not np.array_equal(out["y"]["eicu"], y_eicu):
        abort(f"{family}: the eICU-CRD labels of the scores files differ from the tensor")
    for k in ("p", "entropy", "stored", "density"):
        for cohort in names:
            out[k][cohort] = np.stack(out[k][cohort])
    return out


# ---------------------------------------------- position in the representation
def output_layer(family, seed):
    """Weights w and bias b of the output layer of one trained model, read from its
    checkpoint. In the models the output layer is called `kopf` (head)."""
    path = config.MODELS / f"modell_ihm_{family}_seed{seed}.pt"
    state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    return state["kopf.weight"].numpy().astype(np.float64).ravel(), float(state["kopf.bias"].numpy().ravel()[0])


def position_frame(w, b, h_fit, y_fit, h, p_test, p_eicu, name="model", tolerance=0.01):
    """Set up the coordinates in which positions are measured, for one seed model.
    w, b: weights and bias of the output layer. h_fit, y_fit: representations and labels of
    the training part. h: representations of the cohorts "test" and "eicu". p_test, p_eicu:
    the stored predictions, used for a check.

    The representation h of a stay is the input of the output layer, so the predicted
    log-odds are w . h + b. The decision direction is w. A position along w is
        x(h) = (h . w_hat - origin) / sd      with w_hat = w / |w|,
    where origin is the midpoint between the two class means of the training part and sd
    is the pooled within-class standard deviation of the training part along w_hat. So x is
    in units of that standard deviation, and x = 0 lies midway between the classes.

    Returns a dict with w_hat, origin, sd, the position of the decision threshold, the
    representations (h) and the training part (for the orthogonal direction)."""
    norm = float(np.linalg.norm(w))
    w_hat = w / norm
    along_fit = h_fit @ w_hat
    sd, origin = pooled_sd(along_fit, y_fit), class_midpoint(along_fit, y_fit)
    # the output layer applied to the stored representations must give the stored predictions
    # (the representations are stored as float16, hence the tolerance)
    worst = max(float(np.max(np.abs(expit(norm * (h[c] @ w_hat) + b) - p))) for c, p in (("test", p_test), ("eicu", p_eicu)))
    if worst > tolerance:
        abort(f"{name}: output layer and stored predictions differ by up to {worst:.4f}")
    threshold = ((math.log(config.THRESHOLD / (1.0 - config.THRESHOLD)) - b) / norm - origin) / sd
    return {"w_hat": w_hat, "origin": origin, "sd": sd, "threshold": threshold, "h": h,
            "h_fit": h_fit, "y_fit": y_fit, "worst_prediction_difference": worst}


def common_axis(frame):
    """Vertical axis that every panel of the class-position figure shares, for one seed model.

    The part along the decision direction w is removed from the representations of all
    eICU-CRD stays. The axis is the first principal axis of what remains: the direction
    orthogonal to w along which these stays vary most. Its sign is chosen so that the mean
    of eICU-CRD does not lie below the mean of the internal test set. The zero point and the
    unit come from the training part, as for the position along w.

    Returns a dict with the direction u, its origin, its unit sd and variance_share: the
    share of the variance of these stays orthogonal to w that lies along the axis. The
    direction stays in memory; it is never written to a file."""
    w_hat, h_eicu, h_fit, y_fit = frame["w_hat"], frame["h"]["eicu"], frame["h_fit"], frame["y_fit"]
    difference = h_eicu.mean(axis=0) - frame["h"]["test"].mean(axis=0)
    covariance = np.cov(h_eicu - np.outer(h_eicu @ w_hat, w_hat), rowvar=False)
    _, vectors = np.linalg.eigh(covariance)                  # ascending eigenvalues
    u = vectors[:, -1] - (vectors[:, -1] @ w_hat) * w_hat
    u = u / np.linalg.norm(u)
    if float(difference @ u) < 0.0:
        u = -u
    along_fit = h_fit @ u
    return {"u": u, "origin": class_midpoint(along_fit, y_fit), "sd": pooled_sd(along_fit, y_fit),
            "variance_share": float(u @ covariance @ u / np.trace(covariance))}


def unit_position(frame, rows, y_unit, y_test, axis=None):
    """Position of one unit (a hospital, or all eICU-CRD stays with rows=None) relative to
    the internal test set, for one seed model. axis: the result of common_axis(); with it,
    the last two entries are added.

    shift_along_w          mean x of the unit minus mean x of the internal test set
    class_distance_along_w mean x of the non-survivors minus mean x of the survivors
    shift_orthogonal_to_w  length of the part of (mean h of the unit - mean h of the test
                           set) that is orthogonal to w, in pooled within-class standard
                           deviations of the training part along that orthogonal direction
                           (each unit has its own direction)
    shift_on_common_axis   the same difference of the means, measured along the common axis;
                           it can be negative
    classes                per cohort ("unit", "test") and class: mean and covariance of
                           (x, y), where y is the position along the common axis; these
                           give the ellipses of the class-position figure"""
    h_unit = frame["h"]["eicu"] if rows is None else frame["h"]["eicu"][rows]
    h_test = frame["h"]["test"]
    w_hat, origin, sd = frame["w_hat"], frame["origin"], frame["sd"]
    x_unit, x_test = (h_unit @ w_hat - origin) / sd, (h_test @ w_hat - origin) / sd
    difference = h_unit.mean(axis=0) - h_test.mean(axis=0)
    orthogonal = difference - (w_hat @ difference) * w_hat
    u = orthogonal / np.linalg.norm(orthogonal)
    along_u_fit = frame["h_fit"] @ u
    sd_u = pooled_sd(along_u_fit, frame["y_fit"])
    out = {"shift_along_w": float(x_unit.mean() - x_test.mean()),
           "class_distance_along_w": float(x_unit[y_unit == 1].mean() - x_unit[y_unit == 0].mean()),
           "shift_orthogonal_to_w": float((difference @ u) / sd_u)}
    if axis is None:
        return out
    classes = {}
    for cohort, hh, xx, yy in (("unit", h_unit, x_unit, y_unit), ("test", h_test, x_test, y_test)):
        along_axis = (hh @ axis["u"] - axis["origin"]) / axis["sd"]
        for label, mask in (("non-survivors", yy == 1), ("survivors", yy == 0)):
            cov = np.cov(np.vstack([xx[mask], along_axis[mask]]), ddof=1)
            classes[(cohort, label)] = {"mean_x": float(xx[mask].mean()), "mean_y": float(along_axis[mask].mean()),
                                        "var_x": float(cov[0, 0]), "var_y": float(cov[1, 1]), "cov_xy": float(cov[0, 1])}
    return {**out, "shift_on_common_axis": float(difference @ axis["u"]) / axis["sd"], "classes": classes}


# ------------------------------------------------------- measures per hospital
def unit_measures(data, rows):
    """AUROC and cohort separation of one unit for each seed model. rows: positions of the
    stays in the eICU-CRD cohort (None = all stays). Returns a dict of arrays (one value
    per seed model)."""
    y = data["y"]["eicu"] if rows is None else data["y"]["eicu"][rows]
    yf = y.astype(np.float64)
    out = {k: [] for k in ("auroc", "auroc_minus_internal_test", "cohort_separation_entropy", "cohort_separation_density")}
    for s in range(len(config.SEEDS)):
        p, entropy, density = (data[k]["eicu"][s] if rows is None else data[k]["eicu"][s][rows]
                               for k in ("p", "entropy", "density"))
        auroc = roc_auc_score(yf, p)
        out["auroc"].append(auroc)
        out["auroc_minus_internal_test"].append(auroc - data["auroc_test"][s])
        out["cohort_separation_entropy"].append(U.ood_auroc(data["entropy"]["test"][s], entropy))
        out["cohort_separation_density"].append(U.ood_auroc(data["density"]["test"][s], density))
    return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}


def bootstrap_draws(n, group):
    """Row positions of the bootstrap samples of one hospital with n stays: one line per
    draw, stays drawn with replacement. The draws come in blocks of BOOTSTRAP_BLOCK; block
    number k of the hospital at position `group` (K01 = 0, K02 = 1, ...) uses the random
    stream numpy.random.default_rng([seed, group, k]). The same draws are used for every
    model family."""
    draws = []
    for block, start in enumerate(range(0, config.HOSPITAL_BOOTSTRAP_DRAWS, BOOTSTRAP_BLOCK)):
        rng = np.random.default_rng([config.HOSPITAL_BOOTSTRAP_SEED_STAYS, group, block])
        for _ in range(min(BOOTSTRAP_BLOCK, config.HOSPITAL_BOOTSTRAP_DRAWS - start)):
            draws.append(rng.integers(0, n, size=n))
    return draws


def bootstrap_auroc(data, rows, draws):
    """95% percentile interval of the hospital's AUROC (mean over the seed models). For
    each draw the AUROC of every seed model is computed on the drawn stays and averaged.
    Draws without both classes are left out. Returns (low, high, draws left out)."""
    y = data["y"]["eicu"][rows].astype(np.float64)
    p = data["p"]["eicu"][:, rows]
    values = np.array([np.mean([auroc_by_ranks(y[i], p[s][i]) for s in range(p.shape[0])]) for i in draws])
    ok = np.isfinite(values)
    if not ok.any():
        return float("nan"), float("nan"), int((~ok).sum())
    low, high = np.quantile(values[ok], INTERVAL)
    return float(low), float(high), int((~ok).sum())


def deferral_curve(score, error, deferred):
    """Error rate among the stays that remain when the stays with the highest score are
    deferred. The stays are ordered by ascending score (ties keep their order); for a share
    d deferred, the first int((1 - d) * n) stays remain (at least one).
    Returns (error rate among the remaining stays, number of remaining stays)."""
    order = np.argsort(score, kind="stable")
    e = error[order].astype(np.float64)
    rate = np.cumsum(e) / np.arange(1, len(e) + 1)
    coverage = np.round(1.0 - deferred, 6)
    last = np.maximum((coverage * len(e)).astype(int), 1) - 1
    return rate[last], last + 1


def unit_deferral(data, rows):
    """Deferral curve of one unit by the predictive entropy of the single model: mean over
    the seed models. Returns (error rate among the remaining stays per value of DEFERRED,
    smallest number of remaining stays)."""
    y = data["y"]["eicu"] if rows is None else data["y"]["eicu"][rows]
    curves = []
    for s in range(len(config.SEEDS)):
        p = data["p"]["eicu"][s] if rows is None else data["p"]["eicu"][s][rows]
        score = data["stored"]["eicu"][s] if rows is None else data["stored"]["eicu"][s][rows]
        error = ((p > config.THRESHOLD).astype(int) != y).astype(int)
        rate, remaining = deferral_curve(score, error, DEFERRED)
        curves.append(rate)
    return np.mean(curves, axis=0), int(remaining.min())


# ------------------------------------------------------------- errors by class
# The next three functions are taken over unchanged from the analysis script that produced
# panels c and d of the correlation figure; only their docstrings are new. Their German
# names and keys stay: fehler_je_klasse = errors by class, klassen_groessen = quantities by
# class, runde_raten = round rates. FA = false alarms, MD = missed deaths; 0 = without
# deferral, 20 = after deferral. e = error label, n_rest = number of remaining stays,
# n_ueb / n_ver = number of survivors / non-survivors, klasse = class, Es = error rate per
# seed model, R = share removed by deferral, S = share of all errors.
def fehler_je_klasse(e, y, rate_fp, rate_fn, n_rest):
    """Errors by class for one seed model and one hospital. e: error label per stay (0/1),
    y: outcome (1 = died), rate_fp and rate_fn: false alarms and missed deaths among the
    n_rest remaining stays, as a share of these stays. In all four rates the denominator is
    the number of all survivors or of all non-survivors of the hospital."""
    n_ueb, n_ver = int(np.sum(y == 0)), int(np.sum(y == 1))
    return {"FA0": float(np.sum(e[y == 0])) / n_ueb, "MD0": float(np.sum(e[y == 1])) / n_ver,
            "FA20": float(rate_fp) * n_rest / n_ueb, "MD20": float(rate_fn) * n_rest / n_ver}


def klassen_groessen(x):
    """Means over the seed models; ratios are ratios of these means. x["klasse"]: values per
    seed model from fehler_je_klasse; x["fp"], x["Es"]: false alarms and all errors as a
    share of all stays (column 0 = without deferral). Returns FA0, MD0, FA20, MD20, the
    share of the false alarms (R_FA) and of the missed deaths (R_MD) that deferral removes,
    and the share of false alarms among all errors without deferral (S_FA)."""
    m = {n_: x["klasse"][n_].mean() for n_ in ("FA0", "MD0", "FA20", "MD20")}
    return dict(m, R_FA=1.0 - m["FA20"] / m["FA0"], R_MD=1.0 - m["MD20"] / m["MD0"], S_FA=x["fp"][:, 0].mean() / x["Es"][:, 0].mean())


def runde_raten(v):
    """Round rates to KL_STELLEN decimals, a value at the midpoint upwards (numpy.round
    decides there by the last bit of the floating-point number)."""
    z = 10.0 ** KL_STELLEN
    return np.floor(np.asarray(v, dtype=np.float64) * z + 0.5 + 1e-9) / z


def unit_errors(data, rows):
    """Errors of one hospital for each seed model, without deferral and after the share
    DEFERRED_REPORTED of its stays with the highest predictive entropy is deferred. rows:
    positions of the stays in the eICU-CRD cohort. The stays are ordered and the number of
    remaining stays is set as in deferral_curve().

    Returns a dict with the layout that klassen_groessen() reads. The first axis of every
    array is "seed model":
        klasse[key]   FA0, MD0, FA20, MD20 from fehler_je_klasse()
        fp, Es        false alarms and all errors as a share of all stays, without deferral
                      (arrays with one column)
        E20           errors among the remaining stays as a share of all stays
        alarm_rate    share of the stays with a predicted risk above the threshold"""
    y = data["y"]["eicu"][rows]
    at = np.array([DEFERRED_REPORTED])
    out = {"klasse": {k: [] for k in ("FA0", "MD0", "FA20", "MD20")}, "fp": [], "Es": [], "E20": [], "alarm_rate": []}
    for s in range(len(config.SEEDS)):
        p, score = data["p"]["eicu"][s][rows], data["stored"]["eicu"][s][rows]
        alarm = (p > config.THRESHOLD).astype(int)
        e = (alarm != y).astype(int)
        rate_fp, remaining = deferral_curve(score, e * (y == 0), at)
        rate_fn, _ = deferral_curve(score, e * (y == 1), at)
        rate_all, _ = deferral_curve(score, e, at)
        n_rest = int(remaining[0])
        rates = fehler_je_klasse(e, y, rate_fp[0], rate_fn[0], n_rest)
        # false alarms and missed deaths must add up to all errors, without and after deferral
        gaps = (rates["FA0"] * np.sum(y == 0) + rates["MD0"] * np.sum(y == 1) - e.sum(),
                rates["FA20"] * np.sum(y == 0) + rates["MD20"] * np.sum(y == 1) - rate_all[0] * n_rest)
        if max(abs(float(g)) for g in gaps) > 1e-6:
            abort("false alarms and missed deaths do not add up to all errors")
        for k in out["klasse"]:
            out["klasse"][k].append(rates[k])
        out["fp"].append([float(np.sum(e[y == 0])) / len(y)])
        out["Es"].append([float(e.mean())])
        out["E20"].append(float(rate_all[0]) * n_rest / len(y))
        out["alarm_rate"].append(float(alarm.mean()))
    return {"klasse": {k: np.asarray(v, dtype=np.float64) for k, v in out["klasse"].items()},
            **{k: np.asarray(out[k], dtype=np.float64) for k in ("fp", "Es", "E20", "alarm_rate")}}


# ----------------------------------------------------------------- self-test
def self_test():
    """Test the functions on synthetic data (no files needed). Every expectation is printed
    with OK or FAIL; one failure aborts with a non-zero exit code."""
    rng = np.random.default_rng(0)
    # 1,400 synthetic stays in four hospitals of 700, 500, 150 and 50 stays; every fifth
    # stay ends in death, so the hospitals have 140, 100, 30 and 10 deaths
    hospital_id = np.repeat([30, 10, 20, 40], [700, 500, 150, 50])
    y = (np.arange(1400) % 5 == 0).astype(int)
    saved = config.HOSPITAL_MIN_STAYS, config.HOSPITAL_MIN_DEATHS
    config.HOSPITAL_MIN_STAYS, config.HOSPITAL_MIN_DEATHS = 100, 110
    try:
        hospitals, totals = name_hospitals(hospital_id, y)
    finally:
        config.HOSPITAL_MIN_STAYS, config.HOSPITAL_MIN_DEATHS = saved
    score = rng.random(1400) + 0.5 * y
    error = (rng.random(1400) < 0.3).astype(int)
    grid_rate, _ = deferral_curve(score, error, np.round(1.0 - COVERAGE_GITTER, 6))
    reference = _risk_coverage(score, error)[3]
    x = rng.normal(size=41)
    rho, low, high = spearman_with_interval(x, x + rng.normal(size=41))
    values = np.concatenate([rng.normal(0, 1, 300), rng.normal(2, 1, 100)])
    labels = np.repeat([0, 1], [300, 100])
    # Five stays at the threshold 0.1288: two false alarms (risk 0.5 and 0.2, survived), one
    # missed death (risk 0.05, died) and two correct predictions. One stay in five is
    # deferred: the one with the highest entropy (risk 0.5). Every seed model predicts the same.
    p5, y5 = np.array([0.5, 0.2, 0.05, 0.01, 0.9]), np.array([0, 0, 1, 0, 1])
    five = {"y": {"eicu": y5}, "p": {"eicu": np.tile(p5, (len(config.SEEDS), 1))},
            "stored": {"eicu": np.tile(U.binaere_entropie(p5), (len(config.SEEDS), 1))}}
    x5 = unit_errors(five, np.arange(5))
    g5 = klassen_groessen(x5)
    expectations = [
        ("hospitals are named by size: K01 has 700 stays, K02 has 500, K03 has 150",
         [len(h["rows"]) for h in hospitals] == [700, 500, 150] and [h["name"] for h in hospitals] == ["K01", "K02", "K03"]),
        ("a hospital below the minimum number of stays gets no name", totals["hospitals_with_min_stays"] == 3 and totals["hospitals_in_cohort"] == 4),
        ("a hospital below the minimum number of deaths is named but not analysed",
         [h["analysed"] for h in hospitals] == [True, False, False] and totals["hospitals_analysed"] == 1),
        ("the rank-based AUROC equals scikit-learn's AUROC", abs(auroc_by_ranks(y.astype(float), score) - roc_auc_score(y, score)) < 1e-12),
        ("the rank-based AUROC is NaN for one class", math.isnan(auroc_by_ranks(np.ones(5), np.arange(5.0)))),
        ("the deferral curve equals the risk-coverage curve of evaluation.py", float(np.max(np.abs(grid_rate - reference))) < 1e-6),
        ("with nothing deferred the curve gives the error rate", abs(deferral_curve(score, error, np.array([0.0]))[0][0] - error.mean()) < 1e-12),
        ("bootstrap draws are reproducible", all(np.array_equal(a, b) for a, b in zip(bootstrap_draws(50, 3)[:5], bootstrap_draws(50, 3)[:5]))),
        ("bootstrap draws differ between hospitals", not np.array_equal(bootstrap_draws(50, 3)[0], bootstrap_draws(50, 4)[0])),
        ("the Spearman interval contains the estimate", low <= rho <= high),
        ("the pooled standard deviation is close to 1 and the midpoint close to 1", abs(pooled_sd(values, labels) - 1) < 0.15 and abs(class_midpoint(values, labels) - 1) < 0.2),
        ("errors by class without deferral: false alarms in 2 of 3 survivors, 1 of 2 non-survivors missed",
         abs(g5["FA0"] - 2 / 3) < 1e-12 and abs(g5["MD0"] - 0.5) < 1e-12 and abs(float(x5["Es"][:, 0].mean()) - 0.6) < 1e-12),
        ("errors by class after deferral: one false alarm and one missed death remain, 2 of 5 stays",
         abs(g5["FA20"] - 1 / 3) < 1e-12 and abs(g5["MD20"] - 0.5) < 1e-12 and abs(float(x5["E20"].mean()) - 0.4) < 1e-12),
        ("deferral removes half of the false alarms and no missed death; 2 of 3 errors are false alarms; 3 of 5 stays above the threshold",
         abs(g5["R_FA"] - 0.5) < 1e-12 and abs(g5["R_MD"]) < 1e-12 and abs(g5["S_FA"] - 2 / 3) < 1e-12
         and abs(float(x5["alarm_rate"].mean()) - 0.6) < 1e-12),
        ("rates are rounded to whole percent, a half upwards", [float(v) for v in runde_raten([0.125, 0.0049, 0.115, 0.3])] == [0.13, 0.0, 0.12, 0.3]),
    ]
    failed = [name for name, ok in expectations if not bool(ok)]
    for name, ok in expectations:
        print(f"  [{'OK' if ok else 'FAIL'}] {name}")
    if failed:
        abort(f"self-test failed: {failed}")
    print("self-test passed")


# ---------------------------------------------------------------------- main
def main(argv=None):
    """Compute all hospital results and write the nine tables. Returns 0 on success."""
    ap = argparse.ArgumentParser(description="Results for single eICU-CRD hospitals (aggregates under pseudonyms).")
    ap.add_argument("--eicu-dir", default=str(config.EICU_DIR),
                    help="folder with the eICU-CRD tables (default: config.EICU_DIR / env EICU_DIR)")
    ap.add_argument("--self-test", action="store_true", help="test the functions on synthetic data and exit")
    args = ap.parse_args(argv)
    if args.self_test:
        self_test()
        return 0

    t_start = time.time()
    print("=" * 78)
    print(f"hospitals.py  {VERSION}  --  results for single eICU-CRD hospitals")
    print("=" * 78)
    config.ensure_run_folders()
    hospitals, totals, y_eicu = select_hospitals(args.eicu_dir)
    analysed = [h for h in hospitals if h["analysed"]]
    group_of = {h["name"]: i for i, h in enumerate(hospitals)}       # position among the named hospitals
    log(f"{totals['hospitals_in_cohort']} hospitals; {totals['hospitals_with_min_stays']} with at least "
        f"{config.HOSPITAL_MIN_STAYS} stays; {totals['hospitals_analysed']} of these with at least "
        f"{config.HOSPITAL_MIN_DEATHS} deaths ({totals['stays_in_analysed_hospitals']:,} of {totals['stays_in_cohort']:,} stays)")
    draws = {h["name"]: bootstrap_draws(len(h["rows"]), group_of[h["name"]]) for h in analysed}
    units = [(h["name"], h["rows"]) for h in analysed] + [(ALL_EICU, None)]

    metrics, curves, positions, class_positions, correlations, axis_rows = [], [], [], [], [], []
    error_rows, error_summary = [], []
    for family in config.BASE_FAMILIES:
        t0 = time.time()
        label = config.LABELS[family]
        with_positions = family == config.HOSPITAL_POSITION_FAMILY
        data = load_family(family, y_eicu, with_positions)
        y_test = data["y"]["test"]
        data["auroc_test"] = np.array([roc_auc_score(y_test.astype(np.float64), data["p"]["test"][s])
                                       for s in range(len(config.SEEDS))])
        log(f"{label}: scores and representations of {len(config.SEEDS)} seed models loaded ({time.time() - t0:.0f} s)")
        # the deferral curve must equal the risk-coverage curve of evaluation.py where the
        # two grids meet (checked on all eICU-CRD stays of the first seed model)
        error = ((data["p"]["eicu"][0] > config.THRESHOLD).astype(int) != y_eicu).astype(int)
        mine, _ = deferral_curve(data["stored"]["eicu"][0], error, np.round(1.0 - COVERAGE_GITTER, 6))
        gap = float(np.max(np.abs(mine - _risk_coverage(data["stored"]["eicu"][0], error)[3])))
        if gap > 1e-6:
            abort(f"{label}: deferral curve and risk-coverage curve differ by {gap:.2e}")

        per_seed, errors = {}, {}                         # unit -> measures per seed model, hospital -> errors per seed model
        for name, rows in units:
            m = per_seed[name] = unit_measures(data, rows)
            rate, fewest = unit_deferral(data, rows)
            i20 = int(np.flatnonzero(np.abs(DEFERRED - DEFERRED_REPORTED) < 1e-9)[0])
            row = {"architecture": label, "unit": name}
            for k, v in m.items():
                row.update({k: float(v.mean()), k + "_seed_min": float(v.min()), k + "_seed_max": float(v.max())})
            if rows is not None:
                y_unit = data["y"]["eicu"][rows].astype(np.float64)
                check = max(abs(auroc_by_ranks(y_unit, data["p"]["eicu"][s][rows]) - m["auroc"][s]) for s in range(len(config.SEEDS)))
                if check > 1e-12:
                    abort(f"{label}, {name}: rank-based AUROC differs from scikit-learn by {check:.2e}")
                low, high, left_out = bootstrap_auroc(data, rows, draws[name])
                row.update({"auroc_ci95_low": low, "auroc_ci95_high": high, "bootstrap_draws_left_out": left_out,
                            # "lower than on the internal test set": the whole interval lies below
                            # the AUROC of the internal test set (mean over the seed models)
                            "auroc_interval_below_internal_test": "yes" if high < float(data["auroc_test"].mean()) else "no"})
                if fewest < 10:
                    abort(f"{label}, {name}: only {fewest} stays remain at {DEFERRED[-1]:.0%} deferred")
            row.update({"error_rate": float(rate[0]), "error_rate_at_20pct_deferred": float(rate[i20]),
                        "relative_error_rate_at_20pct_deferred": float(rate[i20] / rate[0])})
            metrics.append(row)
            if rows is not None:
                errors[name] = unit_errors(data, rows)
                gap = abs(float(errors[name]["Es"][:, 0].mean()) - row["error_rate"])
                if gap > 1e-12:
                    abort(f"{label}, {name}: the error rate of the errors by class differs from the deferral curve by {gap:.2e}")
                for d, r in zip(DEFERRED, rate):
                    curves.append({"architecture": label, "unit": name, "deferred_share": float(d),
                                   "error_rate_remaining": float(r), "remaining_errors_share": float(r * np.round(1.0 - d, 6))})
        # the internal test set itself: only the AUROC is defined
        metrics.append({"architecture": label, "unit": INTERNAL_TEST, "auroc": float(data["auroc_test"].mean()),
                        "auroc_seed_min": float(data["auroc_test"].min()), "auroc_seed_max": float(data["auroc_test"].max())})
        # median curve across the hospitals
        frame = pd.DataFrame([c for c in curves if c["architecture"] == label])
        median = frame.groupby("deferred_share", sort=True)["remaining_errors_share"].median()
        median_rate = frame.groupby("deferred_share", sort=True)["error_rate_remaining"].median()
        for d in median.index:
            curves.append({"architecture": label, "unit": HOSPITAL_MEDIAN, "deferred_share": float(d),
                           "error_rate_remaining": float(median_rate[d]), "remaining_errors_share": float(median[d])})

        # Spearman correlations across the hospitals
        names = [h["name"] for h in analysed]
        seed_values = {k: np.array([per_seed[n][k] for n in names]) for k in per_seed[names[0]]}     # (hospital, seed)
        seed_values["error_rate"] = np.array([errors[n]["Es"][:, 0] for n in names])
        panel = {letter: config.figure_label("hospitals", letter) for letter in "abcd"}       # column shown_in
        lost = {letter: config.figure_label("loss_of_discrimination", letter) for letter in "abc"}
        pairs = [("auroc_minus_internal_test", "cohort_separation_entropy", panel["a"]),
                 ("auroc_minus_internal_test", "cohort_separation_density", panel["a"])]
        if with_positions:
            for seed in config.SEEDS:
                frame_s = data["positions"][seed]
                axis = common_axis(frame_s) if seed == POSITION_SEED else None
                if axis is not None:
                    axis_rows = [{"quantity": "seed", "value": seed}, {"quantity": "dimensions", "value": len(axis["u"])},
                                 {"quantity": "variance_share", "value": axis["variance_share"]}]
                # the internal test set itself: only its class distance is defined (the
                # dotted reference line in panel a of the figure on the loss of discrimination)
                x_test = (frame_s["h"]["test"] @ frame_s["w_hat"] - frame_s["origin"]) / frame_s["sd"]
                positions.append({"architecture": label, "unit": INTERNAL_TEST, "seed": seed,
                                  "shift_along_w": float("nan"), "shift_orthogonal_to_w": float("nan"),
                                  "class_distance_along_w": float(x_test[y_test == 1].mean() - x_test[y_test == 0].mean())})
                for name, rows in units:
                    y_unit = y_eicu if rows is None else y_eicu[rows]
                    pos = unit_position(frame_s, rows, y_unit, y_test, axis)
                    positions.append({"architecture": label, "unit": name, "seed": seed,
                                      **{k: pos[k] for k in ("shift_along_w", "shift_orthogonal_to_w", "class_distance_along_w")}})
                    if seed == POSITION_SEED:
                        for (cohort, cls), v in pos["classes"].items():
                            class_positions.append({"architecture": label, "seed": seed, "panel": name,
                                                    "cohort": name if cohort == "unit" else INTERNAL_TEST, "class": cls, **v,
                                                    # only for the unit itself, the same value for both classes
                                                    "shift_on_common_axis": pos["shift_on_common_axis"] if cohort == "unit" else float("nan")})
                        class_positions.append({"architecture": label, "seed": seed, "panel": name, "cohort": "decision threshold",
                                                "class": "", "mean_x": frame_s["threshold"]})
            table = pd.DataFrame([p for p in positions if p["architecture"] == label])
            for k in ("shift_along_w", "shift_orthogonal_to_w", "class_distance_along_w"):
                wide = table.pivot(index="unit", columns="seed", values=k)
                seed_values[k] = wide.loc[names, list(config.SEEDS)].to_numpy()
                for name in [u for u, _ in units] + [INTERNAL_TEST]:
                    v = wide.loc[name, list(config.SEEDS)].to_numpy()
                    for stat, value in (("mean", np.mean(v)), ("min", np.min(v)), ("max", np.max(v))):
                        entry = next((p for p in positions if p["architecture"] == label and p["unit"] == name and p["seed"] == stat), None)
                        if entry is None:
                            entry = {"architecture": label, "unit": name, "seed": stat}
                            positions.append(entry)
                        entry[k] = float(value)
            worst = max(f["worst_prediction_difference"] for f in data["positions"].values())
            log(f"{label}: output layer applied to the stored representations reproduces the stored predictions "
                f"(largest difference {worst:.4f})")
            targets = ("cohort_separation_entropy", "cohort_separation_density", "auroc_minus_internal_test")
            shown = {"class_distance_along_w": lost["a"], "shift_orthogonal_to_w": lost["b"], "shift_along_w": lost["c"]}
            for k in ("shift_along_w", "shift_orthogonal_to_w", "class_distance_along_w"):
                for target in targets:
                    where = shown[k] if target == "auroc_minus_internal_test" else (panel["b"] if k == "shift_along_w" else "not drawn")
                    pairs.append((k, target, where))
            # errors by class: means over the seed models; a rate is written in whole percent,
            # the correlations use the unrounded values
            by_class = {n: klassen_groessen(errors[n]) for n in names}
            if min(min(g["FA0"], g["MD0"]) for g in by_class.values()) <= 0.0:
                abort(f"{label}: a hospital without false alarms or without missed deaths; the share removed by deferral is not defined")
            for i, (column, key) in enumerate(ERRORS_BY_CLASS.items()):
                seed_values[column] = np.array([errors[n]["Es"][:, 0] if key == "E0" else errors[n][key] if key == "E20"
                                                else errors[n]["klasse"][key] for n in names])
                pairs.append(("shift_along_w", column, panel["c" if i < 3 else "d"]))
            for n in names:
                means = {**by_class[n], "E0": errors[n]["Es"][:, 0].mean(), "E20": errors[n]["E20"].mean()}
                error_rows.append({"architecture": label, "unit": n,
                                   **{column: float(runde_raten(means[key])) for column, key in ERRORS_BY_CLASS.items()}})
            share = {k: np.array([by_class[n][k] for n in names]) for k in ("S_FA", "R_FA", "R_MD")}
            alarm_rate = np.array([errors[n]["alarm_rate"].mean() for n in names])
            error_summary = [
                {"quantity": "hospitals", "value": len(names)},
                {"quantity": "deferred_share", "value": DEFERRED_REPORTED},
                {"quantity": "median_false_alarms_share_of_errors", "value": float(runde_raten(np.median(share["S_FA"])))},
                {"quantity": "median_false_alarms_removed_by_deferral", "value": float(runde_raten(np.median(share["R_FA"])))},
                {"quantity": "median_missed_deaths_removed_by_deferral", "value": float(runde_raten(np.median(share["R_MD"])))},
                {"quantity": "hospitals_with_larger_share_of_false_alarms_removed", "value": int(np.sum(share["R_FA"] > share["R_MD"]))},
                {"quantity": "hospitals_with_alarm_rate_above_deferred_share", "value": int(np.sum(alarm_rate > DEFERRED_REPORTED))}]
        pairs += [("cohort_separation_entropy", "error_rate", "not drawn"), ("cohort_separation_density", "error_rate", "not drawn")]
        if with_positions:
            pairs.append(("cohort_separation_entropy", "missed_deaths_share_of_non_survivors", "not drawn"))
        for a, b, where in pairs:
            rho, low, high = spearman_with_interval(seed_values[a].mean(axis=1), seed_values[b].mean(axis=1))
            by_seed = np.array([spearman(seed_values[a][:, s], seed_values[b][:, s]) for s in range(len(config.SEEDS))])
            correlations.append({"architecture": label, "x": a, "y": b, "spearman_rho": rho, "ci95_low": low, "ci95_high": high,
                                 "rho_seed_min": float(by_seed.min()), "rho_seed_median": float(np.median(by_seed)),
                                 "rho_seed_max": float(by_seed.max()), "n_hospitals": len(names), "shown_in": where})
        log(f"{label}: finished ({time.time() - t0:.0f} s)")
        del data

    out = config.HOSPITALS
    pd.DataFrame([{"quantity": k, "value": v} for k, v in totals.items()]).to_csv(out / "hospital_selection.csv", index=False)
    pd.DataFrame(metrics).to_csv(out / "hospital_metrics.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "hospital_deferral.csv", index=False)
    pd.DataFrame(positions).to_csv(out / "hospital_positions.csv", index=False)
    pd.DataFrame(class_positions).to_csv(out / "hospital_class_positions.csv", index=False)
    pd.DataFrame(axis_rows, dtype=object).to_csv(out / "hospital_common_axis.csv", index=False)
    pd.DataFrame(error_rows).to_csv(out / "hospital_errors_by_class.csv", index=False)
    pd.DataFrame(error_summary, dtype=object).to_csv(out / "hospital_errors_summary.csv", index=False)
    pd.DataFrame(correlations).to_csv(out / "hospital_correlations.csv", index=False)
    log(f"written: nine tables in {out}  ({(time.time() - t_start) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
