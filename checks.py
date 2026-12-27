"""
checks.py: a smoke test on synthetic data and a comparison of a run with the shipped results.

What it is for
    Part 1 (smoke) tests the installation. It calls the core functions of the package on
    synthetic data, so it needs no PhysioNet data.
    Part 2 (compare) tests a new run. It compares the aggregate outputs of the run with the
    files in results/.
Reads
    smoke: nothing.
    compare: the reference folder (default results/) and <run>/rerun_natural.
Writes
    smoke: nothing (console only).
    compare: <run>/rerun_natural/logs/compare_with_results.md (one line per file).
Checks
    smoke: eleven groups of checks on the core functions; the comment block above part 1
    lists them.
    compare: CSV, Markdown and PNG files of the run equal the reference files; the comment
    block above part 2 gives the rules.
How to run
    python checks.py smoke [--cpu]                    (under a minute; prints PASS / FAIL per check)
    python checks.py compare [--run DIR] [--tolerance 0] [--allow GLOB]
                                                      (compares <run>/rerun_natural with results/)
"""
from __future__ import annotations

import os
import sys

if "--cpu" in sys.argv:                        # must happen before torch is imported
    # Use "-1" (no valid device), not an empty string. With an empty string torch still
    # reports CUDA as available and then fails in the cuDNN initialisation when the first
    # recurrent network is built.
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import fnmatch
import glob
import io
import numpy as np
import numpy as np  # noqa: E402
import pandas as pd
import re
import torch  # noqa: E402
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import common as C  # noqa: E402
from models import architectures as A  # noqa: E402
import uncertainty as D  # noqa: E402
from uncertainty import fit_varianten, _l2norm  # noqa: E402
from evaluation import _logits, _temperatur, _ece, kalibrierung, _risk_coverage, COVERAGE_GITTER, mi_share  # noqa: E402
import hospitals  # noqa: E402
import deferral_errors  # noqa: E402
import figures  # noqa: E402
from data import prepare_eicu  # noqa: E402


# ==========================================================================================
# Part 1: smoke test (python checks.py smoke)
# ------------------------------------------------------------------------------------------
# The smoke test calls the core functions of the package on synthetic data. It needs no
# PhysioNet data. It only shows that the installation works; every reported number needs the
# real cohorts.
#
# Reads:    nothing from PhysioNet; S10 reads the shipped tables in results/09_hospitals
# Writes:   nothing that is kept (console only; S10 draws into a temporary folder)
# Checks (the test prints the labels S1 to S11):
#   S1 one-hot encoding of the Glasgow Coma Scale (GCS) block: 13 raw variables become 25
#      model inputs
#   S2 every model family builds and runs a forward pass (one logit per patient)
#   S3 seeding: the same seed gives bit-identical initial weights, a different seed does not
#   S4 training loop: two epochs of the GRU family and one of the Transformer family; the
#      validation loss (binary cross-entropy, BCE) is finite; a second GRU training with the
#      same seed reproduces the validation history bit for bit
#   S5 Monte Carlo dropout of the trained model: the passes differ (dropout is active,
#      including the dropout between the layers of the recurrent encoder); the decomposition
#      U_total = U_alea + MI holds (total uncertainty = aleatoric part + mutual information);
#      MI and the logit variance are non-negative; the same mask seed reproduces the passes;
#      the model is back in eval mode afterwards; share of the mutual information in the
#      total uncertainty
#   S6 representation density: feature extraction, class-conditional Gaussian (per-class and
#      shared covariance), relative density score, per-class Gaussian mixture model (GMM),
#      L2-normalised density; the scores are finite and the AUROCs of level 1 (cohort
#      separation) lie in [0, 1]
#   S7 performance: temperature by LBFGS, expected calibration error (ECE) on deciles,
#      calibration slope / intercept / calibration-in-the-large (CITL) by IRLS, binary entropy
#   S8 selective prediction: risk-coverage curve on the 96-point grid, area under that curve
#      (AURC), excess AURC (E-AURC) >= 0, risk at 80 % coverage
#   S9 eICU-CRD preparation: the hourly rules and the Glasgow Coma Scale from all charted
#      sources, on constructed stays (the self-test of data/prepare_eicu.py)
#   S10 single hospitals: naming and selection of hospitals, bootstrap draws, deferral
#      curve, Spearman interval and errors by class (the self-test of hospitals.py); position
#      of a cohort in the representation of the trained GRU; the vertical axis shared by the
#      panels of the class-position figure; the four hospital figures are drawn from the
#      shipped tables
#   S11 error types under deferral: false alarms and missed deaths among the deferred
#      patients on a constructed case and on synthetic predictions; rounding of the shares
#      of the schematic "Deferral per 100 patients" (half up, largest remainder)
# Run:      python checks.py smoke [--cpu]      (under a minute; --cpu hides the GPU)
# Exit code: 0 if all checks pass, 1 otherwise (see exit_process in common.py for the way the
#           script ends on Windows after a GPU run).
#
# The synthetic cohort has no clinical meaning: 48 hourly steps of 13 standard-normal
# variables, the last one treated as the GCS, and an outcome drawn from a logistic function
# of two of them. The data loaders common.lade_natural / lade_eicu check the real cohort
# sizes; these checks are deliberately not touched. This test therefore does not run the
# pipeline stages; it calls the functions they are built from.
# ==========================================================================================




# sizes of the synthetic sets: training, validation, test, and a shifted cohort
N_TR, N_VAL, N_TE, N_OOD = 384, 96, 128, 128
# small hyperparameter sets for the recurrent models (GRU, LSTM) and for the Transformer
HP_RNN = {"input_size": 25, "hidden_size": 16, "num_layers": 2, "dropout": 0.2,
          "batch_size": 32, "learning_rate": 1e-3, "num_epochs": 2}
HP_T = {"input_size": 25, "d_model": 16, "nhead": 2, "num_layers": 1, "dim_feedforward": 32,
        "dropout": 0.1, "batch_size": 32, "learning_rate": 1e-3, "num_epochs": 1}

RESULTS = []


def check(name, ok, detail=""):
    """Record the result of one check and print PASS or FAIL with an optional detail."""
    RESULTS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    return bool(ok)


def synthetic(n, rng, shift=0.0):
    """Return a synthetic cohort: a standardised tensor (n, 48, 13) of standard-normal values
    plus `shift`, and a 0/1 outcome drawn from a logistic function of two of the variables."""
    X = rng.normal(size=(n, 48, 13)).astype(np.float32) + np.float32(shift)
    eta = 2.0 * X[:, :, 0].mean(axis=1) + 0.5 * X[:, -1, 1] - 1.2
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-eta))).astype(np.float32)
    return X, y


def main_smoke(argv=None):
    """Run the smoke test. Returns 0 if all checks pass, else 1."""
    ap = argparse.ArgumentParser(description="Smoke test of the package on synthetic data.")
    ap.add_argument("--cpu", action="store_true", help="hide the GPU (set before torch is imported)")
    ap.parse_args(argv)
    print(f"device {A.GERAET} | torch {torch.__version__} | numpy {np.__version__}")
    rng = np.random.default_rng(0)
    mw, std = np.zeros(13), np.ones(13)
    # GCS channel: mean 11 and SD 3, so the de-standardised GCS is about N(11, 3); it is then
    # clipped to 3..15
    mw[A.GCS_INDEX], std[A.GCS_INDEX] = 11.0, 3.0
    Xtr13, ytr = synthetic(N_TR, rng)
    Xva13, yva = synthetic(N_VAL, rng)
    Xte13, yte = synthetic(N_TE, rng)
    # a shifted synthetic cohort (every value + 1.5); the density checks take it as the
    # second cohort
    Xood13, yood = synthetic(N_OOD, rng, shift=1.5)

    # S1 one-hot encoding ------------------------------------------------------------
    print("S1 one-hot encoding")
    X25 = A.one_hot_gcs(Xtr13, mw, std)
    check("13 variables -> 25 inputs", X25.shape == (N_TR, 48, 25), str(X25.shape))
    check("one-hot block sums to 1 in every hour", np.allclose(X25[:, :, 12:25].sum(axis=2), 1.0))
    check("continuous block unchanged", np.array_equal(X25[:, :, :12], np.delete(Xtr13, A.GCS_INDEX, axis=2)))
    to = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float32)  # noqa: E731
    daten = {"Xtr": to(X25), "ytr": to(ytr), "Xval": to(A.one_hot_gcs(Xva13, mw, std)), "yval": to(yva),
             "Xte": to(A.one_hot_gcs(Xte13, mw, std)), "yte": to(yte), "input_size": 25, "mw": mw, "std": std}
    Xood = to(A.one_hot_gcs(Xood13, mw, std))

    # S2 model building and forward pass ----------------------------------------------
    print("S2 model factory and forward pass")
    modelle = {}
    for fam in C.FAMILIEN:
        hp = HP_T if fam.startswith("T1") else HP_RNN
        C.seed_alles(42)
        try:
            m = C.baue_modell_natural(hp, fam)
            m.eval()
            with torch.no_grad():
                out = m(daten["Xte"][:8].to(A.GERAET))
            ok = torch.is_tensor(out) and out.shape == (8,)
            n_par = sum(p.numel() for p in m.parameters())
            check(f"{fam}: builds, forward pass gives the expected output", ok, f"{n_par:,} parameters")
            modelle[fam] = m
        except SystemExit as e:
            check(f"{fam}: builds", False, str(e))

    # S3 seeding -----------------------------------------------------------------------
    print("S3 seeding")

    def init_hash(seed):
        C.seed_alles(seed)
        m = C.baue_modell_natural(HP_RNN, "GRU_det")
        return C.sha(b"".join(p.detach().cpu().numpy().tobytes() for p in m.parameters()))
    h42a, h42b, h43 = init_hash(42), init_hash(42), init_hash(43)
    check("same seed -> bit-identical initial weights", h42a == h42b)
    check("different seed -> different initial weights", h42a != h43)

    # S4 training loop -----------------------------------------------------------------
    print("S4 training loop (two epochs each)")
    verlaeufe = {}
    for fam in ("GRU_det", "T1_det"):
        hp = HP_T if fam.startswith("T1") else HP_RNN
        C.seed_alles(42)
        m = C.baue_modell_natural(hp, fam)
        m, verlauf, s_ep = C.trainiere_mit_val(m, daten, hp, fam)
        ok = len(verlauf) == hp["num_epochs"] and all(np.isfinite(v) and v > 0 for v in verlauf)
        check(f"{fam}: {hp['num_epochs']} epoch(s), finite validation BCE", ok,
              f"val BCE {verlauf} ({s_ep:.2f} s/epoch)")
        verlaeufe[fam] = (m, verlauf)
    C.seed_alles(42)
    m2 = C.baue_modell_natural(HP_RNN, "GRU_det")
    _, verlauf2, _ = C.trainiere_mit_val(m2, daten, HP_RNN, "GRU_det")
    check("GRU_det: repeated training with the same seed reproduces the validation history",
          verlauf2 == verlaeufe["GRU_det"][1], f"{verlauf2} vs {verlaeufe['GRU_det'][1]}")

    # S5 Monte Carlo dropout of the trained model -------------------------------------
    print("S5 Monte Carlo dropout (passes of the trained GRU with its dropout switched on)")
    m_det = verlaeufe["GRU_det"][0]
    # the mask seed is set right before the passes, so the same seed gives the same passes
    torch.manual_seed(C.MC_ZIEHUNGS_SEED)
    M = A.mc_passes(m_det, daten["Xte"], T=5, batch_size=64)
    check("5 passes x N logits, finite", M.shape == (5, N_TE) and np.isfinite(M).all(), str(M.shape))
    anteil = float((M.max(0) - M.min(0) > 1e-6).mean())
    check("the passes differ (dropout active, recurrent encoder sampled); model back in eval mode",
          anteil > 0.5 and not m_det.training and not m_det.rnn.training,
          f"share of patients with differing passes {anteil:.2f}")
    sig = A.mc_signale(M)
    check("U_total = U_alea + MI, MI >= 0, logit variance >= 0",
          np.allclose(sig["u_total"], sig["u_alea"] + sig["mi"], atol=1e-9) and (sig["mi"] >= -1e-9).all()
          and (sig["logit_var"] >= 0).all(), f"max MI {sig['mi'].max():.3f}, max logit variance {sig['logit_var'].max():.3f}")
    torch.manual_seed(C.MC_ZIEHUNGS_SEED)
    M2 = A.mc_passes(m_det, daten["Xte"], T=5, batch_size=64)
    check("the same mask seed reproduces the passes bit for bit", np.array_equal(M, M2))
    share = mi_share(sig["mi"], sig["u_total"])
    check("share of the mutual information in the total uncertainty: constructed case 0.25, synthetic cohort in [0, 1]",
          abs(mi_share(np.array([0.1, 0.3]), np.array([0.6, 1.0])) - 0.25) < 1e-12 and 0.0 <= share <= 1.0, f"share {share:.3f}")

    # S6 representation density --------------------------------------------------------
    print("S6 representation density")
    fkt, quelle = D.signal_funktionen()
    m_det = verlaeufe["GRU_det"][0]
    # features of the fitting set, the test set and the shifted cohort
    Ffit = fkt["extrahiere_features"](m_det, daten["Xtr"])
    Fte = fkt["extrahiere_features"](m_det, daten["Xte"])
    Food = fkt["extrahiere_features"](m_det, Xood)
    check("penultimate features (N, hidden)", Ffit.shape == (N_TR, HP_RNN["hidden_size"]), f"{Ffit.shape}, source {quelle}")
    y_fit = ytr.astype(int)
    aurocs = {}
    for tied in (False, True):
        g = fkt["fit_gda"](Ffit, y_fit, tied=tied)
        s_id, s_ood = fkt["neg_log_dichte"](Fte, g), fkt["neg_log_dichte"](Food, g)
        au = fkt["ood_auroc"](s_id, s_ood)
        aurocs[tied] = au
        check(f"class-conditional Gaussian (tied={tied}): finite scores, level-1 AUROC in [0, 1]",
              np.isfinite(s_id).all() and np.isfinite(s_ood).all() and 0.0 <= au <= 1.0, f"AUROC {au:.3f}")
    var = fit_varianten(Ffit, y_fit, fkt)
    for name, fn in var.items():
        s_id, s_ood = fn(Fte), fn(Food)
        au = fkt["ood_auroc"](s_id, s_ood)
        check(f"variant {name}: finite scores, AUROC in [0, 1]", np.isfinite(s_id).all() and np.isfinite(s_ood).all()
              and 0.0 <= au <= 1.0, f"AUROC {au:.3f}")
    check("L2 normalisation gives unit rows", np.allclose(np.linalg.norm(_l2norm(Ffit), axis=1), 1.0))

    # S7 performance and calibration ---------------------------------------------------
    print("S7 performance and calibration")
    lv = _logits(m_det, daten["Xval"])
    T = _temperatur(lv, daten["yval"])
    check("temperature by LBFGS is finite and > 0", np.isfinite(T) and T > 0, f"T = {T:.3g}")
    p = torch.sigmoid(_logits(m_det, daten["Xte"])).numpy().astype(np.float64)
    kanten = np.quantile(p, np.linspace(0, 1, 11))
    e = _ece(p, yte.astype(np.float64), kanten)
    check("decile ECE in [0, 1]", 0.0 <= e <= 1.0, f"ECE {e:.3f}")
    try:
        slope, intercept, citl = kalibrierung(p, yte.astype(np.float64))
        check("IRLS calibration slope / intercept / CITL finite", all(np.isfinite([slope, intercept, citl])),
              f"slope {slope:.3f}, intercept {intercept:.3f}, CITL {citl:.3f}")
    except SystemExit as ex:
        check("IRLS calibration", False, str(ex))
    H = fkt["binaere_entropie"](p)
    check("binary entropy in [0, ln 2]", np.isfinite(H).all() and (H >= 0).all() and (H <= np.log(2) + 1e-9).all())

    # S8 selective prediction ----------------------------------------------------------
    print("S8 selective prediction")
    fehler = ((p > C.SCHWELLEN[0][1]).astype(int) != yte.astype(int))
    aurc, eaurc, r80, kurve = _risk_coverage(H, fehler)
    check("risk-coverage: AURC in [0, 1], E-AURC >= 0, risk at 80 % in [0, 1], 96-point curve",
          0.0 <= aurc <= 1.0 and eaurc >= -1e-12 and 0.0 <= r80 <= 1.0 and kurve.shape == (len(COVERAGE_GITTER),)
          and kurve.shape == (96,), f"AURC {aurc:.3f}, E-AURC {eaurc:.3f}, risk@80 {r80:.3f}")
    check("the sorting is stable: a perfect score gives E-AURC 0", abs(_risk_coverage(fehler.astype(float), fehler)[1]) < 1e-12)

    # S9 eICU-CRD preparation ----------------------------------------------------------
    print("S9 eICU-CRD preparation: hourly rules and Glasgow Coma Scale from all charted sources")
    try:
        prepare_eicu.self_test()
        check("self-test of data/prepare_eicu.py", True)
    except SystemExit as ex:
        check("self-test of data/prepare_eicu.py", False, str(ex))

    # S10 single hospitals -------------------------------------------------------------
    print("S10 single hospitals")
    try:
        hospitals.self_test()
        check("self-test of hospitals.py", True)
    except SystemExit as ex:
        check("self-test of hospitals.py", False, str(ex))
    # position of the shifted cohort in the representation of the trained GRU: the output
    # layer applied to the representations must give the predictions of the model
    w_out = m_det.kopf.weight.detach().cpu().numpy().astype(np.float64).ravel()
    b_out = float(m_det.kopf.bias.detach().cpu().numpy().ravel()[0])
    p_ood = torch.sigmoid(_logits(m_det, Xood)).numpy().astype(np.float64)
    try:
        frame = hospitals.position_frame(w_out, b_out, Ffit.astype(np.float64), y_fit,
                                         {"test": Fte.astype(np.float64), "eicu": Food.astype(np.float64)},
                                         p, p_ood, name="smoke test", tolerance=1e-4)
        axis = hospitals.common_axis(frame)
        pos = hospitals.unit_position(frame, None, yood.astype(int), yte.astype(int), axis)
        werte = [pos[k] for k in ("shift_along_w", "shift_orthogonal_to_w", "class_distance_along_w")]
        check("output layer applied to the representations gives the predictions",
              frame["worst_prediction_difference"] < 1e-4, f"largest difference {frame['worst_prediction_difference']:.1e}")
        check("position of the shifted cohort: finite values, orthogonal shift > 0",
              bool(np.isfinite(werte).all()) and pos["shift_orthogonal_to_w"] > 0 and len(pos["classes"]) == 4,
              f"along w {werte[0]:.2f}, orthogonal {werte[1]:.2f}, class distance {werte[2]:.2f} (pooled within-class SD)")
        right_angle, length = abs(float(axis["u"] @ frame["w_hat"])), float(np.linalg.norm(axis["u"]))
        check("common vertical axis: orthogonal to w, length 1, shift of the cohort not negative",
              right_angle < 1e-9 and abs(length - 1.0) < 1e-9 and pos["shift_on_common_axis"] >= 0.0,
              f"scalar product with w {right_angle:.1e}, shift on the axis {pos['shift_on_common_axis']:.2f}")
        # share of the variance along the axis, from the variances of the single dimensions
        rest = frame["h"]["eicu"] - np.outer(frame["h"]["eicu"] @ frame["w_hat"], frame["w_hat"])
        expected = float(np.var(rest @ axis["u"], ddof=1) / np.var(rest, axis=0, ddof=1).sum())
        check("common vertical axis: share of the variance orthogonal to w", abs(axis["variance_share"] - expected) < 1e-9 and 0.0 < expected <= 1.0,
              f"share {axis['variance_share']:.3f}")
    except SystemExit as ex:
        check("position in the representation", False, str(ex))
    import tempfile
    shipped = config.PACKAGE_DIR / "results" / "09_hospitals"
    with tempfile.TemporaryDirectory() as tmp:
        try:
            figures.main(["--tables", str(shipped), "--out", tmp])
            drawn = sorted(os.path.basename(f) for f in glob.glob(os.path.join(tmp, "*.png")))
            check("figures.py draws the four hospital figures from the shipped tables", len(drawn) == 4, ", ".join(drawn))
        except SystemExit as ex:
            check("figures.py draws the hospital figures from the shipped tables", False, str(ex))

    # S11 error types under deferral ---------------------------------------------------
    print("S11 error types under deferral")
    # A constructed case with five patients and the threshold 0.1288. Two false alarms
    # (risk 0.5 and 0.2, survived), one missed death (risk 0.05, died), two correct
    # predictions. One patient is deferred: the one with the highest entropy (risk 0.5).
    p5 = np.array([0.5, 0.2, 0.05, 0.01, 0.9])
    y5 = np.array([0.0, 0.0, 1.0, 0.0, 1.0])
    try:
        r5 = deferral_errors.je_seed(p5, y5)
        check("constructed case: one of two false alarms and no missed death among the deferred",
              r5["fp_erfasst"] == 0.5 and r5["fn_erfasst"] == 0.0 and r5["fn_anteil_verbleibend"] == 0.5
              and abs(r5["fehlerrate"] - 0.6) < 1e-12 and abs(r5["risiko_akzeptiert"] - 0.5) < 1e-12,
              f"false alarms {r5['fp_erfasst']:.2f}, missed deaths {r5['fn_erfasst']:.2f}")
        # synthetic predictions: risks drawn from a beta distribution, outcomes drawn from them
        ps = rng.beta(0.6, 3.0, size=4000)
        ys = rng.binomial(1, ps).astype(float)
        rs = deferral_errors.je_seed(ps, ys)
        check("synthetic predictions: all shares finite and in [0, 1]",
              all(np.isfinite(v) and 0.0 <= v <= 1.0 for v in rs.values()),
              f"false alarms among the deferred {rs['fp_erfasst']:.2f}, missed deaths {rs['fn_erfasst']:.2f}")
    except SystemExit as ex:
        check("error types under deferral", False, str(ex))
    anteile = deferral_errors.largest_remainder([31.5, 36.43, 16.06, 4.66, 3.39, 2.55, 1.95, 1.51, 1.13, 0.82])
    check("rounding: shares by largest remainder sum to 100; 0.125 rounds half up to 0.13",
          sum(anteile) == 100 and deferral_errors.half_up(0.125, 2) == "0.13" and deferral_errors.half_up(2.5) == 3,
          ", ".join(str(a) for a in anteile))
    # constructed error rates of 20.6 % (all patients) and 8.4 % (kept): 20.6 -> 21, 80 x 0.084 = 6.72 -> 7, 21 - 7 = 14
    fall = {"per_family": {name: pd.Series({"err": 0.206, "err_kept": 0.084}) for name, _ in deferral_errors.FAM}}
    zahlen = deferral_errors.counts_per_100(fall)
    check("counts per 100 patients: rounded once from the unrounded rates, the two parts add up", zahlen == (21, 14, 7), ", ".join(str(a) for a in zahlen))

    n_ok, n = sum(RESULTS), len(RESULTS)
    print(f"\n{n_ok} of {n} checks passed -> {'PASS' if n_ok == n else 'FAIL'}")
    sys.stdout.flush()
    return 0 if n_ok == n else 1



# ==========================================================================================
# Part 2: comparison of a run with the shipped results (python checks.py compare)
# ------------------------------------------------------------------------------------------
# The comparison takes the aggregate outputs of a run and compares them with the shipped
# results. A new run must reproduce every shipped table and figure.
#
# Reads:    <reference>: by default the results/ folder of the package (same layout as
#           rerun_natural/);
#           <run>/rerun_natural/{05_signale, 06_report, 07_abbildungen, 08_appendix,
#           09_hospitals}
# Writes:   <run>/rerun_natural/logs/compare_with_results.md  (one line per file)
# Checks:   CSV  identical text, or identical parsed values when only the formatting
#                differs; floats are compared exactly (bit-identical) unless --tolerance
#                is given
#           MD   identical after dropping the lines that carry a date, a time or a version
#                note (pattern VOLATILE)
#           PNG  identical pixels (RGB); a size difference is reported as such
#           Rows of model families that this package does not train (pattern T2_ROW) are
#           dropped on both sides before comparing. In CSV files the columns
#           familie/arch/family (model family, architecture) are searched; in MD files
#           every line that names such a family is dropped.
#           Arrays, PDF files, logs and the JSON files that record the time of a run are
#           not compared (EXCLUDE).
#           The exit code is 1 if any compared file differs or is missing in the run, else
#           0. --allow GLOB marks files whose difference is expected; they are reported but
#           not counted.
# Run:      python checks.py compare [--run <UQ_ROOT>] [--reference <folder>] [--tolerance 0]
#                                    [--allow GLOB]
# ==========================================================================================

PACKAGE_RESULTS = config.PACKAGE_DIR / "results"
SUBFOLDERS = ("05_signale", "06_report", "07_abbildungen", "08_appendix", "09_hospitals")
# Files that are skipped: two runs cannot give identical files (arrays, PDF files, logs and
# the JSON files that record the time of a run).
EXCLUDE = ("*.npz", "*.pdf", "*.log", "manifest_*.json")
# Lines that match VOLATILE (a date, a time, a version note) are skipped in Markdown files.
VOLATILE = re.compile(r"(\d{4}-\d{2}-\d{2}|\d{2}:\d{2}|SKRIPT_STAND|Skriptstand|generated|Generated|Stand |version|Version|origin)", re.I)
# T2_ROW matches the names of model families that this package does not train.
T2_ROW = re.compile(r"(?:T2R?_det\b|\bT2R?\b|sigma ?Reparam|σReparam)", re.I)
# Names of the columns that can hold the model family (familie = model family).
FAMILY_COLUMNS = ("familie", "arch", "family", "Familie", "Model family", "model_family")


def excluded(rel):
    """True if the file name matches one of the EXCLUDE patterns."""
    name = os.path.basename(rel)
    return any(fnmatch.fnmatch(name, pat) for pat in EXCLUDE)


def drop_t2_rows(df):
    """Drop every row that names a model family this package does not train (pattern
    T2_ROW). The family columns (FAMILY_COLUMNS) are searched; if the table has none of
    them, all columns are searched. The family column is not always the first one: some
    appendix tables stack blocks with different layouts."""
    cols = [c for c in FAMILY_COLUMNS if c in df.columns] or list(df.columns)
    hit = np.zeros(len(df), dtype=bool)
    for c in cols:
        hit |= df[c].astype(str).str.contains(T2_ROW, regex=True).fillna(False).to_numpy()
    return df[~hit].reset_index(drop=True)


def norm_md(text):
    """Prepare Markdown text for the comparison: drop the lines that match VOLATILE or
    T2_ROW and strip trailing spaces."""
    return "\n".join(l.rstrip() for l in text.splitlines() if not VOLATILE.search(l) and not T2_ROW.search(l)).strip()


def compare_csv(a, b, tol):
    """Compare two CSV files. Returns (status, detail); `tol` is the allowed absolute
    difference per numeric cell."""
    ta, tb = open(a, encoding="utf-8").read(), open(b, encoding="utf-8").read()
    if ta == tb:
        return "identical", ""
    try:
        da, db = pd.read_csv(io.StringIO(ta)), pd.read_csv(io.StringIO(tb))
    except Exception as e:  # for example a table whose rows have different lengths
        return "differs", f"text differs and could not be parsed: {e}"
    # rows of model families that this package does not train are dropped on both sides
    da, db = drop_t2_rows(da), drop_t2_rows(db)
    if list(da.columns) != list(db.columns):
        return "differs", f"columns {list(da.columns)} vs {list(db.columns)}"
    if da.shape != db.shape:
        return "differs", f"shape {da.shape} vs {db.shape} (after dropping the rows of model families that this package does not train)"
    worst = 0.0
    for c in da.columns:
        x, y = da[c], db[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xa, ya = x.to_numpy(dtype=float), y.to_numpy(dtype=float)
            both_nan = np.isnan(xa) & np.isnan(ya)
            diff = np.abs(xa - ya)
            diff[both_nan] = 0.0
            if np.isnan(diff).any():
                return "differs", f"column {c}: NaN pattern differs"
            worst = max(worst, float(diff.max()) if len(diff) else 0.0)
        elif not x.astype(str).equals(y.astype(str)):
            k = int(np.argmax(~(x.astype(str).to_numpy() == y.astype(str).to_numpy())))
            return "differs", f"column {c}, row {k}: '{x.iloc[k]}' vs '{y.iloc[k]}'"
    if worst <= tol:
        return ("identical" if worst == 0 else "within tolerance"), (f"max |Δ| {worst:.3g}" if worst else "values identical, formatting differs")
    return "differs", f"max |Δ| {worst:.3g}"


def compare_md(a, b):
    """Compare two Markdown files after norm_md. Returns (status, detail)."""
    na, nb = norm_md(open(a, encoding="utf-8").read()), norm_md(open(b, encoding="utf-8").read())
    if na == nb:
        return "identical", ""
    la, lb = na.splitlines(), nb.splitlines()
    for i, (x, y) in enumerate(zip(la, lb)):
        if x != y:
            return "differs", f"first difference at normalised line {i + 1}: '{x[:60]}' vs '{y[:60]}'"
    return "differs", f"{len(la)} vs {len(lb)} normalised lines"


def compare_png(a, b):
    """Compare two PNG files pixel by pixel (RGB). Returns (status, detail)."""
    from PIL import Image
    ia, ib = Image.open(a), Image.open(b)
    if ia.size != ib.size:
        return "differs", f"size {ia.size} vs {ib.size}"
    xa, xb = np.asarray(ia.convert("RGB"), dtype=np.int16), np.asarray(ib.convert("RGB"), dtype=np.int16)
    d = int(np.abs(xa - xb).max())
    return ("identical", "") if d == 0 else ("differs", f"max pixel difference {d}")


def main_compare(argv=None):
    """Compare every reference file with the file of the run and write the report.
    Returns 0 if nothing differs or is missing, 1 otherwise, 2 if the reference is missing."""
    ap = argparse.ArgumentParser(description="Compare a run with the shipped results (package acceptance).")
    ap.add_argument("--run", default=str(config.ROOT), help="working directory of the run (UQ_ROOT)")
    ap.add_argument("--reference", default=str(PACKAGE_RESULTS), help="reference tree with the same subfolders")
    ap.add_argument("--tolerance", type=float, default=0.0, help="allowed |Δ| per numeric cell (default 0 = bit-identical)")
    ap.add_argument("--only", default=None, help="glob on the relative path, e.g. '06_report/*' or '*/table_s3*'")
    ap.add_argument("--allow", action="append", default=[], metavar="GLOB",
                    help="relative path (glob) whose difference is expected; reported as 'differs (allowed)', not counted")
    a = ap.parse_args(argv)
    run = Path(a.run) / "rerun_natural"
    ref = Path(a.reference)
    if not ref.exists():
        print(f"ABORT: reference folder missing: {ref}")
        return 2
    rows, n_bad = [], 0
    for sub in SUBFOLDERS:
        for p in sorted(glob.glob(str(ref / sub / "**" / "*"), recursive=True)):
            if not os.path.isfile(p):
                continue
            rel = os.path.relpath(p, ref).replace(os.sep, "/")
            if excluded(rel) or (a.only and not fnmatch.fnmatch(rel, a.only)):
                continue
            q = run / rel
            if not q.exists():
                rows.append((rel, "missing in run", ""))
                n_bad += 1
                continue
            try:
                if p.endswith(".csv"):
                    status, detail = compare_csv(str(q), p, a.tolerance)
                elif p.endswith(".md"):
                    status, detail = compare_md(str(q), p)
                elif p.endswith(".png"):
                    status, detail = compare_png(str(q), p)
                else:
                    status, detail = ("identical", "") if open(q, "rb").read() == open(p, "rb").read() else ("differs", "bytes differ")
            except Exception as e:
                status, detail = "differs", f"error: {e}"
            if status == "differs" and any(fnmatch.fnmatch(rel, g) for g in a.allow):
                status = "differs (allowed)"
            elif status == "differs":
                n_bad += 1
            rows.append((rel, status, detail))
    lines = [f"# Comparison of the run {run} with {ref}", "",
             f"{datetime.now():%Y-%m-%d %H:%M}; {len(rows)} files; {n_bad} differ or are missing; tolerance {a.tolerance}; "
             "rows of model families that this package does not train dropped on both sides; excluded patterns: " + ", ".join(EXCLUDE) + "."
             + (f" Allowed differences (not counted): {', '.join(a.allow)}." if a.allow else ""), "",
             "| file | status | detail |", "|---|---|---|"] + [f"| {r} | {s} | {d} |" for r, s, d in rows]
    out = run / "logs" / "compare_with_results.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for r, s, d in rows:
        if s != "identical":
            print(f"  [{s.upper():15s}] {r}  {d}")
    print(f"{len(rows)} files compared, {n_bad} differ or missing -> {out}")
    return 1 if n_bad else 0



def main(argv=None):
    """Start part 1 or part 2; the first argument is "smoke" or "compare"."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("smoke", "compare"):
        print("usage: python checks.py smoke [--cpu]   |   python checks.py compare [--run DIR] [--reference DIR] [--tolerance X] [--allow GLOB]")
        return 2
    if argv[0] == "smoke":
        return main_smoke([x for x in argv[1:] if x != "--cpu"] + (["--cpu"] if "--cpu" in argv else []))
    return main_compare(argv[1:])


if __name__ == "__main__":
    C.run_main(main)
