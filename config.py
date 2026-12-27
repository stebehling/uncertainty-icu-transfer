"""
config.py: defines the paths, seeds and constants that every script of the package uses.

What it is for
    This is the only place where paths and run constants are set. All other scripts import
    them from here. The package trains three model families (GRU, LSTM, Transformer). The
    Monte Carlo dropout signals come from these same trained models: dropout is sampled at
    prediction time.
Reads
    The environment variables UQ_ROOT, MIMIC_DIR and EICU_DIR (all optional).
Writes
    Nothing by itself. ensure_run_folders() creates the run folders when a script calls it.
Checks
    None. describe() reports which paths exist.
How to run
    python config.py      (prints the resolved paths and whether they exist)

Layout of the working directory ROOT (default: the parent of the package folder):
    dataset.npz                      MIMIC-IV tensors and labels: the training pool, which is
                                     later split into a training and a validation part, and
                                     the test set (written by data/mimic_dataset.py)
    eicu_dataset_harmonized.npz      eICU-CRD tensor (written by data/prepare_eicu.py)
    rerun_natural/                   every run output, in the stage folders listed below
The stage folders have the same names as the folders of the shipped results in results/.
A new run and the shipped results can therefore be compared file by file (checks.py compare).
"""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("UQ_ROOT", PACKAGE_DIR.parent)).resolve()

# Raw data (PhysioNet, credentialed access). Only the scripts in data/ read them.
MIMIC_DIR = Path(os.environ.get("MIMIC_DIR", ROOT / "physionet" / "mimiciv" / "3.1"))
EICU_DIR = Path(os.environ.get("EICU_DIR", ROOT / "physionet" / "eicu-crd" / "2.0"))

# Prepared tensors
DATASET_MIMIC = ROOT / "dataset.npz"
DATASET_EICU = ROOT / "eicu_dataset_harmonized.npz"
EICU_MANIFEST = ROOT / "eicu_dataset_harmonized.manifest.json"

# Run outputs, one folder per stage. The folder names are German: suchen = search,
# modelle = models, vorhersagen = predictions, signale = uncertainty signals,
# abbildungen = figures. "ihm" in the file names stands for in-hospital mortality.
RUNS = ROOT / "rerun_natural"
SPLIT = RUNS / "01_split"          # split_v2.csv, manifest_split_v2.json
SEARCH = RUNS / "02_suchen"        # Optuna studies, beste_hp_<family>.json (best hyperparameters)
MODELS = RUNS / "03_modelle"       # modell_ihm_<family>_seed<n>.pt (model checkpoints)
CACHES = RUNS / "04_vorhersagen"   # p_ihm_*.npz, features_*.npz (patient-level; keep them local)
SIGNALS = RUNS / "05_signale"      # scores_*.npz, mc_mi_*.npz (patient-level),
                                   # ddu_seeds_natural.csv, mc_seeds_natural.csv
REPORT = RUNS / "06_report"        # aggregates: leistung_natural.csv (performance),
                                   # ebene3_natural.csv for level 3 (selective prediction), ...
FIGURES = RUNS / "07_abbildungen"
APPENDIX = RUNS / "08_appendix"    # supplementary tables and supporting analyses (aggregates)
HOSPITALS = RUNS / "09_hospitals"  # results per hospital under pseudonyms (aggregates)
LOGS = RUNS / "logs"

# Study constants
SEEDS = list(range(42, 52))        # ten training seeds per model family
MC_SEED = 42                       # seed of the Monte Carlo dropout masks; it is set once per
                                   # cohort, right before the passes
MC_PASSES = 30                     # Monte Carlo dropout passes per trained model
MC_MASKS = "full"                  # every dropout layer that was active in training is sampled:
                                   # the nn.Dropout modules and the dropout between the layers
                                   # of the recurrent encoder (see mc_passes in
                                   # models/architectures.py)
THRESHOLD = 0.1288                 # classification threshold = mortality rate of the training pool
THRESHOLD_SENSITIVITY = 0.5        # second threshold, for the sensitivity analysis
COVERAGE = 0.8                     # the risk is reported at 80 % coverage
N_TRIALS = 30                      # Optuna trials per model family

# The three model families of the study. The suffix "_det" stands for deterministic; "T1" is
# the Transformer. The Monte Carlo dropout signals come from these same trained models:
# dropout is sampled at prediction time.
BASE_FAMILIES = ["GRU_det", "LSTM_det", "T1_det"]
CONSTRAINED_FAMILIES = []          # empty: the package has no further families
REPORTED_FAMILIES = BASE_FAMILIES + CONSTRAINED_FAMILIES          # the three families above
ALL_FAMILIES = list(REPORTED_FAMILIES)                             # every family that is trained
LABELS = {"GRU_det": "GRU", "LSTM_det": "LSTM", "T1_det": "Transformer"}
ARCH_OF = {f: f.split("_")[0] for f in ALL_FAMILIES}               # architecture: GRU | LSTM | T1

# Results for single eICU-CRD hospitals (hospitals.py)
HOSPITAL_MIN_STAYS = 500                 # a hospital needs at least this many stays ...
HOSPITAL_MIN_DEATHS = 30                 # ... and at least this many deaths to be analysed
HOSPITAL_BOOTSTRAP_DRAWS = 1000          # bootstrap samples per interval
HOSPITAL_BOOTSTRAP_SEED_STAYS = 4345     # random seed: samples of the stays of a hospital
HOSPITAL_BOOTSTRAP_SEED_HOSPITALS = 4344 # random seed: samples of hospitals
HOSPITAL_POSITION_FAMILY = "GRU_det"     # model family whose representation the hospital figures show

# ---- Figures of the article -------------------------------------------------------------
# This is the only place in the repository where the numbers of the figures are set.
# Key   = what the figure shows; the key is also the last part of its file names.
# Value = number of the figure in the article ("S10" = Supplementary Fig. 10).
# figure_label() and figure_file() build every label and every file name from this table: the
# source data in figure_source_data/, the figures that figures.py draws, the table with the
# numbers per 100 patients, and the lists of figures in the two README files.
FIGURE_NUMBERS = {
    "levels": "1",                       # the uncertainty measures on the three levels
    "deferral": "2",                     # deferral per architecture: a-c eICU-CRD as a whole, d-f single hospitals
    "class_positions": "3",              # the single hospitals in the representation of the model
    "hospitals": "4",                    # uncertainty, shift and errors by class across the hospitals, four panels
    "deferral_per_100_patients": "5",    # schematic: deferral per 100 patients
    "prediction_distribution": "S1",
    "cohort_separation": "S2",
    "error_detection": "S3",
    "selective_prediction": "S4",
    "calibration_equal_width": "S5",
    "risk_coverage": "S6",
    "cross_entropy_skill": "S7",
    "deferral_per_350_patients": "S8",   # schematic: deferral per 350 patients
    "validation_curves": "S9",
    "calibration": "S10",                # calibration before and after transfer
    "signal_distributions": "S11",       # distributions of the uncertainty measures in both cohorts
    "loss_of_discrimination": "S12",     # change in discrimination against the position of the hospitals, three panels
}


def figure_label(key, panels="", word="Fig."):
    """Name of a figure as the article writes it, for example "Fig. 2d-f" or
    "Supplementary Fig. 10". `panels` is added to the number; `word` replaces "Fig."."""
    number = FIGURE_NUMBERS[key]
    return f"Supplementary {word} {number[1:]}{panels}" if number.startswith("S") else f"{word} {number}{panels}"


def figure_file(key, panels=""):
    """File name of a figure without its ending, for example "Figure_1_levels" or
    "SF10_calibration"."""
    number = FIGURE_NUMBERS[key]
    return f"SF{int(number[1:]):02d}_{key}" if number.startswith("S") else f"Figure_{number}{panels}_{key}"


# table with the numbers of the schematic "Deferral per 100 patients" (written by deferral_errors.py)
PER_100_TABLE = f"figure_{FIGURE_NUMBERS['deferral_per_100_patients']}_numbers.csv"

# Glossary of the German identifiers that stay in the code and in the output columns (see README)
GLOSSARY = {
    "familie": "model family", "arch": "architecture", "seed": "training seed", "domaene": "cohort (in_domain | transfer)",
    "ebene1_ood": "level 1, cohort separation", "ebene2_fehler": "level 2, error detection", "ebene3": "level 3, selective prediction",
    "schwelle": "classification threshold", "wert": "value", "signal": "uncertainty signal",
    "softmax_entropie": "predictive entropy", "dichte": "representation density (class-conditional Gaussian)",
    "mc_epistemisch": "logit variance across the Monte Carlo dropout passes of the trained model", "mi_epistemisch": "mutual information",
    "mi_gesamt": "total predictive uncertainty of the Monte Carlo / ensemble mean", "mi_aleatorisch": "aleatoric part",
    "fit_menge": "fitting set of the density (voll_natuerlich = whole training pool, mukhoti_balanciert = class-balanced subset)",
    "kovarianz": "covariance (klassenspezifisch = per class, tied = shared)", "steigung": "calibration slope",
    "achsenabschnitt": "calibration intercept", "ece": "expected calibration error", "temperatur": "temperature",
    "aurc": "area under the risk-coverage curve", "eaurc": "excess AURC", "risiko80": "risk at 80 % coverage",
    "fehlerrate": "misclassification rate", "praevalenz": "prevalence", "ce_roh": "cross-entropy, raw",
    "skill_roh": "skill relative to the prevalence baseline", "gruppe": "decile group", "anteil_fehler": "share of all misclassifications",
}


def ensure_run_folders():
    """Create the run folders. Calling it again does no harm. Every script that writes
    calls it."""
    for p in (RUNS, SPLIT, SEARCH, MODELS, CACHES, SIGNALS, REPORT, FIGURES, APPENDIX, HOSPITALS, LOGS):
        p.mkdir(parents=True, exist_ok=True)


def describe():
    """Return one line per path that says whether the path exists. It serves the input
    checks (--check-inputs of run_pipeline.py) and the quick check in the README."""
    rows = [("ROOT", ROOT), ("MIMIC_DIR", MIMIC_DIR), ("EICU_DIR", EICU_DIR), ("DATASET_MIMIC", DATASET_MIMIC),
            ("DATASET_EICU", DATASET_EICU), ("RUNS", RUNS)]
    return "\n".join(f"  {k:14s} {v}  {'(exists)' if Path(v).exists() else '(missing)'}" for k, v in rows)


if __name__ == "__main__":
    print(describe())
