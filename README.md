# Code for "Prediction-time uncertainty flags individual errors but not performance loss when clinical AI models move between hospitals"

This repository holds the code of the article: 17 Python files that take the raw PhysioNet tables of
MIMIC-IV v3.1 and eICU-CRD v2.0 through data preparation, model training, Monte Carlo dropout, deep
ensembles, the three levels of evaluation (cohort separation, error detection, selective prediction) and
the analysis of single hospitals. One run produces Tables 1 to 3, the numbers behind Fig. 1 to 5 and behind
Supplementary Fig. 10 to 12, and Fig. 2d-f, Fig. 3, Fig. 4 and Supplementary Fig. 12 as drawn
figures, all at the classification threshold 0.1288.

`results/` holds the selected hyperparameters and the summary tables behind the tables and figures of the
article. A new run therefore needs no hyperparameter search and can be compared with them file by file.
Where each file comes from, and how a new run of this code compares with it, is described in "Shipped
results and the numbers of the article".
`figure_source_data/` holds the plotted values of the figures that this code does not draw: Fig. 1 and
Fig. 2a-c of the main text and Supplementary Fig. 1 to 11. What the article reports and this
repository does not compute is listed in "What this repository does not compute".

No patient-level data, no trained model and no hospital identifier is included. Hospitals appear only
under the names K01, K02, ... (see "Single hospitals" below).

Version 2.1.0 (2026-12-26).

## What changed since version 2.0.0

`hospitals.py` now also computes, for the GRU and per hospital, the false alarms as a share of the
survivors, the missed deaths as a share of the non-survivors and the misclassified patients as a share
of all patients, without deferral and after deferral of the 20 % of patients with the highest predictive
entropy (new tables `hospital_errors_by_class.csv` and `hospital_errors_summary.csv` in
`results/09_hospitals/`). `hospital_correlations.csv` has 13 new rows; its 15 earlier rows are unchanged
except for the panel named in the column `shown_in`. Fig. 4 now has four panels, with these errors in
panels c and d, and its former panels c, d and e are drawn as Supplementary Fig. 12a-c. The title of the
article changed. All other files in `results/` and `figure_source_data/` are unchanged, and of the Python
files only `checks.py`, `config.py`, `figures.py`, `hospitals.py` and `run_pipeline.py` changed.

## What changed since version 1.1 (2026-10-26)

1. **Glasgow Coma Scale in eICU-CRD from all charted sources.** Version 1.1 read the Glasgow Coma Scale
   (GCS) of eICU-CRD from one nurse-charted total score only. Version 2.0 reads all five places in which
   eICU-CRD charts the GCS (section "The Glasgow Coma Scale in eICU-CRD"). This is now the default of
   `data/prepare_eicu.py`. The MIMIC-IV data, the split and the trained models are unchanged; every result
   on eICU-CRD changed, because the models see more measured GCS values there. The option
   `--gcs-first-source-only` rebuilds the eICU-CRD tensor of version 1.1.
2. **Single hospitals.** New script `hospitals.py`: selection of the eICU-CRD hospitals with enough stays
   and deaths, AUROC per hospital with a bootstrap interval, cohort separation, deferral per hospital,
   position of each hospital in the model's representation, Spearman correlations across hospitals. New
   script `figures.py`: draws Fig. 2d-f, Fig. 3, Fig. 4 and Supplementary Fig. 12 from the tables of
   `hospitals.py`. New stages
   `--hospitals` and `--figures` in `run_pipeline.py`; both are part of `--all`.
3. **Errors among the deferred patients.** New script `deferral_errors.py`: when the most uncertain 20 %
   of the external patients are deferred, the share of the false alarms and of the missed deaths that is
   among the deferred patients, the misclassifications per tenth of patients sorted by predictive
   entropy, and the numbers of Fig. 5. New stage `--deferral-errors` in `run_pipeline.py`, part of `--all`.
4. **Results updated.** `results/` holds the summary tables of the run that the article reports, and
   `figure_source_data/` the plotted values of the article's figures. New folder `results/09_hospitals/`,
   three new tables in `results/08_appendix/` and one in `results/06_report/`: `mc_mi_share_natural.csv`,
   the share of the mutual information in the total uncertainty (written by the stage `--levels`).
   The figure source data cover Fig. 1 and 2 and
   Supplementary Fig. 1 to 11. They hold the values of the reported run; only
   `SF09_validation_curves.csv` is the file of version 1.1. The numbers of the two schematics,
   one file in version 1.1, are now `results/08_appendix/figure_5_numbers.csv` and
   `figure_source_data/SF08_deferral_per_350_patients.csv`. `06_report/reliability_bins_natural.csv`
   was removed.
5. **Numbering follows the article.** Three tables and five figures. The calibration and the distributions
   of the measures (Figures 1 and 2 in version 1.1) are now Supplementary Fig. 10 and 11,
   deferral (Figure 3) is Fig. 2, the measures across the three levels (Figure 4) are Fig. 1, and the
   schematic of the deferral per 100 patients (Figure 5) is Fig. 5. Fig. 3 and 4 are new. What
   version 1.1 called Table 4 is now "the values of Fig. 1" (`08_appendix/table_3_cells.md`, file name
   unchanged). The numbers of all figures are set in one place, `FIGURE_NUMBERS` in `config.py`.
6. **One more raw table.** `data/prepare_eicu.py` now also reads `physicalExam` of eICU-CRD.
7. **Comments rewritten.** All headers, comments and docstrings were rewritten in plain English, and some
   printed messages and notes written into the output files were reworded. The computations of the
   version 1.1 scripts are unchanged.
8. **Check without data.** `python checks.py smoke` now runs 40 checks (28 in version 1.1): the
   self-tests of the GCS rule and of the hospital analysis, the drawing of the figures and the
   counts of `deferral_errors.py` on constructed data were added.
9. **Exit code on Windows.** The scripts that use the GPU now end through `common.exit_process`, so that
   the exit code is 0 after a successful run (see "Platform notes").
10. **Two new sections in this README.** "Small numbers of patients" says what was checked before the
    files were shipped, and "What this repository does not compute" lists the parts of the article
    that are missing here.

## What runs without PhysioNet access

MIMIC-IV and eICU-CRD need credentialed access on PhysioNet. Without it, these parts still run:

| Command | What it does | Run time |
|---|---|---|
| `python checks.py smoke` | every stage of the pipeline on small synthetic data, including the GCS rule, the hospital analysis and the errors among the deferred patients; prints `PASS` per check (40 checks); exit code 0 if all pass | about 15 s |
| `python figures.py` | draws Fig. 2d-f, Fig. 3, Fig. 4 and Supplementary Fig. 12 from the shipped tables in `results/09_hospitals/` into `rerun_natural/07_abbildungen/` (or `--out FOLDER`) | a few seconds |
| `python data/prepare_eicu.py --self-test` | the per-hour rules and the GCS rule on constructed stays | seconds |
| `python hospitals.py --self-test` | selection of hospitals, bootstrap, deferral curve, errors by class and positions on constructed data | seconds |

All summary tables in `results/` and the plotted values in `figure_source_data/` can be read without
any access. Training, the data stage and the stages that read patient-level files
need the raw tables.

## Unzip, install, run one command

The repository contains the 17 Python files (11 at the top level, 4 in `data/`,
2 in `models/`), this README, `results/` and `figure_source_data/`. They belong together in
one folder; do not move single files out of it.

1. Make an empty project folder, for example `uq-study/`, and put the repository into it. You get
   `uq-study/uncertainty-icu-transfer/` with the files above. Everything the code produces (the two
   tensors, `rerun_natural/` with all outputs) is written next to that folder, into `uq-study/`,
   unless you set `UQ_ROOT` to another working directory. Run every command below from inside
   `uncertainty-icu-transfer/`.
2. Get credentialed access to [MIMIC-IV v3.1](https://physionet.org/content/mimiciv/3.1/) and
   [eICU-CRD v2.0](https://physionet.org/content/eicu-crd/2.0/) on PhysioNet and download the
   compressed CSV tables (MIMIC-IV: `icu/icustays`, `icu/chartevents`, `hosp/admissions`,
   `hosp/patients`, `hosp/omr`; eICU-CRD: `patient`, `vitalPeriodic`, `vitalAperiodic`,
   `nurseCharting`, `lab`, `physicalExam`).
3. Install Python 3.11 and the packages in the versions that produced `results/` (the plain PyPI
   wheel of `torch` is CPU-only; install the CUDA build matching your driver first, the build used
   here was cu128):

   ```
   pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
   pip install numpy==2.3.1 pandas==2.3.1 scipy==1.17.1 scikit-learn==1.9.0 optuna==4.9.0 matplotlib==3.10.9
   ```

   Training, the prediction caches and the Monte Carlo passes use the GPU; everything else runs on
   a CPU.

4. Tell the code where the raw tables are (defaults: `uq-study/physionet/mimiciv/3.1` and
   `uq-study/physionet/eicu-crd/2.0`, i.e. below the working directory):

   ```
   set MIMIC_DIR=<folder>\mimiciv\3.1        (PowerShell: $env:MIMIC_DIR = "<folder>\mimiciv\3.1")
   set EICU_DIR=<folder>\eicu-crd\2.0        (Linux, macOS: export EICU_DIR=<folder>/eicu-crd/2.0)
   ```

5. Check the installation without any data:

   ```
   python checks.py smoke
   ```

6. Run everything in the correct order with one command:

   ```
   python run_pipeline.py --data --all
   ```

   `--data` builds `dataset.npz` and `eicu_dataset_harmonized.npz` from the raw tables, the map from
   stays to patients, the fixed split and Tables 1 and 2. `--all` checks the inputs, trains the ten
   seeds of the three model families with the shipped hyperparameters
   (`results/02_suchen/beste_hp_*.json` are picked up automatically; delete them to repeat the Optuna
   search, hours per family), writes the prediction caches and the uncertainty signals, runs the Monte
   Carlo passes, evaluates performance and the three levels, runs the deep ensembles, writes Table 3
   and the values of Fig. 1, counts the false alarms and missed deaths among the deferred patients
   (numbers of Fig. 5), analyses the single hospitals and draws
   Fig. 2d-f, Fig. 3, Fig. 4 and Supplementary Fig. 12.
   Every output that already exists is kept, so the command can be interrupted and restarted.

7. Compare your run with the shipped results (CSV cell by cell, Markdown line by line):

   ```
   python checks.py compare --tolerance 1e-4
   ```

   Without `--tolerance` the check asks for identical values. A new run does not reach that, for the
   reason given in "Shipped results and the numbers of the article".

Run time on the authors' machine (Windows 11, NVIDIA RTX 3060), measured for this version:
- eICU-CRD tensor from the raw tables (`data/prepare_eicu.py`, CPU): 12 min, of which 9 min for the GCS from all sources
- map from stays to patients, Tables 1 and 2 (CPU): 7 s
- prediction caches of the 30 models (GPU): 2 min
- uncertainty signals (CPU): 5 min
- Monte Carlo passes (GPU): 28 min
- evaluation, deep ensembles, Table 3 and the values of Fig. 1: 2 min
- errors among the deferred patients (`deferral_errors.py`, CPU): 5 s
- single hospitals (`hospitals.py`, CPU): 3 min
- figures (`figures.py`): 6 s
- all stages after the tensors together: 40 min
The MIMIC-IV tensor and the training of the 30 models were not repeated for this version, because
their inputs did not change; version 1.1 measured about 40 min for the training (GPU).

## The Glasgow Coma Scale in eICU-CRD

The GCS is one of the 13 input variables. eICU-CRD charts it in five places, and
`data/prepare_eicu.py` reads all of them. For each hour of a stay, the first source in this order that
has a value is taken:

| Order | Table | What is charted | Label in the table |
|---:|---|---|---|
| 1 | `nurseCharting` | total score | `Scores | Glasgow coma score | GCS Total` |
| 2 | `nurseCharting` | total score | `Other Vital Signs and Infusions | Score (Glasgow Coma Scale) | Value` |
| 3 | `nurseCharting` | eye, verbal and motor scores | `Other Vital Signs and Infusions | Best Eye Response | Value`<br>`Other Vital Signs and Infusions | Best Motor Response | Value`<br>`Other Vital Signs and Infusions | Best Verbal Response | Value`<br>`Other Vital Signs and Infusions | Eye Opening | Value`<br>`Other Vital Signs and Infusions | Motor Response | Value`<br>`Other Vital Signs and Infusions | Verbal Response | Value`<br>`Scores | Glasgow coma score | Eyes`<br>`Scores | Glasgow coma score | Motor`<br>`Scores | Glasgow coma score | Verbal` |
| 4 | `physicalExam` | total score | `notes/Progress Notes/Physical Exam/Physical Exam/Neurologic/GCS` |
| 5 | `physicalExam` | eye, verbal and motor scores | `notes/Progress Notes/Physical Exam/Physical Exam/Neurologic/GCS/Eyes Score`<br>`notes/Progress Notes/Physical Exam/Physical Exam/Neurologic/GCS/Motor Score`<br>`notes/Progress Notes/Physical Exam/Physical Exam/Neurologic/GCS/Verbal Score` |

Rules:

- A later source only fills hours that have no value yet. A value of source 1 is never changed.
- Sources 2 and 4 chart a total score. They are treated like every other variable: mean of the values
  within the hour, plausibility limits on the hourly mean.
- Sources 3 and 5 chart the eye, verbal and motor scores, as MIMIC-IV does. For them the routine of
  the MIMIC-IV extraction for one stay builds the total (`data/mimic_dataset.py`), and an hour counts as
  measured only if all three scores were charted in it.
- A charted value is read as a plain number (`4`), as a number followed by an arrow and a description
  (`4-->(E4) spontaneous`), or as one of the descriptions in the table below. A value outside the range
  of its score is dropped (total 3 to 15, eye 1 to 4, verbal 1 to 5, motor 1 to 6).
- After the five sources are combined, missing hours are filled as for every other variable (last
  value carried forward, then first value carried backward, then the default value).

Descriptions that are read as a score (constant `GCS_PART_TEXT`):

| Score | Description | Value |
|---|---|---:|
| verbal | Clearly unresponsive | 1 |
| verbal | Incomprehensible sounds | 2 |
| verbal | Inappropriate words | 3 |
| verbal | Confused | 4 |
| verbal | Oriented | 5 |
| verbal | Orientation/ability to communicate questionable | 5 |
| verbal | Clearly oriented/can indicate needs | 5 |
| motor | Flaccid | 1 |
| motor | Abnormal extension | 2 |
| motor | Abnormal flexion | 3 |
| motor | Withdraws | 4 |
| motor | Localizes to noxious stimuli | 5 |
| motor | Obeys simple commands | 6 |

Hours filled by each source in the reported run (`eicu_dataset_harmonized.manifest.json` of a run;
also in `results/08_appendix/harmonization/harmonization_report.md`):

| Order | Source | Hours filled | Stays with such hours |
|---:|---|---:|---:|
| 1 | total score charted by nurses (first source) (`nurseCharting`) | 653,736 | 49,728 |
| 2 | second total score charted by nurses (`nurseCharting`) | 41,022 | 3,020 |
| 3 | component scores charted by nurses (`nurseCharting`) | 9,408 | 934 |
| 4 | total score of the physical examination (`physicalExam`) | 5,614 | 4,913 |
| 5 | component scores of the physical examination (`physicalExam`) | 37,137 | 34,491 |

Measured hours: 653,736 with the first source alone, 746,917 with all sources. Stays without any
GCS value: 25.7 % with the first source alone, 3.1 % with all sources.

## Single hospitals

`hospitals.py` reads the hospital of each stay from the `patient` table of eICU-CRD and analyses every
hospital that has at least 500 stays and at least 30 deaths in the cohort
(41 hospitals in the reported run, with 40,765 of the 66,934 stays).

- **Names.** Hospitals with at least 500 stays are named K01, K02, ... in the order of their
  number of stays. Hospital identifiers, the number of stays and the number of deaths of a hospital are
  never written to a file. Most rates per hospital are written unrounded, and the number of stays and
  the number of deaths of a hospital can be worked out from them (see "Small numbers of patients").
- **AUROC per hospital.** AUROC for in-hospital mortality per trained model; the tables give the mean
  over the ten seeds with the lowest and highest seed value, and the difference to the AUROC of the
  internal test set of the same model. The 95 % interval comes from 1,000 bootstrap samples of
  the stays of the hospital; in each sample the AUROC is the mean over the ten seeds.
- **Cohort separation.** Probability that a patient of the hospital has a higher value of the
  uncertainty measure than a patient of the internal test set, for the predictive entropy of the single
  model and for the representation density.
- **Deferral.** Patients are sorted by the predictive entropy of the single model; the tables give the
  misclassification rate among the patients that remain when the most uncertain share is deferred, from
  0 % to 98 % deferred.
- **Errors by class** (GRU). At the classification threshold: the survivors with a false alarm as a
  share of all survivors of the hospital, the missed deaths as a share of all its non-survivors, and the
  misclassified patients as a share of all its patients. Each is given without deferral and after the
  20 % of the hospital's patients with the highest predictive entropy are deferred; after deferral
  only the errors among the remaining patients are counted, and the denominators stay the same. The rates
  are means over the ten seeds, written in whole percent; the correlations use the unrounded values.
- **Position in the representation** (GRU, last layer before the output). Along the decision direction
  w (the direction of the output-layer weights): the shift of the hospital's mean against the internal
  test set, and the distance between the means of non-survivors and survivors. Orthogonal to w: the
  shift of the hospital's mean, measured along the direction in which that hospital is displaced. All in
  pooled within-class standard deviations of the training data.
- **Common vertical axis** (Fig. 3; GRU, seed 42). To show all hospitals on the same two axes, the part
  along w is removed from the representations of all eICU-CRD stays, and the first principal axis of what
  remains is the vertical axis of every panel. Its sign is chosen so that eICU-CRD as a whole does not lie
  below the internal test set; origin and unit come from the training data. The shift of a hospital along
  this axis can be smaller than its shift along its own direction, or negative. The directions themselves
  (w, the common axis, the axis of each hospital) are never written to a file.
- **Spearman correlations** across the hospitals, with 95 % percentile intervals from
  1,000 bootstrap samples of hospitals.

Tables written to `09_hospitals/` (shipped in `results/09_hospitals/`):

| File | Content |
|---|---|
| `hospital_selection.csv` | number of hospitals and stays in the cohort, with enough stays, and analysed |
| `hospital_metrics.csv` | per architecture and hospital: AUROC with interval, difference to the internal test set, cohort separation, misclassification rate with and without deferral of 20 % |
| `hospital_deferral.csv` | deferral curves per architecture and hospital, and the median over hospitals (Fig. 2d-f) |
| `hospital_errors_by_class.csv` | GRU, per hospital: false alarms as a share of the survivors, missed deaths as a share of the non-survivors, misclassified patients as a share of all patients, without deferral and with 20 % deferred (Fig. 4c and Fig. 4d) |
| `hospital_errors_summary.csv` | GRU, across the hospitals: median share of the false alarms among all errors, median share of the false alarms and of the missed deaths that deferral removes, number of hospitals in which deferral removes a larger share of the false alarms than of the missed deaths, number of hospitals in which the share of patients with an alarm is above the deferred share |
| `hospital_positions.csv` | shifts and class distance per hospital and seed, with mean, minimum and maximum over the seeds (Fig. 4 and Supplementary Fig. 12); the shift of seed 42 orthogonal to w is the "own axis" value in Fig. 3 |
| `hospital_class_positions.csv` | Fig. 3: means and covariances of survivors and non-survivors per hospital (`mean_x`, `var_x` along w; `mean_y`, `var_y` along the common vertical axis), the decision threshold, and the shift of the hospital's mean along the common axis (`shift_on_common_axis`, the "y-axis" value in the figure) |
| `hospital_common_axis.csv` | share of the variance orthogonal to w, over all eICU-CRD stays, that lies along the common vertical axis (`variance_share`), with the seed and the number of dimensions |
| `hospital_correlations.csv` | Spearman correlations with intervals and the range over the seeds (Fig. 4 and Supplementary Fig. 12; the panel is in the column `shown_in`, `not drawn` if no figure shows the correlation) |

The rows `eICU_all` and `MIMIC_internal_test` hold the same quantities for the whole external cohort
and for the internal test set.

## Where the tables and figures of the article come from

| Article | Script and stage | File of a run (below `rerun_natural/`) | In this repository |
|---|---|---|---|
| Table 1, Table 2 | `data/cohort_tables.py` (`--data`) | `08_appendix/table_1_cohort_flow.md`, `table_1_demographics.md`; `06_report/kohorten_kaskade.csv` | `results/` |
| Table 3 | `evaluation.py`, `ensembles.py` (`--evaluate`, `--ensembles`, `--performance`, `--tables`) | `08_appendix/table_3.md` (from `06_report/leistung_natural.csv`, `auprc_natural.csv`, `kalibrierung_kennzahlen.csv`, `08_appendix/table_2_ensemble_rows.csv`) | `results/` |
| Fig. 1 (measures across the three levels) | `evaluation.py` (`--tables`) | `08_appendix/table_3_cells.md` (from `05_signale/ddu_seeds_natural.csv`, `mc_seeds_natural.csv`, `06_report/mc_mi_seeds_natural.csv`, `mi_ensemble_natural.csv`, `ebene3_natural.csv`, `ebene3_e14.csv`) | `results/`; plotted values in `figure_source_data/Figure_1_levels.csv`; not drawn |
| Fig. 2a-c (deferral, eICU-CRD as a whole) | `evaluation.py` (`--evaluate`, `--levels`) | excess areas and risk at 80 % coverage: `06_report/ebene3_natural.csv`, `ebene3_e14.csv` | `results/`; plotted values in `figure_source_data/Figure_2_deferral.csv`; not drawn |
| Fig. 2d-f (deferral, single hospitals) | `hospitals.py`, `figures.py` (`--hospitals`, `--figures`) | `09_hospitals/hospital_deferral.csv`; `07_abbildungen/Figure_2def_deferral_hospitals.png` | `results/09_hospitals/`; drawn by `figures.py` |
| Fig. 3 (the hospitals in the representation of the model) | `hospitals.py`, `figures.py` | `09_hospitals/hospital_class_positions.csv`, `hospital_metrics.csv`, `hospital_positions.csv`; `07_abbildungen/Figure_3_class_positions.png` | `results/09_hospitals/`; drawn by `figures.py` |
| Fig. 4 (uncertainty, shift and errors by class across the hospitals) | `hospitals.py`, `figures.py` | `09_hospitals/hospital_metrics.csv`, `hospital_positions.csv`, `hospital_errors_by_class.csv`, `hospital_correlations.csv`; `07_abbildungen/Figure_4_hospitals.png` | `results/09_hospitals/`; drawn by `figures.py` |
| Fig. 5 (schematic: deferral per 100 patients) | `deferral_errors.py` (`--deferral-errors`) | `08_appendix/figure_5_numbers.csv` (from `08_appendix/entropie_dezile.csv`, `fehlerarten_deferral.csv`) | `results/`; the schematic itself is not drawn |
| Text: false alarms and missed deaths among the deferred patients (Abstract, Results, Discussion) | `deferral_errors.py` (`--deferral-errors`) | `08_appendix/fehlerarten_deferral.csv`, `entropie_dezile.csv` | `results/` |
| Text: single hospitals | `hospitals.py` | `09_hospitals/hospital_selection.csv`, `hospital_metrics.csv`, `hospital_correlations.csv`, `hospital_common_axis.csv`, `hospital_class_positions.csv`, `hospital_errors_summary.csv` | `results/09_hospitals/` |
| Text: share of the mutual information in the total uncertainty | `evaluation.py` (`--levels`) | `06_report/mc_mi_share_natural.csv` | `results/` |
| Text: cohort separation and error detection (every measure, seed and threshold) | `uncertainty.py`, `mc_dropout.py`, `ensembles.py` | `05_signale/ddu_seeds_natural.csv`, `mc_seeds_natural.csv`, `06_report/mc_mi_seeds_natural.csv`, `mi_ensemble_natural.csv` | `results/` |
| Text: selective prediction | `evaluation.py` | `06_report/ebene3_natural.csv`, `ebene3_e14.csv` | `results/` |
| Supplementary Fig. 1 to 9 | not computed as figures by this code | — | plotted values in `figure_source_data/`, files `SF01_prediction_distribution.csv` to `SF09_validation_curves.csv`; not drawn |
| Supplementary Fig. 10 (calibration) | `evaluation.py` (`--performance`) | `06_report/kalibrierung_kennzahlen.csv`, `kalibrierung_dezile.csv` | `results/`; plotted values in `figure_source_data/SF10_calibration.csv`; not drawn |
| Supplementary Fig. 11 (distributions of the measures) | `uncertainty.py`, `mc_dropout.py` (`--signals`, `--mc`) | cohort separation in the boxes: `05_signale/ddu_seeds_natural.csv`, `06_report/mc_mi_seeds_natural.csv` | `results/`; plotted values in `figure_source_data/SF11_signal_distributions.csv`; not drawn |
| Supplementary Fig. 12 (change in discrimination against the position of the hospitals) | `hospitals.py`, `figures.py` | `09_hospitals/hospital_metrics.csv`, `hospital_positions.csv`, `hospital_correlations.csv`; `07_abbildungen/SF12_loss_of_discrimination.png` | `results/09_hospitals/`; drawn by `figures.py` |

`figures.py` draws its four figures from the tables alone. Fig. 3 has the layout of the article; the other
three can differ from the article in layout.

## Shipped results and the numbers of the article

`results/` holds the summary tables behind the tables and figures of the article (37 files):

- 19 files are tables of the run that the article reports. Where such a table also holds other
  model families, only the rows of the three model families of this repository are kept; no value was
  changed.
- `08_appendix/table_3.csv` is the article's Table 3 as it was prepared for the article.
- `08_appendix/figure_5_numbers.csv` holds the numbers of Fig. 5. It was written by `deferral_errors.py`
  from the stored predictions of the reported run.
- `06_report/mc_mi_share_natural.csv` was written by `evaluation.py` from the stored Monte Carlo passes of
  the reported run.
- The nine tables in `09_hospitals/` were written by `hospitals.py` from the stored predictions of the
  reported run. The tables and rows that version 2.0 already had equal the tables of the article's
  hospital analysis within 3e-15; the class positions and the variance share of the common axis equal
  the values behind Fig. 3 in the article within 3e-15. The rates in `hospital_errors_by_class.csv` equal
  the values plotted in panels c and d of Fig. 4 of the article in all 246 cells.
- 6 files were written by a run of this code, because the reported run has them only in
  another form: the cohort tables (`06_report/kohorten_kaskade.csv`, `08_appendix/table_1_*`),
  `08_appendix/table_3.md` and the harmonization report. The counts of the cohort tables equal those of
  version 1.1, and `table_3.md` equals `table_3.csv` cell by cell.

**Numbers printed in the article.** All numbers that this repository computes agree with the article;
14 numbers from the sensitivity analyses are not computed by this repository (see "What this
repository does not compute"). The comparison covers the main text, Tables 1 to 3 and the schematic
Fig. 5: 436 numbers, including settings in the code, agree after rounding. References, definitions,
counting words and numbers quoted from other studies were not compared.

**A new run of this code compared with `results/`.** On the authors' machine the eICU-CRD tensor was
built from the raw tables, the predictions of the 30 trained models were computed anew, and every later
stage ran on them. The MIMIC-IV tensor, the split and the trained models are those of the article. The
eICU-CRD tensor is identical in every cell with the tensor of the reported run. Cell by cell:

| Tables | Files | Numeric cells | Cells that differ | Differ by at most |
|---|---:|---:|---:|---:|
| summary tables of the models and cohorts (`02_suchen` to `08_appendix`) | 25 | 19,149 | 30 | 0.00002 |
| errors among the deferred patients (the three tables of `deferral_errors.py`) | 3 | 234 | 94 | 2e-8 |
| single hospitals (`09_hospitals`) | 9 | 80,021 | 769 | 0.000007 |

No text cell differs. `python checks.py compare --tolerance 1e-4` therefore passes for this run, and
`python checks.py compare` without a tolerance does not.

**Where the differences come from.** The reported run kept the stored predictions of the external
patients whose model input did not change with the new GCS rule. It predicted only the 16,955
patients with a changed input again, in a pass of their own. A pass usually ends with one batch that
is shorter than the others, and on the GPU a stay in a shorter batch does not get exactly the value that
it gets in a full batch. Tested for one model (GRU, seed 42): the 16,817 of these stays that lay in a
full batch in both passes got identical predictions; among the 138 stays that lay in the shorter
last batch of one of the two passes, the predictions differed by up to 0.00003. For the stays with
an unchanged input, the stored predictions and those of the new run are identical.

With the stored predictions of the reported run as input, the stages of this code reproduce its tables
without a differing cell: `uncertainty.py` (10,260 numeric cells) and `deferral_errors.py`
(234); for `hospitals.py` see the list above. `mc_dropout.py` and the
stages after it could not be run on the stored predictions, because `mc_dropout.py` first checks that
a new pass reproduces them within 0.00001 and stops otherwise; their tables were compared with the new
run only.

`figure_source_data/` holds the plotted values of the article's figures.

## Small numbers of patients

No file of this repository states a number of patients between 1 and 9; such a number would be written
as `<10`. This was checked for every column and row that counts patients (stays, patients, deaths,
patients removed in a step of the cohort selection), for the rows with counts in the Markdown tables,
and for the numbers of patients printed at the points of a figure (the rows with `element` =
`text_data` in `figure_source_data/`).

The check covers stated numbers only. It does not cover numbers that follow from a stated rate and the
size of its group. Two examples from `results/`:

| File | What can be worked out | Smallest group | Smallest result |
|---|---|---:|---:|
| `06_report/kalibrierung_dezile.csv` | deaths in a tenth of a cohort (patients sorted by predicted risk): observed mortality of the tenth × patients in the tenth | 730 patients | 1.1 |
| `08_appendix/fehlerarten_deferral.csv` | missed deaths among the deferred patients: share of the missed deaths that is among the deferred patients × number of missed deaths | 2,690 missed deaths | 0.0925 |

Such results are means over the ten trained models of an architecture, so they can be fractions of a
patient. The same kind of calculation is possible wherever a file gives a rate for a small group:

- the deferral curves of single hospitals at high shares of deferred patients
  (`09_hospitals/hospital_deferral.csv` and panels d-f of `figure_source_data/Figure_2_deferral.csv`).
  This needs the number of stays of the hospital. No file states it, but a rate averaged over the ten
  models is a whole number divided by ten times the number of stays, so the number of stays can be
  worked out from the unrounded rates in `09_hospitals/hospital_metrics.csv`;
- the errors by class of single hospitals (`09_hospitals/hospital_errors_by_class.csv`): a rate × the
  number of survivors or of non-survivors of the hospital. The rates are in whole percent, so the result
  is approximate. No file states the two numbers, but with the number of stays they can be worked out
  for 40 of the 41 hospitals: the AUROC of one model is a whole number divided by twice their
  product, and `09_hospitals/hospital_metrics.csv` gives the lowest and the highest AUROC of the ten
  models unrounded;
- in `figure_source_data/`: the histograms (`SF11_signal_distributions.csv`,
  `SF01_prediction_distribution.csv`), the calibration points (`SF10_calibration.csv`,
  `SF05_calibration_equal_width.csv`) and the risk-coverage curves at low coverage
  (`SF06_risk_coverage.csv`).

Fig. 5 and Supplementary Fig. 8 give numbers per 100 and per 350 patients; these are rounded rates, not
counts of patients.

## What this repository does not compute

The repository reproduces the main results of the article. These parts of the article are not
produced by it:

- **Sensitivity analyses.** Not computed: the variants of the GRU and the LSTM with a constrained
  representation (four further model families, 40 of the 70 trained models of the article), the relative
  Mahalanobis distance, the external cohort restricted to the stays that satisfy the MIMIC-IV admission
  criterion, the epoch of the lowest validation loss and the evaluation at that epoch. Where the main
  text speaks of seven model configurations, this repository has the three without a constraint. Computed
  for these three: the further definitions of the representation density (shared covariance, mixture
  model per class, length-normalised representations, relative density score), the density fitted on a
  class-balanced subset of the training data, and the classification threshold 0.5. Their rows are in
  `results/05_signale/ddu_seeds_natural.csv` (columns `signal`, `kovarianz`, `fit_menge`, `schwelle`)
  and, for the Monte Carlo measures at the threshold 0.5, in
  `results/06_report/mc_mi_seeds_natural.csv`.
- **Figures that are not drawn.** Fig. 1, Fig. 2a-c and Supplementary Fig. 1 to 7 and 9 to 11;
  their plotted values are in `figure_source_data/`. Fig. 5 and Supplementary Fig. 8 are schematics
  that were set by hand from the numbers in `results/08_appendix/figure_5_numbers.csv` and
  `figure_source_data/SF08_deferral_per_350_patients.csv`.
- **The Supplement.** Its tables and notes are not produced. Of its figures, Supplementary Fig. 12 is drawn;
  of the others only the plotted values are shipped.

## The 17 files

| File | Role | Output |
|---|---|---|
| `config.py` | paths (`UQ_ROOT`, `MIMIC_DIR`, `EICU_DIR`), stage folders, seeds 42-51, threshold 0.1288, Monte Carlo constants, model families, constants of the hospital analysis, numbers and file names of the figures (`FIGURE_NUMBERS`), glossary | — |
| `common.py` | data loading (fixed split, eICU-CRD standardised with the MIMIC-IV statistics), model factory, training loop, logging, end of the process | — |
| `run_pipeline.py` | the stages in order; `--data`, `--all` or single stages | everything below `rerun_natural/` |
| `data/feature_mapping.py` | the thirteen variables, item IDs, plausibility limits, default values | — |
| `data/mimic_dataset.py` | MIMIC-IV: cohort, height, 48 × 13 features, patient-level split, standardisation; map from stays to patients; fixed split | `dataset.npz`, `01_split/` |
| `data/prepare_eicu.py` | eICU-CRD with the same per-hour rules as MIMIC-IV, the GCS from all charted sources, checksums and a report on the changed values | `eicu_dataset_harmonized.npz` |
| `data/cohort_tables.py` | cohort selection step by step and baseline characteristics of both databases | Tables 1 and 2 (`08_appendix/table_1_*`) |
| `models/architectures.py` | GRU, LSTM, Transformer; the loss; the Monte Carlo dropout passes of a trained model | — |
| `models/training.py` | Optuna search (30 trials) and the ten seeds per model family | `02_suchen/`, `03_modelle/` |
| `uncertainty.py` | representation density, prediction caches, cohort separation and error detection by density and entropy | `04_vorhersagen/`, `05_signale/` |
| `mc_dropout.py` | 30 Monte Carlo passes of every trained model: logit variance, total uncertainty, aleatoric part, mutual information; cohort separation and error detection | `mc_seeds_natural.csv`, `mc_mi_seeds_natural.csv` |
| `ensembles.py` | deep ensembles of the ten seeds: cohort separation and error detection | `mi_ensemble_natural.csv` |
| `evaluation.py` | AUROC, expected calibration error, temperature, calibration slope, AUPRC, ensemble performance, selective prediction, share of the mutual information in the total uncertainty, Table 3 and the values of Fig. 1 | `06_report/*.csv`, `08_appendix/table_3*.md` |
| `deferral_errors.py` | deferral of the 20 % most uncertain external patients: false alarms and missed deaths among the deferred and the remaining patients, misclassifications per tenth of patients sorted by predictive entropy, numbers of Fig. 5 | `08_appendix/fehlerarten_deferral.csv`, `entropie_dezile.csv`, `figure_5_numbers.csv` |
| `hospitals.py` | single eICU-CRD hospitals: selection, AUROC with bootstrap interval, cohort separation, deferral, errors by class, position in the representation, Spearman correlations | `09_hospitals/*.csv` |
| `figures.py` | draws Fig. 2d-f, Fig. 3, Fig. 4 and Supplementary Fig. 12 from the hospital tables | `07_abbildungen/Figure_*.png`, `SF*.png`, `.pdf` |
| `checks.py` | check on synthetic data; comparison of a run with `results/` | — |

Every file starts with a header that says what the file is for, what it reads and writes, which checks
it runs and how it is started. Most identifiers, column names and output file names of the scripts that
were already part of version 1.1 are German; the glossary below translates them. `hospitals.py` and
`figures.py` use English names, except three functions of `hospitals.py` that were taken over unchanged
from the analysis behind Fig. 4c and Fig. 4d (`fehler_je_klasse`, `klassen_groessen`, `runde_raten`; see the
glossary). `deferral_errors.py` keeps the German column names of the two tables that the article's run
wrote.

## Monte Carlo dropout

The Monte Carlo dropout measures come from the trained models themselves (`mc_dropout.py`): every
dropout layer that was active in training is switched on at prediction time (the input, inter-layer
and output dropout of the recurrent models; every dropout of the Transformer). The model is run 30
times per patient and cohort, with masks drawn after `torch.manual_seed(42)` per cohort. The measures
are formed on the probability scale exactly as for the deep ensembles: the predictive entropy of the
mean probability (total uncertainty), the mean entropy of the passes (aleatoric part), their
difference (mutual information), and the variance of the 30 logits per patient (logit variance,
`mc_epistemisch`). Error detection and selective prediction score these measures against the errors of
the same model. No model is retrained for this. The stage runs after the signals and before the
evaluation, because the evaluation reads the logit variance that this stage adds to the scores files.

## Figure source data

`figure_source_data/` holds the values that are drawn in Fig. 1 and 2 and in
Supplementary Fig. 1 to 11 of the article: curve points, markers, error bars, shaded bands, annotations and the labels of
categorical axes, one row per plotted point (columns described in `figure_source_data/README.md`).
Figures that summarise patient-level data (distributions, calibration curves, deferral curves) are
represented by the summary that is drawn, never by patient-level values. The values of
Fig. 3 and 4 and Supplementary Fig. 12 are the tables in `results/09_hospitals/`, and the numbers of the schematic
Fig. 5 are in `results/08_appendix/figure_5_numbers.csv`. All files hold the values of the reported run,
except `SF09_validation_curves.csv`, which is unchanged from version 1.1.

## Glossary

`familie` model family · `arch` architecture · `seed` training seed · `domaene` cohort (`in_domain` =
MIMIC-IV test set, `transfer` = eICU-CRD) · `ebene1_ood` level 1, cohort separation · `ebene2_fehler`
level 2, error detection · `ebene3` level 3, selective prediction · `schwelle` classification threshold ·
`wert` value · `signal` uncertainty measure · `softmax_entropie` predictive entropy · `dichte`
representation density · `mc_epistemisch` logit variance across the Monte Carlo dropout passes ·
`mi_gesamt` / `mi_aleatorisch` / `mi_epistemisch` total uncertainty / aleatoric part / mutual
information (Monte Carlo passes in `mc_mi_seeds_natural.csv`, deep ensembles in
`mi_ensemble_natural.csv`) · `mi_mittel` / `gesamt_mittel` / `mi_anteil` mean mutual information / mean
total uncertainty / their ratio (`mc_mi_share_natural.csv`) · `variante` = `mittel` the decomposition on the probability scale (the only
variant) · `fit_menge` set on which the density is fitted · `kovarianz` covariance (per class or `tied`)
· `steigung` calibration slope · `achsenabschnitt` intercept · `ece` expected calibration error ·
`temperatur` temperature · `aurc` area under the risk-coverage curve · `eaurc` excess area ·
`risiko80` misclassification rate at 80 % coverage (20 % deferred) · `praevalenz` prevalence ·
`leistung` performance · `vorhersagen` predictions · `suchen` search · `modelle` models · `beste_hp`
best hyperparameters · `kohorten_kaskade` cohort selection step by step · `schritt` step · `entfernt`
removed · `teil` part of the split (`train` / `val`) · `ihm` in-hospital mortality · `det` deterministic
model (suffix of the family and cache file names; the only variant) · `T1` Transformer.

In `08_appendix/fehlerarten_deferral.csv` (one row per architecture, means over the ten seeds, external
cohort, 20 % deferred by the predictive entropy of the single model): `fehlerrate` misclassification
rate of all patients · `risiko_akzeptiert` misclassification rate among the patients that remain ·
`anteil_fn_an_fehlern` share of missed deaths among all misclassifications · `fp_erfasst` share of the
false alarms that are among the deferred patients · `fn_erfasst` share of the missed deaths that are
among the deferred patients · `fn_anteil_verbleibend` share of missed deaths among the remaining
misclassifications · `p_median_fn` median predicted risk of the missed deaths · `fn_unter_5` share of
the missed deaths with a predicted risk below 5 %. In `08_appendix/entropie_dezile.csv` (one row per
architecture and tenth of patients): `gruppe` tenth of the external patients sorted by predictive
entropy (1 = highest) · `entropie_mittel` / `entropie_min` / `entropie_max` mean, lowest and highest
entropy in the tenth · `p_mittel` mean predicted risk · `fehlerrate` misclassification rate in the
tenth · `anteil_fehler` share of all misclassifications that fall in the tenth.

In `results/09_hospitals/`: `unit` a hospital (K01, ...), `eICU_all` (the whole external cohort),
`MIMIC_internal_test` or `hospitals_median` · `w` the decision direction. In `hospitals.py`:
`fehler_je_klasse` errors by class · `klassen_groessen` quantities by class · `runde_raten` round the
rates · `KL_STELLEN` decimals of a rate · `klasse` class · `n_ueb` / `n_ver` number of survivors /
non-survivors · `n_rest` number of remaining stays · `rate_fp` / `rate_fn` false alarms / missed deaths
as a share of the remaining stays.

## Platform notes

- Every training run seeds Python, NumPy and PyTorch and sets cuDNN to its deterministic mode. On
  the authors' machine, retraining reproduced the checkpoints bit for bit (tested for version 1.1;
  the training code is unchanged). Other GPUs or library versions can differ in the last bits, and `checks.py compare --tolerance 1e-4` then judges the
  summary tables within that tolerance (the tables keep five decimals, and a value near a rounding
  step can move by one unit of the last decimal).
- On the authors' machine a second run of the prediction caches and the uncertainty signals reproduced
  `ddu_seeds_natural.csv` cell by cell. The predictions do depend on how the stays are grouped into
  batches (see "Shipped results and the numbers of the article"), so always predict a cohort in one
  pass, as `uncertainty.py` does.
- The Monte Carlo passes draw their dropout masks from torch's global random number generator,
  seeded immediately before the passes of each cohort, so a second run on the same machine repeats
  the passes (the check on synthetic data tests this).
- Checkpoints are never overwritten; a completed search is kept; every stage resumes from
  existing files. Checkpoints are loaded with `torch.load(..., weights_only=False)` (plain
  dictionaries with the state_dict, the hyperparameters and the validation history).
- Exit code on Windows. A Python process that ran a GRU or LSTM on the GPU in training mode with
  dropout ended with exit code `0xC0000409` on the authors' machine (Windows 11, torch 2.11.0+cu128),
  after all outputs were written: the C runtime aborts while the libraries are unloaded at the end of
  the process. A GRU or LSTM without dropout, in evaluation mode or on the CPU did not show this, nor did
  the Transformer. `run_pipeline.py`, `checks.py`, `mc_dropout.py` and `models/training.py` therefore
  end through `common.exit_process`: it flushes the output and, on Windows after the GPU was used, ends
  the process directly with the intended exit code. With this, `python checks.py smoke`,
  `python run_pipeline.py --mc` and a training run of one model for one epoch
  (`python models/training.py --seeds GRU_det`) returned 0 (measured), and the checkpoint of
  that run could be read completely. The same training run, ended through `sys.exit` as in version
  1.1, returned `0xC0000409` after it had written its checkpoint. The training of the 30 models
  of the article was not repeated for this version. If you call the stage functions from your own
  script on Windows, end it the same way or rely on the printed result.
- The files that a run writes below `rerun_natural/01_split`, `03_modelle`, `04_vorhersagen` and
  `05_signale/*.npz` and the two tensors are patient-level data or trained models. Keep them on
  the local machine; `.gitignore` excludes them.

## Licence

MIT License. Copyright (c) 2026 Stefan Behling.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute,
sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions: The above copyright notice and this
permission notice shall be included in all copies or substantial portions of the Software. THE
SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

This licence covers the code only. MIMIC-IV and eICU-CRD are available on PhysioNet under their
own data use agreements; no patient-level data are part of this repository. Please cite the article.
