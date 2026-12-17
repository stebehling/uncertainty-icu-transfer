# Source data of the figures

The values that are drawn in the figures of the article that the code of this repository does not
draw: Fig. 1 and Fig. 2a-c of the main text and Supplementary Fig. 1 to 11. They were recorded
while the figures of the article were drawn from the results of the reported run, so every graph can be
re-plotted from them. Fig. 2d-f, Fig. 3 and Fig. 4 are drawn by `figures.py` from the tables in
`results/09_hospitals/`; the curves of Fig. 2d-f are also in `Figure_2_deferral.csv`.
Fig. 5 and Supplementary Fig. 8 are schematics that were set by hand; the
numbers of Fig. 5 are computed by `deferral_errors.py` and shipped in
`results/08_appendix/figure_5_numbers.csv`, and the numbers that only Supplementary Fig. 8 shows are in
`SF08_deferral_per_350_patients.csv`.

The numbers in the file names are the numbers of the figures in the article (`FIGURE_NUMBERS` in
`config.py`); `SF` stands for a figure of the Supplement.

Where a figure summarises patient-level data (distributions, calibration curves, deferral curves), the
CSV holds the summary that is drawn (curve points, bands), never patient-level values: the PhysioNet
data use agreements forbid their redistribution. Single hospitals appear only under the names K01,
K02, ...

## Files

| File | Figure | Rows | Content |
|---|---|---:|---|
| `Figure_1_levels.csv` | Fig. 1 | 189 | nine uncertainty measures on the three levels for the three architectures (logit variance with reversed sign) |
| `Figure_2_deferral.csv` | Fig. 2 | 32,709 | remaining errors against the share of patients deferred: eICU-CRD as a whole (a-c) and single hospitals with their median (d-f) |
| `SF01_prediction_distribution.csv` | Supplementary Fig. 1 | 2,292 | distribution of the predicted probabilities in both cohorts (histogram on the logit scale), with the shares below 0.1 and above 0.5 |
| `SF02_cohort_separation.csv` | Supplementary Fig. 2 | 80 | cohort separation of every uncertainty measure for the three architectures, with intervals |
| `SF03_error_detection.csv` | Supplementary Fig. 3 | 79 | error detection on the external cohort for every uncertainty measure and the three architectures, with intervals |
| `SF04_selective_prediction.csv` | Supplementary Fig. 4 | 70 | selective prediction on the external cohort (excess area under the risk-coverage curve) for every uncertainty measure, with intervals |
| `SF05_calibration_equal_width.csv` | Supplementary Fig. 5 | 132 | calibration in equal-width bins of the predicted probability: observed mortality with its interval and the mean number of patients per bin |
| `SF06_risk_coverage.csv` | Supplementary Fig. 6 | 7,725 | risk-coverage curves on the external cohort: misclassification rate among the accepted patients against the share accepted, with the range over the seeds |
| `SF07_cross_entropy_skill.csv` | Supplementary Fig. 7 | 64 | cross-entropy and its skill over the prevalence baseline in both cohorts, for the model families of the article (including the constrained variants, which this code does not train) |
| `SF08_deferral_per_350_patients.csv` | Supplementary Fig. 8 | 4 | the numbers that only this schematic shows (deferral per 350 patients); the bars and the rows per architecture that it shares with Fig. 5 are in `results/08_appendix/figure_5_numbers.csv` |
| `SF09_validation_curves.csv` | Supplementary Fig. 9 | 2,415 | validation loss per epoch for the model families of the article; file of version 1.1, unchanged |
| `SF10_calibration.csv` | Supplementary Fig. 10 | 4,890 | calibration per architecture and cohort: decile points, logistic recalibration line, flexible curve with its range over seeds |
| `SF11_signal_distributions.csv` | Supplementary Fig. 11 | 4,384 | distributions of predictive entropy, mutual information and representation density in both cohorts, medians, cohort separation |

The files hold the values of the reported run (the Glasgow Coma Scale of eICU-CRD read from all charted
sources), except `SF09_validation_curves.csv`: this is the file of version 1.1, because the validation
curves belong to the training on MIMIC-IV, which did not change.
Supplementary Fig. 2 to 4 also show the relative Mahalanobis distance, and
Supplementary Fig. 7 and 9 the model variants with a constrained representation; this code computes neither (see "What this
repository does not compute" in the main README).

## Columns of all files except `Figure_2_deferral.csv` and `SF08_deferral_per_350_patients.csv`

| Column | Meaning |
|---|---|
| `figure` | figure name (file name without `.csv`) |
| `file_stem` | only in `SF09_validation_curves.csv`: file name under which the figure was saved |
| `panel`, `row`, `col` | index of the panel in the figure and its position in the panel grid |
| `panel_title`, `xlabel`, `ylabel` | panel title and axis labels as drawn |
| `element` | `line` (x, y of a curve), `marker` (a point drawn without a connecting line), `errorbar` (x, y = point; `x_low`/`x_high` or `y_low`/`y_high` = interval), `band` (vertices of a shaded region, in drawing order), `rectangle` (a shaded region from `x_low` to `x_high` and from `y_low` to `y_high`), `text_data` / `text_axes` (an annotation at x, y in data or axes coordinates; the text in `text`), `xtick` / `ytick` (labels of an axis at the tick position) |
| `series` | legend label of the element (empty for helpers such as reference lines) |
| `point` | running number of the point within its plotted element (for bands: `polygon:vertex`); never a patient index |
| `x`, `y` | the plotted coordinates, in data units of the panel |
| `x_low`, `x_high`, `y_low`, `y_high`, `width`, `height` | extents of intervals, bands and rectangles (see `element`) |
| `text` | text of an annotation or tick label |

Notes on single files:

- `Figure_1_levels.csv`, `SF02_cohort_separation.csv`, `SF03_error_detection.csv` and
  `SF04_selective_prediction.csv`: the rows of each panel are the uncertainty measures; their names are
  the `ytick` rows. Labels written with dollar signs are in the notation of the plotting library (for
  example `$U_{\mathrm{total}}$`).
- `SF11_signal_distributions.csv` and `SF01_prediction_distribution.csv`: each curve is a histogram
  with classes of equal width (for the mutual information: of equal width on the logarithmic axis),
  normalised to area 1 and pooled over the ten trained models; x is the class centre. In
  `SF01_prediction_distribution.csv` x is the logit of the predicted probability.
- `SF05_calibration_equal_width.csv`: the `text_data` rows give the number of patients in the bin, as a
  mean over the ten trained models (`5.2k` means 5,200).
- `SF06_risk_coverage.csv`: x is the share of patients accepted, y the misclassification rate among
  them; the bands give the range over the ten trained models (for the deep ensemble: over the ten
  ensembles that leave one model out).

## Columns of `Figure_2_deferral.csv`

| Column | Meaning |
|---|---|
| `figure_row` | 1 = panels a-c (eICU-CRD as a whole), 2 = panels d-f (single hospitals) |
| `panel` | a to f |
| `architecture` | GRU, LSTM or Transformer |
| `unit` | `eICU_all`, a hospital (K01, ...) or `hospitals_median`; empty for helper lines |
| `element` | `line`, `band` (range over the ten seeds) or `vertical_line` (20 % deferred) |
| `curve` | the measure by which patients are deferred; `entropy_single` = predictive entropy of the single model; `oracle` = errors deferred first; `random deferral` |
| `point` | running number of the point within its curve |
| `deferred_share` | share of patients deferred |
| `remaining_errors_share` | errors among the remaining patients as a share of all patients of the cohort (panels a-c) or of the hospital (panels d-f) |

## Columns of `SF08_deferral_per_350_patients.csv` and `results/08_appendix/figure_5_numbers.csv`

`figure`, `element` (bar or text of the schematic), `item` (what the number describes), `value`,
`unit`, `note`. The numbers are means over the trained models; the `note` column says where they are
also means over the three architectures. Numbers per 100 patients (Fig. 5) and per 350 patients
(Supplementary Fig. 8) are rounded rates, not counts of patients. The bars and the rows per
architecture that Supplementary Fig. 8 shares with Fig. 5 are in `figure_5_numbers.csv`.
