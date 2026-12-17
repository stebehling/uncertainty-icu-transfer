"""
prepare_eicu.py: builds the eICU-CRD tensor with the per-hour rules of the MIMIC-IV extraction.

What it is for
    The models are trained on MIMIC-IV and applied unchanged to eICU-CRD, so both cohorts
    must be prepared in the same way. This script extracts 13 variables for each of the first
    48 hours of every eICU-CRD stay and applies the same per-hour rules as the MIMIC-IV
    extraction. It also keeps a second set of rules, the comparison rules, only to write a
    report on how many values each rule changes.
Reads
    EICU_DIR/patient, vitalPeriodic, vitalAperiodic, nurseCharting, lab, physicalExam
        (.csv.gz or .csv; credentialed PhysioNet access; patient-level, local only)
    config.DATASET_MIMIC      MIMIC-IV training data; only 'variablen' (variable names) and
                              'std' (standard deviations) are read
    --legacy-tensor PATH      optional tensor built with the comparison rules; read only for
                              the checks C2 and C3 and as the baseline of the report
Writes
    config.DATASET_EICU       (eicu_dataset_harmonized.npz; patient-level, local only)
    config.EICU_MANIFEST      (checksums, counts)
    config.APPENDIX/harmonization/harmonization_report.md and .json (aggregates only)
Checks
    The labels in parentheses are the ones the script prints.
    The variable order equals MIMIC-IV (C1).
    The cohort is the same as in the comparison tensor: the labels are bit-identical
    (C2; only with --legacy-tensor).
    The comparison rules, as implemented here, reproduce the comparison tensor:
    bit-identical, or within 1e-4 relative (C3; only with --legacy-tensor).
    No value is missing; the masks are binary and shaped like the values (C4).
    Hours before the first measurement carry the first measured value; variables that
    were never measured carry the default in all 48 hours (C5).
    The tensor passes the checks of the training pipeline: shape and prevalence window (C6).
    The Glasgow Coma Scale from all sources: all values lie in 3 to 15 (G1); no hour that
    the first source charted loses its mark or its value (G2, G3); a stay without hours
    from the further sources is unchanged (G4).
    Any failure aborts before the output file is written.
How to run
    python data/prepare_eicu.py --self-test   (seconds, no data needed)
    python data/prepare_eicu.py               (full build; the README gives the run time;
                                               several GB RAM)
    python data/prepare_eicu.py --gcs-first-source-only
                                              (Glasgow Coma Scale from the nurse-charted
                                               total score alone, as in version 1 of this
                                               package)

The rules

For each stay and variable, the MIMIC-IV extraction (data/mimic_dataset.py) does:
  step 2   keep measurements in [admission, admission + 48 h)
  step 3   hour since admission = floor(minutes / 60), 0..47
  step 5   temperature values >= 79 are Fahrenheit -> Celsius          (unit rule)
  step 5b  FiO2 values > 1 are percent -> fraction                     (unit rule)
  step 6   MEAN of all raw values of the variable within the hour,
           pooling every source (item ID) of that variable            (rule R3)
  step 7b  plausibility limits applied TO THE HOURLY MEAN; outside -> missing (rule R2)
  step 8   forward fill, then backward fill along the 48 hours        (rule R1)
  step 10  variables never measured in the window -> default value
The comparison rules differ in three points:
  R2  limits applied to raw values before averaging,
  R3  sources combined by preference (arterial before cuff, vitalPeriodic
      before nurseCharting) instead of by averaging,
  R1  forward fill only; hours before the first measurement get the default.
The comparison rules also leave out the Fahrenheit rule of step 5; the report counts its
effect together with R2.
This script implements both rule sets. In the code, "legacy" marks the comparison rules.
They reproduce the comparison tensor (check C3) and give the baseline for counting the
changed values. "harmonized" marks the MIMIC-IV rules; only this tensor is written to disk.
Everything else (cohort, sources, mappings, limits, defaults, variable order) is the same
under both rule sets. It is imported from data/feature_mapping.py, which the MIMIC-IV
extraction uses too.

The Glasgow Coma Scale (GCS)

eICU-CRD holds the GCS in several places, and all charted sources are used. For each hour
of a stay, the first source in this order that has a value is taken:
  1  nurseCharting   total score      "Scores | Glasgow coma score | GCS Total"
  2  nurseCharting   total score      "Other Vital Signs and Infusions | Score (Glasgow Coma
                                      Scale) | Value"
  3  nurseCharting   eye, verbal and motor scores (nine labels)
  4  physicalExam    total score      path ".../Physical Exam/Neurologic/GCS"
  5  physicalExam    eye, verbal and motor scores (three paths below source 4)
The full labels are in GCS_FIRST_SOURCE and GCS_FURTHER_SOURCES. A further source fills
only hours that have no value yet; a value of source 1 is never changed.
Sources 2 and 4 are treated like every other variable: mean within the hour, limits on the
hourly mean. Sources 3 and 5 chart the three components, as MIMIC-IV does. For them the
MIMIC-IV routine for one stay builds the total, and an hour counts as measured only if all
three components were charted in it.
A charted value is read as a plain number ("4"), as a number followed by an arrow and a
description ("4-->(E4) spontaneous"), or as a description listed in GCS_PART_TEXT
("Confused"). A value outside the range of its score is dropped (total 3 to 15, eye 1 to
4, verbal 1 to 5, motor 1 to 6).
The GCS step runs after the comparison of the two rule sets, so the counts for R1 to R3 in
the report refer to source 1 alone. The option --gcs-first-source-only skips the step.

Measurement masks: 1 = the stay has at least one raw value of the variable in this hour and
the resulting hourly value is within the limits. The models never load the masks; the masks
serve the checks and audit scripts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from data.feature_mapping import (  # noqa: E402
    FINALE_VARIABLEN, GCS_COMPONENTS, GRENZEN, IMPUTE_WERTE, fahrenheit_zu_celsius)
from data.mimic_dataset import extrahiere_einen_stay  # noqa: E402
# German names from feature_mapping.py: FINALE_VARIABLEN = the final variables in model order,
# GRENZEN = plausibility limits, IMPUTE_WERTE = default values per variable,
# fahrenheit_zu_celsius = Fahrenheit to Celsius. GCS_COMPONENTS = the MIMIC-IV item IDs of
# the eye, verbal and motor scores. extrahiere_einen_stay = "extract one stay", the routine
# of the MIMIC-IV extraction that builds the 48 x 13 matrix of one stay.

VERSION = "2.0 / 2026-12-12"
RESULTS = config.APPENDIX / "harmonization"     # folder of the comparison report
WINDOW_HOURS = 48
MIN_LOS_HOURS = 48           # minimum length of the ICU stay
MIN_AGE = 18
FAHRENHEIT_MIN = 79.0        # MIMIC-IV extraction, step 5: temperatures >= 79 are Fahrenheit
CHUNK_ROWS = 2_000_000       # rows per chunk when a large table is read
VARIABLES = list(FINALE_VARIABLEN)
# Relative tolerance of check C3. It is needed only if the pandas version differs from the one
# that built the comparison tensor.
REL_TOL_C3 = 1e-4
# The eICU-CRD loader of the training pipeline accepts only this range of the mortality rate.
PREVALENCE_WINDOW = (0.105, 0.115)

# Raw sources per variable: (table, offset column, value column, row filter).
# The order is the preference order of the comparison rules: under preference pooling the
# first source that has a value wins. Static variables are handled separately.
SOURCES = {
    "heart_rate":        [("vitalPeriodic", "observationoffset", "heartrate", None)],
    "respiratory_rate":  [("vitalPeriodic", "observationoffset", "respiration", None)],
    "bp_systolic":       [("vitalPeriodic", "observationoffset", "systemicsystolic", None),
                          ("vitalAperiodic", "observationoffset", "noninvasivesystolic", None)],
    "bp_diastolic":      [("vitalPeriodic", "observationoffset", "systemicdiastolic", None),
                          ("vitalAperiodic", "observationoffset", "noninvasivediastolic", None)],
    "bp_mean":           [("vitalPeriodic", "observationoffset", "systemicmean", None),
                          ("vitalAperiodic", "observationoffset", "noninvasivemean", None)],
    "oxygen_saturation": [("vitalPeriodic", "observationoffset", "sao2", None)],
    "temperature":       [("vitalPeriodic", "observationoffset", "temperature", None),
                          ("nurseCharting", "nursingchartoffset", "nursingchartvalue",
                           ("nursingchartcelltypevalname", ["Temperature (C)"]))],
    "fio2":              [("lab", "labresultoffset", "labresult", ("labname", ["FiO2"]))],
    "glucose":           [("lab", "labresultoffset", "labresult",
                           ("labname", ["glucose", "bedside glucose"]))],
    "ph":                [("lab", "labresultoffset", "labresult", ("labname", ["pH"]))],
    "gcs_total":         [("nurseCharting", "nursingchartoffset", "nursingchartvalue",
                           ("nursingchartcelltypevalname", ["GCS Total"]))],
}
# Static variables: column of the patient table, one value per stay
STATIC = {"weight": "admissionweight", "height": "admissionheight"}
# Columns that are read from each table
TABLE_COLUMNS = {
    "vitalPeriodic": ["patientunitstayid", "observationoffset", "heartrate", "sao2", "respiration",
                      "temperature", "systemicsystolic", "systemicdiastolic", "systemicmean"],
    "vitalAperiodic": ["patientunitstayid", "observationoffset", "noninvasivesystolic",
                       "noninvasivediastolic", "noninvasivemean"],
    "nurseCharting": ["patientunitstayid", "nursingchartoffset", "nursingchartcelltypevalname",
                      "nursingchartvalue"],
    "lab": ["patientunitstayid", "labresultoffset", "labname", "labresult"],
}
# Column of each table that holds the time since ICU admission in minutes
TABLE_OFFSET = {"vitalPeriodic": "observationoffset", "vitalAperiodic": "observationoffset",
                "nurseCharting": "nursingchartoffset", "lab": "labresultoffset"}

# Glasgow Coma Scale (GCS) from all charted sources. The header explains the rule.
# GCS_PART_LIMITS      valid range of the eye, verbal and motor scores
# GCS_LEADING_NUMBER   matches a value such as "4-->(E4) spontaneous"; the number is kept
# GCS_PART_TEXT        values charted as a description without a number -> score
# GCS_TABLES           per table: column with the minutes since ICU admission, column with
#                      the value, and the columns whose texts form the label of a row
# GCS_FIRST_SOURCE     label of the source that SOURCES["gcs_total"] already reads
# GCS_FURTHER_SOURCES  the further sources in the order in which they are tried:
#                      (name, table, "total" or "components", {label: part of the score})
GCS_PARTS = ("eye", "verbal", "motor")
GCS_PART_LIMITS = {"eye": (1, 4), "verbal": (1, 5), "motor": (1, 6)}
GCS_LEADING_NUMBER = re.compile(r"^\s*(\d+)\s*-->")
GCS_PART_TEXT = {
    "eye": {},
    "verbal": {
        "Clearly unresponsive": 1,
        "Incomprehensible sounds": 2,
        "Inappropriate words": 3,
        "Confused": 4,
        "Oriented": 5,
        "Orientation/ability to communicate questionable": 5,
        "Clearly oriented/can indicate needs": 5,
    },
    "motor": {
        "Flaccid": 1,
        "Abnormal extension": 2,
        "Abnormal flexion": 3,
        "Withdraws": 4,
        "Localizes to noxious stimuli": 5,
        "Obeys simple commands": 6,
    },
}
GCS_TABLES = {
    "nurseCharting": {"offset": "nursingchartoffset", "value": "nursingchartvalue",
                      "label": ["nursingchartcelltypecat", "nursingchartcelltypevallabel", "nursingchartcelltypevalname"]},
    "physicalExam": {"offset": "physicalexamoffset", "value": "physicalexamvalue",
                     "label": ["physicalexampath"]},
}
GCS_FIRST_SOURCE = "Scores | Glasgow coma score | GCS Total"
GCS_FURTHER_SOURCES = [
    ("second total score charted by nurses", "nurseCharting", "total", {
        "Other Vital Signs and Infusions | Score (Glasgow Coma Scale) | Value": "total",
    }),
    ("component scores charted by nurses", "nurseCharting", "components", {
        "Other Vital Signs and Infusions | Best Eye Response | Value": "eye",
        "Other Vital Signs and Infusions | Best Motor Response | Value": "motor",
        "Other Vital Signs and Infusions | Best Verbal Response | Value": "verbal",
        "Other Vital Signs and Infusions | Eye Opening | Value": "eye",
        "Other Vital Signs and Infusions | Motor Response | Value": "motor",
        "Other Vital Signs and Infusions | Verbal Response | Value": "verbal",
        "Scores | Glasgow coma score | Eyes": "eye",
        "Scores | Glasgow coma score | Motor": "motor",
        "Scores | Glasgow coma score | Verbal": "verbal",
    }),
    ("total score of the physical examination", "physicalExam", "total", {
        "notes/Progress Notes/Physical Exam/Physical Exam/Neurologic/GCS": "total",
    }),
    ("component scores of the physical examination", "physicalExam", "components", {
        "notes/Progress Notes/Physical Exam/Physical Exam/Neurologic/GCS/Eyes Score": "eye",
        "notes/Progress Notes/Physical Exam/Physical Exam/Neurologic/GCS/Motor Score": "motor",
        "notes/Progress Notes/Physical Exam/Physical Exam/Neurologic/GCS/Verbal Score": "verbal",
    }),
]
# The MIMIC-IV routine for one stay works with clock times, eICU-CRD gives minutes since
# ICU admission. Every stay is therefore given this admission time; the date has no meaning.
GCS_CLOCK_START = pd.Timestamp("2000-01-01 00:00:00")


# ------------------------------------------------------------------ utilities
def abort(message, code=1):
    """Print the message and stop with the given exit code."""
    print("ABORT (fail-closed): " + message)
    raise SystemExit(code)


def log(message):
    """Print a message with the time of day."""
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def sha256_array(a):
    """SHA-256 of the bytes of an array."""
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def table_path(eicu_dir, name):
    """Path of a table file: <name>.csv.gz if it exists, else <name>.csv. Abort if both
    are missing."""
    for k in (name + ".csv.gz", name + ".csv"):
        p = os.path.join(eicu_dir, k)
        if os.path.exists(p):
            return p
    abort(f"{name}.csv(.gz) not found in {eicu_dir}", 2)


# -------------------------------------------------------------------- cohort
def load_cohort(eicu_dir):
    """Select the cohort and the labels from the patient table. The filters run in this
    order: known hospital discharge status, age >= 18, ICU stay >= 48 h, exactly one ICU
    stay per hospital stay. The last filter counts the ICU stays that are left after the
    other filters, as stated in the Methods and in the table on the selection of the
    eICU-CRD cohort. The comparison tensor has the same filters in the same order; they
    are deliberately not changed here."""
    cols = ["patientunitstayid", "patienthealthsystemstayid", "age", "gender",
            "unitdischargeoffset", "hospitaldischargestatus", "admissionheight", "admissionweight"]
    pat = pd.read_csv(table_path(eicu_dir, "patient"), usecols=cols)

    def parse_age(a):
        a = str(a).strip()
        if a in ("", "nan"):
            return np.nan
        if ">" in a:                     # the entry "> 89" is coded as 90
            return 90
        try:
            return int(float(a))
        except ValueError:
            return np.nan

    pat["age_num"] = pat["age"].map(parse_age)
    pat["los_days"] = pat["unitdischargeoffset"] / 1440.0
    status = pat["hospitaldischargestatus"].astype(str).str.strip().str.lower()
    n_all = len(pat)
    # stays with an unknown outcome are dropped; unknown does not count as "survived"
    pat = pat[status.isin(["alive", "expired"])].copy()
    pat["ihm"] = (pat["hospitaldischargestatus"].astype(str).str.strip().str.lower()
                  == "expired").astype(int)
    n_status = len(pat)
    pat = pat[pat["age_num"] >= MIN_AGE]
    n_age = len(pat)
    pat = pat[pat["unitdischargeoffset"] >= MIN_LOS_HOURS * 60]
    n_los = len(pat)
    single = pat.groupby("patienthealthsystemstayid")["patientunitstayid"].transform("count") == 1
    pat = pat[single]
    log(f"cohort: {n_all:,} stays -> known status {n_status:,} -> age >= {MIN_AGE}: {n_age:,} "
        f"-> ICU stay >= {MIN_LOS_HOURS} h: {n_los:,} -> one ICU stay per hospital stay: {len(pat):,} "
        f"| in-hospital mortality {pat['ihm'].mean():.4f}")
    return pat[["patientunitstayid", "los_days", "ihm", "admissionheight",
                "admissionweight"]].reset_index(drop=True)


# ----------------------------------------------------------------- raw rows
def load_table(eicu_dir, name, stay_ids):
    """Read one table in chunks and keep only the rows of cohort stays inside the 48-hour
    window. Cutting to the window here changes no result: the hourly binning would drop
    the other rows anyway. The row order of the file is kept, which matters for check C3."""
    offset = TABLE_OFFSET[name]
    parts = []
    t0 = time.time()
    for chunk in pd.read_csv(table_path(eicu_dir, name), usecols=TABLE_COLUMNS[name],
                             chunksize=CHUNK_ROWS):
        c = chunk[chunk["patientunitstayid"].isin(stay_ids)]
        c = c[(c[offset] >= 0) & (c[offset] < WINDOW_HOURS * 60)]
        parts.append(c)
    df = (pd.concat(parts, ignore_index=True) if parts
          else pd.DataFrame(columns=TABLE_COLUMNS[name]))
    log(f"{name}: {len(df):,} rows in the window for the cohort ({time.time() - t0:.0f} s)")
    return df


def raw_rows(var, source, tables):
    """Raw values of one source as a frame (stay, offset, value), in file order. The unit
    rule for FiO2 (percent -> fraction) is applied here; it belongs to both rule sets
    (MIMIC-IV extraction, step 5b)."""
    table, offset_col, value_col, row_filter = source
    df = tables[table]
    if row_filter is not None:
        col, allowed = row_filter
        df = df[df[col].isin(allowed)]
    value = pd.to_numeric(df[value_col], errors="coerce")
    if var == "fio2":
        value = value.where(value <= 1.0, value / 100.0)
    return pd.DataFrame({"stay": df["patientunitstayid"].to_numpy(),
                         "offset": df[offset_col].to_numpy(),
                         "value": value.to_numpy()})


def fahrenheit_rule(rows):
    """MIMIC-IV extraction, step 5: temperature values >= 79 are Fahrenheit -> Celsius."""
    v = rows["value"]
    return rows.assign(value=v.where(~(v >= FAHRENHEIT_MIN), fahrenheit_zu_celsius(v)))


# ------------------------------------------------------------------- binning
def within_limits(s, var):
    """Keep the values inside the plausibility limits of the variable; all others become
    missing."""
    lo, hi = GRENZEN[var]
    return s.where((s >= lo) & (s <= hi))


def hourly_mean(rows):
    """MIMIC-IV extraction, step 6: mean of all raw values per stay and hour."""
    rows = rows.dropna(subset=["value"])
    if rows.empty:
        return pd.Series(dtype="float64")
    hour = (rows["offset"] // 60).astype(int)
    return rows.assign(hour=hour).groupby(["stay", "hour"])["value"].mean()


def bin_variable(var, sources_rows, filter_stage, pooling):
    """Hourly values of one variable as a Series indexed by (stay, hour).

    sources_rows  frames of raw rows, one per source, in preference order
    filter_stage  'raw'  limits on raw values before averaging   (comparison rules)
                  'mean' limits on the hourly mean               (MIMIC-IV step 7b, rule R2)
    pooling       'preference' the first source with a value in the hour wins
                               (comparison rules)
                  'mean'       all sources averaged within the hour
                               (MIMIC-IV step 6, rule R3)
    """
    if pooling == "mean":
        rows = pd.concat(sources_rows, ignore_index=True)
        if filter_stage == "raw":
            rows = rows.assign(value=within_limits(rows["value"], var))
        s = hourly_mean(rows)
        return within_limits(s, var) if filter_stage == "mean" else s
    out = None
    for rows in sources_rows:
        if filter_stage == "raw":
            rows = rows.assign(value=within_limits(rows["value"], var))
        s = hourly_mean(rows)
        if filter_stage == "mean":
            s = within_limits(s, var)
        out = s if out is None else out.combine_first(s)
    return out


def to_matrix(series, index_of_stay, n):
    """Turn a Series indexed by (stay, hour) into a float32 matrix (n, 48). Cells without
    a value are NaN."""
    M = np.full((n, WINDOW_HOURS), np.nan, dtype=np.float32)
    if series is None or len(series) == 0:
        return M
    d = series.reset_index()
    d.columns = ["stay", "hour", "value"]
    row = d["stay"].map(index_of_stay)
    keep = (row.notna() & (d["hour"] >= 0) & (d["hour"] < WINDOW_HOURS)
            & d["value"].notna()).to_numpy()
    d = d[keep]
    M[row[keep].astype(int).to_numpy(), d["hour"].astype(int).to_numpy()] = \
        d["value"].to_numpy(dtype=np.float32)
    return M


def static_matrix(cohort, var):
    """Admission height or weight: one value per stay, kept only if it is within the limits,
    and repeated over the 48 hours. This is the same under both rule sets."""
    vals = cohort[STATIC[var]].to_numpy(dtype=np.float32)
    lo, hi = GRENZEN[var]
    vals = np.where((vals >= lo) & (vals <= hi), vals, np.nan)
    return np.repeat(vals[:, None], WINDOW_HOURS, axis=1).astype(np.float32)


# ------------------------------------------------------------------- filling
def fill_forward(M):
    """Carry the last observation forward along the hour axis. Hours before the first
    observation stay missing."""
    n, t = M.shape
    valid = ~np.isnan(M)
    # pos = for every cell the index of the latest hour so far that has a value (0 if none)
    pos = np.where(valid, np.arange(t)[None, :], 0)
    np.maximum.accumulate(pos, axis=1, out=pos)
    return M[np.arange(n)[:, None], pos]


def fill_backward(M):
    """Carry the next observation backward: a forward fill on the reversed hour axis."""
    return fill_forward(M[:, ::-1])[:, ::-1]


def fill_default(M, var):
    """Set every value that is still missing to the default of the variable."""
    M = M.copy()
    M[np.isnan(M)] = IMPUTE_WERTE[var]
    return M


def fill_legacy(M, var):
    """Comparison rules: forward fill, then the default for the rest."""
    return fill_default(fill_forward(M), var)


def fill_harmonized(M, var):
    """MIMIC-IV extraction, steps 8 and 10: forward fill, backward fill, then the default
    for the rest."""
    return fill_default(fill_backward(fill_forward(M)), var)


def change_magnitude(a, b, sd):
    """Size of the differences between two filled matrices, over the cells that differ, in
    units of the standard deviation (SD) of the variable in the MIMIC-IV training pool.
    A cell counts as changed at any non-zero difference, so the size is needed to read the
    counts."""
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    d = d[d > 0] / sd
    if d.size == 0:
        return {"mean_abs_change_sd": 0.0, "p95_abs_change_sd": 0.0}
    return {"mean_abs_change_sd": float(d.mean()), "p95_abs_change_sd": float(np.percentile(d, 95))}


# --------------------------------------------------------------------- build
def build(cohort, tables, compare_legacy, mimic_sd):
    """Build the tensor with the MIMIC-IV rules (the harmonized tensor). On the way, count
    how many cells each rule changes and by how much. The rules are switched on one after
    the other in the order R2, R3, R1, so the counts are cumulative. Returns the tensors,
    the masks and the report per variable. The tensor of the comparison rules is built only
    when compare_legacy is set. mimic_sd: SD of each variable in the MIMIC-IV training
    pool, the unit in which the sizes of the changes are reported."""
    n = len(cohort)
    index_of_stay = {sid: i for i, sid in enumerate(cohort["patientunitstayid"])}
    # X_new / M_new: values and masks under the MIMIC-IV rules; X_old / M_old: under the
    # comparison rules
    X_new = np.full((n, WINDOW_HOURS, len(VARIABLES)), np.nan, dtype=np.float32)
    M_new = np.zeros_like(X_new)
    X_old = np.full_like(X_new, np.nan) if compare_legacy else None
    M_old = np.zeros_like(X_new) if compare_legacy else None
    report = {}
    for j, var in enumerate(VARIABLES):
        t0 = time.time()
        if var in STATIC:
            # a static variable has the same hourly matrix under every rule
            S = static_matrix(cohort, var)
            binned = {"legacy": S, "r2": S, "r23": S}
            raw_stats = {"raw_values": int(np.isfinite(cohort[STATIC[var]].to_numpy(dtype=float)).sum()),
                         "raw_outside_limits": int((np.isfinite(cohort[STATIC[var]].to_numpy(dtype=float))
                                                    & np.isnan(S[:, 0])).sum()),
                         "fahrenheit_converted": 0}
        else:
            srcs = [raw_rows(var, s, tables) for s in SOURCES[var]]
            if var == "temperature":
                n_f = int(sum((r["value"] >= FAHRENHEIT_MIN).sum() for r in srcs))
                srcs_h = [fahrenheit_rule(r) for r in srcs]
            else:
                n_f, srcs_h = 0, srcs
            all_values = pd.concat([r["value"] for r in srcs_h], ignore_index=True).dropna()
            lo, hi = GRENZEN[var]
            raw_stats = {"raw_values": int(len(all_values)),
                         "raw_outside_limits": int(((all_values < lo) | (all_values > hi)).sum()),
                         "fahrenheit_converted": n_f}
            # Three hourly versions of the variable:
            #   "legacy"  comparison rules: limits on raw values, sources by preference
            #   "r2"      rule R2 switched on: limits on the hourly mean (for temperature the
            #             Fahrenheit rule is applied from here on)
            #   "r23"     rules R2 and R3 switched on: all sources averaged within the hour
            binned = {
                "legacy": to_matrix(bin_variable(var, srcs, "raw", "preference"), index_of_stay, n),
                "r2":     to_matrix(bin_variable(var, srcs_h, "mean", "preference"), index_of_stay, n),
                "r23":    to_matrix(bin_variable(var, srcs_h, "mean", "mean"), index_of_stay, n),
            }
            del srcs, srcs_h, all_values
        mask_old = ~np.isnan(binned["legacy"])
        mask_new = ~np.isnan(binned["r23"])
        # The first three matrices are filled with the comparison rules, so that R1 (the
        # backward fill) is the last rule switched on: f_new differs from f_r23 only by R1.
        f_legacy = fill_legacy(binned["legacy"], var)
        f_r2 = fill_legacy(binned["r2"], var)
        f_r23 = fill_legacy(binned["r23"], var)
        f_new = fill_harmonized(binned["r23"], var)
        X_new[:, :, j], M_new[:, :, j] = f_new, mask_new
        if compare_legacy:
            X_old[:, :, j], M_old[:, :, j] = f_legacy, mask_old
        changed_total = f_new != f_legacy
        sd_var = float(mimic_sd[j]) if mimic_sd[j] > 0 else 1.0
        magnitudes = {f"{step}_{k}": v
                      for step, (a, b) in (("R2", (f_r2, f_legacy)), ("R3", (f_r23, f_r2)),
                                           ("R1", (f_new, f_r23)), ("total", (f_new, f_legacy)))
                      for k, v in change_magnitude(a, b, sd_var).items()}
        report[var] = {
            **raw_stats,
            "cells_changed_R2_limits_on_hourly_mean": int((f_r2 != f_legacy).sum()),
            "cells_changed_R3_mean_pooling": int((f_r23 != f_r2).sum()),
            "cells_changed_R1_backward_fill": int((f_new != f_r23).sum()),
            "cells_changed_total": int(changed_total.sum()),
            "stays_changed_total": int(changed_total.any(axis=1).sum()),
            # R2 also moves hours between "measured" and "missing". An hour is lost if its
            # mean is outside the limits. An hour is gained if all its raw values are
            # outside the limits but its mean is plausible.
            "hours_lost_R2": int((np.isnan(binned["r2"]) & mask_old).sum()),
            "hours_gained_R2": int((~np.isnan(binned["r2"]) & ~mask_old).sum()),
            **magnitudes,
            "share_never_measured_legacy": float((~mask_old.any(axis=1)).mean()),
            "share_never_measured_harmonized": float((~mask_new.any(axis=1)).mean()),
            # lead-in = the hours of a stay before the first measurement of the variable
            "share_stays_with_lead_in": float((mask_new.any(axis=1) & (mask_new.argmax(axis=1) > 0)).mean()),
        }
        log(f"{var:<18} R2 {report[var]['cells_changed_R2_limits_on_hourly_mean']:>9,}  "
            f"R3 {report[var]['cells_changed_R3_mean_pooling']:>9,}  "
            f"R1 {report[var]['cells_changed_R1_backward_fill']:>9,}  "
            f"total {report[var]['cells_changed_total']:>9,} cells, "
            f"mean |change| {report[var]['total_mean_abs_change_sd']:.2f} SD ({time.time() - t0:.0f} s)")
    return X_new, M_new, X_old, M_old, report


# ------------------------------------------------- GCS from all charted sources
# eICU-CRD holds the Glasgow Coma Scale (GCS) in several places. The total score charted by
# nurses (GCS_FIRST_SOURCE) is the first source; build() has already read it. The further
# sources (GCS_FURTHER_SOURCES) are tried in their listed order, and each one fills only
# the hours of a stay that have no value yet. A value of the first source is never changed.
def gcs_number(part, text):
    """Turn the text of one charted GCS value into a number. `part` is "total", "eye",
    "verbal" or "motor". Returns None if the text is empty, is not a score, or lies
    outside the range of the part.

    Three forms are read, in this order: a plain number ("4"), a number followed by an
    arrow and a description ("4-->(E4) spontaneous"), and a description without a number
    that is listed in GCS_PART_TEXT ("Confused")."""
    if text is None or not str(text).strip():
        return None
    text = str(text)
    try:
        number = float(text)
    except ValueError:
        match = GCS_LEADING_NUMBER.match(text)
        if match:
            number = float(match.group(1))
        elif text in GCS_PART_TEXT.get(part, {}):
            number = float(GCS_PART_TEXT[part][text])
        else:
            return None
    if not math.isfinite(number):
        return None
    low, high = GRENZEN["gcs_total"] if part == "total" else GCS_PART_LIMITS[part]
    return number if low <= number <= high else None


def gcs_label(text, value_text):
    """Text of one label column without the charted value. In the physical examination
    table the value is the last part of the path ('.../GCS/Eyes Score/4'); it is cut off
    here so that the label is the same for every value."""
    if text is None:
        return ""
    if value_text and text.endswith("/" + value_text):
        return text[: -len(value_text) - 1]
    return text


def read_gcs_rows(eicu_dir, table, stay_index):
    """Read the rows of the further GCS sources from one table. Only rows of cohort stays
    inside the 48-hour window are kept, and only rows whose value is a valid score.

    stay_index: pandas Index of the stay IDs in cohort order.
    Returns a frame with one row per charted value: row (position of the stay in the
    cohort), minute (since ICU admission), label (name of the source row) and number."""
    columns = GCS_TABLES[table]
    label_columns = columns["label"]
    text_columns = label_columns + [columns["value"]]
    part_of_label = {label: part for _, tab, _, labels in GCS_FURTHER_SOURCES if tab == table
                     for label, part in labels.items()}
    # A label is the texts of the label columns joined by " | ". `pieces` holds, for each
    # label column, the texts that occur in a wanted label. It is used to drop most rows
    # of the table early.
    split = [label.split(" | ") for label in part_of_label]
    if any(len(s) != len(label_columns) for s in split):
        abort(f"{table}: a GCS label does not have {len(label_columns)} parts")
    pieces = [{s[i] for s in split} for i in range(len(label_columns))]
    found = {"row": [], "minute": [], "label": [], "number": []}
    t0 = time.time()
    for chunk in pd.read_csv(table_path(eicu_dir, table),
                             usecols=["patientunitstayid", columns["offset"]] + text_columns,
                             dtype={c: "category" for c in text_columns}, chunksize=CHUNK_ROWS):
        row = stay_index.get_indexer(chunk["patientunitstayid"].to_numpy())
        minute = chunk[columns["offset"]].to_numpy()
        keep = (row >= 0) & (minute >= 0) & (minute < WINDOW_HOURS * 60)
        for i, c in enumerate(label_columns):
            # a text can belong to a wanted label if it equals a piece, or if it is a piece
            # followed by "/" and the value (see gcs_label)
            possible = [str(t) in pieces[i] or any(str(t).startswith(p + "/") for p in pieces[i])
                        for t in chunk[c].cat.categories]
            possible = np.array(possible + [False], dtype=bool)      # last entry: missing text
            keep &= possible[chunk[c].cat.codes.to_numpy()]          # code -1 = missing text
        if not keep.any():
            continue
        # Work on the distinct combinations of label texts and value text, not on single
        # rows: a chunk has few combinations and many rows.
        codes = np.stack([chunk[c].cat.codes.to_numpy()[keep].astype(np.int64) for c in text_columns], axis=1)
        combos, combo_of_row = np.unique(codes, axis=0, return_inverse=True)
        combo_of_row = np.asarray(combo_of_row).ravel()
        texts = [chunk[c].cat.categories for c in text_columns]
        label_of_combo = np.full(len(combos), None, dtype=object)
        number_of_combo = np.full(len(combos), np.nan)
        for k, combo in enumerate(combos):
            words = [None if code < 0 else str(texts[i][code]) for i, code in enumerate(combo)]
            value_text = words[-1]
            label = " | ".join(gcs_label(word, value_text) for word in words[:-1])
            if label in part_of_label:
                number = gcs_number(part_of_label[label], value_text)
                if number is not None:
                    label_of_combo[k], number_of_combo[k] = label, number
        valid = ~np.isnan(number_of_combo[combo_of_row])
        found["row"].append(row[keep][valid].astype(np.int32))
        found["minute"].append(minute[keep][valid].astype(np.int32))
        found["label"].append(label_of_combo[combo_of_row][valid])
        found["number"].append(number_of_combo[combo_of_row][valid])
    if not found["row"]:
        return pd.DataFrame({"row": np.zeros(0, np.int32), "minute": np.zeros(0, np.int32),
                             "label": np.zeros(0, object), "number": np.zeros(0, np.float64)})
    rows = pd.DataFrame({k: np.concatenate(v) for k, v in found.items()})
    log(f"{table}: {len(rows):,} GCS values of the further sources in the window ({time.time() - t0:.0f} s)")
    return rows


def gcs_total_hours(rows, stay_ids, index_of_stay):
    """Hourly values of one source that charts the GCS total, as a matrix (n, 48) with NaN
    where nothing was charted. The rules are those of every other variable: mean of the
    values within the hour, then the limits on the hourly mean."""
    frame = pd.DataFrame({"stay": stay_ids[rows["row"].to_numpy()],
                          "offset": rows["minute"].to_numpy(dtype=np.int64),
                          "value": rows["number"].to_numpy(dtype=np.float64)})
    return to_matrix(bin_variable("gcs_total", [frame], "mean", "mean"), index_of_stay, len(stay_ids))


def gcs_component_hours(rows, part_of_label, n):
    """Hourly GCS total from a source that charts the three components (eye, verbal, motor)
    separately. MIMIC-IV also holds only the components, so the routine of the MIMIC-IV
    extraction for one stay is called here (data/mimic_dataset.py, extrahiere_einen_stay):
    hourly mean per component, forward and backward fill per component, then the sum.

    Only stays with all three components in the window are used. Returns
        stays     positions of these stays in the cohort (k,)
        values    the GCS channel of the MIMIC-IV routine (k, 48), already filled
        measured  True where all three components were charted within the hour (k, 48)"""
    row = rows["row"].to_numpy()
    part = rows["label"].map(part_of_label).to_numpy()
    complete = np.ones(n, dtype=bool)
    for p in GCS_PARTS:
        has_part = np.zeros(n, dtype=bool)
        has_part[row[part == p]] = True
        complete &= has_part
    keep = complete[row]
    order = np.argsort(row[keep], kind="stable")
    row, part = row[keep][order], part[keep][order]
    minute = rows["minute"].to_numpy()[keep][order]
    number = rows["number"].to_numpy(dtype=np.float64)[keep][order]
    # MIMIC-IV item ID of each component, so that the MIMIC-IV routine recognises the rows
    item_of_part = {name.split("_", 1)[1]: itemid for itemid, name in GCS_COMPONENTS.items()}
    if sorted(item_of_part) != sorted(GCS_PARTS):
        abort(f"MIMIC-IV item IDs of the GCS components not found: {sorted(item_of_part)}")
    itemid = pd.Series(part).map(item_of_part).to_numpy(dtype=np.int64)
    # the MIMIC-IV routine works with clock times; eICU-CRD gives minutes since admission
    clock = GCS_CLOCK_START + pd.to_timedelta(minute, unit="m")
    stays, start = np.unique(row, return_index=True)
    end = np.append(start[1:], len(row))
    values = np.empty((len(stays), WINDOW_HOURS), dtype=np.float32)
    for k in range(len(stays)):
        s = slice(start[k], end[k])
        one_stay = pd.DataFrame({"itemid": itemid[s], "charttime": clock[s], "valuenum": number[s]})
        values[k] = extrahiere_einen_stay(one_stay, GCS_CLOCK_START)["gcs_total"].to_numpy(dtype=np.float32)
    charted = np.zeros((len(stays), WINDOW_HOURS, len(GCS_PARTS)), dtype=bool)
    part_number = pd.Series(part).map({p: i for i, p in enumerate(GCS_PARTS)}).to_numpy(dtype=np.int64)
    charted[np.searchsorted(stays, row), minute // 60, part_number] = True
    return stays.astype(np.int64), values, charted.all(axis=2)


def gcs_from_all_sources(first, further_rows, stay_ids, index_of_stay):
    """Combine the GCS sources hour by hour.

    first         hourly values of the first source (n, 48), NaN where nothing was charted
    further_rows  dict: table name -> frame from read_gcs_rows
    Returns
        channel   the filled GCS channel (n, 48)
        measured  True where any source charted a value in the hour (n, 48)
        counts    one dict per source: hours it filled and stays with such hours
        whole     boolean (n,): stays that carry the MIMIC-IV routine's channel unchanged

    Per hour, the first source in the list with a value is taken. The channel is then
    filled like every other variable (forward, backward, default). One exception keeps the
    MIMIC-IV rule exact: if all charted hours of a stay come from one component source,
    the stay gets the channel of the MIMIC-IV routine for all 48 hours. That routine fills
    each component on its own before adding them, so an hour in which only one or two
    components were charted also moves the total."""
    n = len(stay_ids)
    hours = first.astype(np.float32).copy()          # values found so far; NaN = no value yet
    source = np.where(np.isnan(hours), 0, 1).astype(np.int8)   # 0 = none, 1 = first source, ...
    counts = [{"source": "total score charted by nurses (first source)", "table": "nurseCharting",
               "hours_filled": int((source == 1).sum()),
               "stays_with_hours": int((source == 1).any(axis=1).sum())}]
    from_components = {}                              # source number -> (stays, MIMIC-IV channel)
    for number, (name, table, kind, labels) in enumerate(GCS_FURTHER_SOURCES, start=2):
        rows = further_rows[table]
        if kind == "total":
            candidates = [gcs_total_hours(rows[rows["label"] == label], stay_ids, index_of_stay)
                          for label in sorted(labels)]
        else:
            stays, values, charted = gcs_component_hours(rows[rows["label"].isin(list(labels))], labels, n)
            candidate = np.full((n, WINDOW_HOURS), np.nan, dtype=np.float32)
            candidate[stays] = np.where(charted, values, np.nan)
            candidates = [candidate]
            from_components[number] = (stays, values)
        for candidate in candidates:
            free = np.isnan(hours) & ~np.isnan(candidate)
            hours[free], source[free] = candidate[free], number
        counts.append({"source": name, "table": table, "hours_filled": int((source == number).sum()),
                       "stays_with_hours": int((source == number).any(axis=1).sum())})
        log(f"GCS source {number} ({name}): {counts[-1]['hours_filled']:,} hours filled "
            f"in {counts[-1]['stays_with_hours']:,} stays")
    channel = fill_harmonized(hours, "gcs_total")
    whole = np.zeros(n, dtype=bool)
    for number, (stays, values) in from_components.items():
        s = source[stays]
        only = (s == number).any(axis=1) & ~((s > 0) & (s != number)).any(axis=1)
        channel[stays[only]] = values[only]
        whole[stays[only]] = True
    return channel, ~np.isnan(hours), counts, whole


def check_gcs(channel, measured, first, whole):
    """Checks G1 to G4 on the GCS channel from all sources. `first` holds the hourly values
    of the first source alone. Returns a list of failure messages (empty = all passed)."""
    low, high = GRENZEN["gcs_total"]
    first_measured = ~np.isnan(first)
    untouched = measured.sum(axis=1) == first_measured.sum(axis=1)   # stays without a new hour
    failures = []
    if np.isnan(channel).any() or (channel < low).any() or (channel > high).any():
        failures.append(f"G1: values missing or outside {low} to {high}")
    if (first_measured & ~measured).any():
        failures.append("G2: an hour charted in the first source is no longer marked as measured")
    if not np.array_equal(channel[first_measured], first[first_measured]):
        failures.append("G3: a value of the first source was changed")
    if not np.array_equal(channel[untouched], fill_harmonized(first, "gcs_total")[untouched]):
        failures.append("G4: a stay without hours from the further sources was changed")
    if whole[first_measured.any(axis=1)].any():
        failures.append("G4: a stay with first-source hours carries the component-only channel")
    return failures


# -------------------------------------------------------------------- checks
def check_lead_in(X, M, tol_rel=1e-6):
    """Check C5. For every (stay, variable) with at least one measurement, all hours before
    the first measured hour (the lead-in) must equal the value of that hour. For every
    (stay, variable) without a measurement, all 48 hours must equal the default.
    Returns (violations_lead_in, violations_default)."""
    n, t, v = X.shape
    hours = np.arange(t)[None, :]
    bad_lead, bad_default = 0, 0
    for j, var in enumerate(VARIABLES):
        m = M[:, :, j] > 0.5
        x = X[:, :, j]
        measured = m.any(axis=1)
        t0 = m.argmax(axis=1)                  # first measured hour of each stay
        first = x[np.arange(n), t0]
        lead = (hours < t0[:, None]) & measured[:, None]
        tol = tol_rel * np.maximum(1.0, np.abs(first))[:, None]
        bad_lead += int((lead & (np.abs(x - first[:, None]) > tol)).sum())
        bad_default += int((~measured[:, None] & (x != IMPUTE_WERTE[var])).sum())
    return bad_lead, bad_default


# ----------------------------------------------------------------- self-test
def self_test():
    """Test the binning and filling rules on three constructed stays (no data needed).
    Every expectation is printed with OK or FAIL. If one fails, the script aborts with a
    non-zero exit code."""
    var, default = "heart_rate", IMPUTE_WERTE["heart_rate"]          # limits (20, 250), default 86
    index_of_stay = {1: 0, 2: 1, 3: 2}
    # stay 1: first value in hour 2 (50); hour 3 has the raw values 50 and 5000; hour 5 has 60
    # stay 2: two sources in hour 0 (100 from the preferred source, 120 from the other)
    # stay 3: never measured
    source_a = pd.DataFrame({"stay": [1, 1, 1, 1, 2], "offset": [120, 190, 200, 300, 10],
                             "value": [50.0, 50.0, 5000.0, 60.0, 100.0]})
    source_b = pd.DataFrame({"stay": [2], "offset": [20], "value": [120.0]})
    legacy = to_matrix(bin_variable(var, [source_a, source_b], "raw", "preference"), index_of_stay, 3)
    harmon = to_matrix(bin_variable(var, [source_a, source_b], "mean", "mean"), index_of_stay, 3)
    fl, fh = fill_legacy(legacy, var), fill_harmonized(harmon, var)
    expectations = [
        ("legacy: default before the first measurement", fl[0, 0] == default and fl[0, 1] == default),
        ("harmonized (R1): first measured value before the first measurement", fh[0, 0] == 50 and fh[0, 1] == 50),
        ("legacy: raw filter removes 5000, hour 3 mean 50", legacy[0, 3] == 50),
        ("harmonized (R2): hour mean 2525 implausible -> missing -> carried forward (50)",
         np.isnan(harmon[0, 3]) and fh[0, 3] == 50),
        ("both: hour 4 carried forward (50), hour 5 measured (60)",
         fl[0, 4] == 50 and fh[0, 4] == 50 and fl[0, 5] == 60 and fh[0, 5] == 60),
        ("legacy: preference pooling keeps 100", fl[1, 0] == 100 and fl[1, 47] == 100),
        ("harmonized (R3): mean pooling gives 110", fh[1, 0] == 110 and fh[1, 47] == 110),
        ("both: never measured -> default in all hours", (fl[2] == default).all() and (fh[2] == default).all()),
    ]
    # Check C5 on a synthetic tensor with all channels: the test variable sits in its own
    # channel; every other channel is never measured and holds its default.
    Xs = np.zeros((3, WINDOW_HOURS, len(VARIABLES)), dtype=np.float32)
    Ms = np.zeros_like(Xs)
    for j, v in enumerate(VARIABLES):
        Xs[:, :, j] = fh if v == var else IMPUTE_WERTE[v]
        Ms[:, :, j] = (~np.isnan(harmon)) if v == var else 0.0
    expectations.append(("C5 on the synthetic tensor (lead-in = first value, never measured = default)",
                         check_lead_in(Xs, Ms) == (0, 0)))
    # GCS from all sources, on four constructed stays (positions 0 to 3 in the cohort):
    #   stay 0  first source: 14 in hour 2; second total score: 10 in hours 2 and 5
    #   stay 1  no total score; eye 4, verbal 5 and motor 6 together in hour 1, and eye 2
    #           alone in hour 3
    #   stay 2  eye, verbal and motor charted, but never within the same hour
    #   stay 3  nothing charted
    ids = np.array([11, 12, 13, 14], dtype=np.int64)
    first = np.full((4, WINDOW_HOURS), np.nan, dtype=np.float32)
    first[0, 2] = 14
    nurse_sources = [(kind, labels) for _, table, kind, labels in GCS_FURTHER_SOURCES if table == "nurseCharting"]
    total_label = next(label for kind, labels in nurse_sources if kind == "total" for label in labels)
    part_labels = next(labels for kind, labels in nurse_sources if kind == "components")
    eye, verbal, motor = (next(label for label, part in part_labels.items() if part == p) for p in GCS_PARTS)
    nurse = pd.DataFrame({"row": np.array([0, 0, 1, 1, 1, 1, 2, 2, 2], dtype=np.int32),
                          "minute": np.array([130, 310, 60, 70, 80, 200, 0, 60, 120], dtype=np.int32),
                          "label": [total_label, total_label, eye, verbal, motor, eye, eye, verbal, motor],
                          "number": [10.0, 10.0, 4.0, 5.0, 6.0, 2.0, 4.0, 5.0, 6.0]})
    channel, measured, _, whole = gcs_from_all_sources(
        first, {"nurseCharting": nurse, "physicalExam": nurse.iloc[:0]}, ids, {int(s): i for i, s in enumerate(ids)})
    gcs_default = IMPUTE_WERTE["gcs_total"]
    expectations += [
        ("GCS: a value of the first source is kept (hour 2 stays 14)", channel[0, 2] == 14 and channel[0, 0] == 14),
        ("GCS: a further source fills a free hour (hour 5 becomes 10)", channel[0, 5] == 10 and channel[0, 47] == 10),
        ("GCS: measured hours of stay 0 are 2 and 5", measured[0].sum() == 2 and measured[0, 2] and measured[0, 5]),
        ("GCS: components are added (4 + 5 + 6 = 15 in hour 1)", channel[1, 1] == 15 and channel[1, 0] == 15),
        ("GCS: a stay with component hours only follows the MIMIC-IV routine (eye 2 from hour 3 -> 13)",
         bool(whole[1]) and channel[1, 3] == 13 and channel[1, 47] == 13 and measured[1].sum() == 1),
        ("GCS: components never in the same hour -> no measured hour, default in all hours",
         not measured[2].any() and (channel[2] == gcs_default).all() and not whole[2]),
        ("GCS: nothing charted -> default in all hours", (channel[3] == gcs_default).all()),
        ("GCS: checks G1 to G4 pass on the constructed stays", check_gcs(channel, measured, first, whole) == []),
        ("GCS: values are read as number, number with description, or description",
         gcs_number("eye", "4") == 4 and gcs_number("eye", "4-->(E4) spontaneous") == 4
         and gcs_number("verbal", "Confused") == 4),
        ("GCS: empty, unknown or out-of-range values are dropped",
         gcs_number("total", " ") is None and gcs_number("eye", "abc") is None
         and gcs_number("total", "16") is None and gcs_number("motor", "7") is None),
        ("GCS: the value at the end of a path is not part of the label",
         gcs_label("a/GCS/Eyes Score/4", "4") == "a/GCS/Eyes Score" and gcs_label("GCS Total", "15") == "GCS Total"),
    ]
    failed = [name for name, ok in expectations if not bool(ok)]
    for name, ok in expectations:
        print(f"  [{'OK' if ok else 'FAIL'}] {name}")
    if failed:
        abort(f"self-test failed: {failed}")
    print("self-test passed")


# ---------------------------------------------------------------------- main
def main(argv=None):
    """Build the tensor, run the checks, then write the tensor, the manifest and the
    comparison report. Returns 0 on success."""
    ap = argparse.ArgumentParser(
        description="Build the eICU-CRD input tensor with the MIMIC-IV per-hour rules.")
    ap.add_argument("--eicu-dir", default=str(config.EICU_DIR),
                    help="folder with the eICU-CRD tables (default: config.EICU_DIR / env EICU_DIR)")
    ap.add_argument("--output", default=str(config.DATASET_EICU),
                    help="output tensor (default: config.DATASET_EICU)")
    ap.add_argument("--manifest", default=str(config.EICU_MANIFEST),
                    help="output manifest (default: config.EICU_MANIFEST)")
    ap.add_argument("--legacy-tensor", default=None, metavar="PATH",
                    help="pre-harmonization eICU tensor (not part of the package); enables the "
                         "reproduction check C3, the cohort check C2 and the change attribution baseline")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output file")
    ap.add_argument("--gcs-first-source-only", action="store_true",
                    help="read the Glasgow Coma Scale from the nurse-charted total score alone "
                         "(default: from all charted sources)")
    ap.add_argument("--self-test", action="store_true",
                    help="run the synthetic self-test of the rules and exit")
    args = ap.parse_args(argv)
    if args.self_test:
        self_test()
        return 0

    t_start = time.time()
    print("=" * 78)
    print(f"prepare_eicu.py  {VERSION}  --  eICU-CRD with the MIMIC-IV per-hour rules")
    print(f"root:    {config.ROOT}\neICU:    {args.eicu_dir}\noutput:  {args.output}")
    print("=" * 78)
    if os.path.exists(args.output) and not args.force:
        abort(f"{args.output} exists; pass --force to overwrite it")
    RESULTS.mkdir(parents=True, exist_ok=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    # C1: the variable order must equal that of the MIMIC-IV training data
    p_mimic = config.DATASET_MIMIC
    if not p_mimic.is_file():
        abort(f"{p_mimic} not found (data/mimic_dataset.py --build writes it)", 2)
    mimic = np.load(p_mimic, allow_pickle=True)
    mimic_vars = [str(v) for v in mimic["variablen"]]
    if mimic_vars != VARIABLES:
        abort(f"C1: variable order differs from MIMIC-IV\n  MIMIC: {mimic_vars}\n  here:  {VARIABLES}")
    mimic_sd = np.asarray(mimic["std"], dtype=np.float64)   # unit for the sizes of the changes
    log("C1 ok: variable order equals MIMIC-IV (13 channels)")

    # the comparison tensor is optional; without it the checks C2 and C3 are skipped
    p_legacy = args.legacy_tensor
    compare_legacy = p_legacy is not None
    if compare_legacy and not os.path.isfile(p_legacy):
        abort(f"--legacy-tensor {p_legacy} not found", 2)
    if not compare_legacy:
        log("no --legacy-tensor given: checks C2/C3 and the change attribution baseline are skipped")

    cohort = load_cohort(args.eicu_dir)
    stay_ids = set(cohort["patientunitstayid"].tolist())
    tables = {name: load_table(args.eicu_dir, name, stay_ids) for name in TABLE_COLUMNS}
    X_new, M_new, X_old, M_old, report = build(cohort, tables, compare_legacy, mimic_sd)
    del tables

    y_los = cohort["los_days"].to_numpy(dtype=np.float32)
    y_ihm = cohort["ihm"].to_numpy(dtype=np.float32)
    stay_arr = cohort["patientunitstayid"].to_numpy(dtype=np.int64)
    checks = {"C1_variable_order": "ok"}

    # C2 and C3: same cohort as the comparison tensor, and the comparison rules reproduce it
    if compare_legacy:
        old = np.load(p_legacy, allow_pickle=True)
        if not (np.array_equal(old["y_los_eicu"], y_los) and np.array_equal(old["y_ihm_eicu"], y_ihm)):
            abort("C2: cohort differs from the pre-harmonization tensor (labels not bit-identical)")
        checks["C2_cohort_identical"] = "ok"
        old_X = np.asarray(old["X_eicu"], dtype=np.float32)
        exact = bool(np.array_equal(old_X, X_old))
        diff = np.abs(old_X.astype(np.float64) - X_old.astype(np.float64))
        rel_bad = int((diff > REL_TOL_C3 * np.maximum(1.0, np.abs(old_X))).sum())
        masks_equal = bool(np.array_equal(np.asarray(old["X_mask_eicu"]), M_old))
        if rel_bad:
            abort(f"C3: legacy re-implementation does not reproduce {os.path.basename(p_legacy)}: "
                  f"{rel_bad:,} cells beyond {REL_TOL_C3} relative, max |diff| {diff.max():.3e}")
        checks["C3_legacy_reproduction"] = {
            "bit_identical": exact, "max_abs_diff": float(diff.max()),
            "cells_beyond_tolerance": rel_bad, "masks_identical": masks_equal}
        log(f"C3 ok: legacy rules reproduce {os.path.basename(p_legacy)} "
            f"({'bit-identical' if exact else f'max |diff| {diff.max():.2e}'}; masks identical: {masks_equal})")
        del old, old_X, diff

    # C4: no missing values; masks binary and shaped like the values
    if np.isnan(X_new).any():
        abort(f"C4: {int(np.isnan(X_new).sum()):,} missing values in the harmonized tensor")
    if M_new.shape != X_new.shape or not set(np.unique(M_new).tolist()) <= {0.0, 1.0}:
        abort("C4: masks not binary or not shaped like the values")
    checks["C4_complete_and_masks_binary"] = "ok"
    # C5: lead-in hours carry the first value; never-measured variables carry the default
    bad_lead, bad_default = check_lead_in(X_new, M_new)
    if bad_lead or bad_default:
        abort(f"C5: {bad_lead:,} lead-in cells without the first value, "
              f"{bad_default:,} never-measured cells without the default")
    checks["C5_lead_in_and_defaults"] = "ok"
    # C6: shape and mortality rate that the training pipeline expects
    prevalence = float(y_ihm.mean())
    if X_new.shape[1:] != (WINDOW_HOURS, len(VARIABLES)):
        abort(f"C6: shape {X_new.shape}")
    if not (PREVALENCE_WINDOW[0] <= prevalence <= PREVALENCE_WINDOW[1]):
        abort(f"C6: prevalence {prevalence:.4f} outside {PREVALENCE_WINDOW}")
    checks["C6_pipeline_guards"] = {"shape": list(X_new.shape), "prevalence": prevalence}
    log("C4-C6 ok")

    # Glasgow Coma Scale from all charted sources (the header gives the rule). The step
    # runs after C4-C6, so those checks cover the tensor built from the first source alone.
    # G1-G4 and a second pass of C4 and C5 cover the tensor that is written.
    gcs_info = {"all_sources": not args.gcs_first_source_only}
    if gcs_info["all_sources"]:
        t_gcs = time.time()
        j = VARIABLES.index("gcs_total")
        index_of_stay = {sid: i for i, sid in enumerate(stay_arr.tolist())}
        # hourly values of the first source: the channel that build() made, at measured hours
        first = np.where(M_new[:, :, j] > 0.5, X_new[:, :, j], np.nan).astype(np.float32)
        further_rows = {table: read_gcs_rows(args.eicu_dir, table, pd.Index(stay_arr)) for table in GCS_TABLES}
        channel, measured, counts, whole = gcs_from_all_sources(first, further_rows, stay_arr, index_of_stay)
        del further_rows
        failures = check_gcs(channel, measured, first, whole)
        if failures:
            abort("GCS from all sources: " + "; ".join(failures))
        changed = channel != X_new[:, :, j]
        gcs_info.update({
            "sources": counts,
            "hours_measured_first_source": int((~np.isnan(first)).sum()),
            "hours_measured_all_sources": int(measured.sum()),
            "share_never_measured_first_source": float((np.isnan(first).all(axis=1)).mean()),
            "share_never_measured_all_sources": float((~measured.any(axis=1)).mean()),
            "cells_changed": int(changed.sum()), "stays_changed": int(changed.any(axis=1).sum()),
            # stays whose charted hours all come from one component source: they carry the
            # channel of the MIMIC-IV routine for one stay
            "stays_with_component_hours_only": int(whole.sum()),
        })
        X_new[:, :, j], M_new[:, :, j] = channel, measured
        # C4 again on the whole tensor. C5 again without the stays that carry the channel of
        # the MIMIC-IV routine: there a component charted alone can move the total, so the
        # hours before the first measured hour need not equal its value.
        if np.isnan(X_new).any() or not set(np.unique(M_new[:, :, j]).tolist()) <= {0.0, 1.0}:
            abort("C4 after the GCS step: missing values or masks not binary")
        bad_lead, bad_default = check_lead_in(X_new[~whole], M_new[~whole])
        if bad_lead or bad_default:
            abort(f"C5 after the GCS step: {bad_lead:,} lead-in cells without the first value, "
                  f"{bad_default:,} never-measured cells without the default")
        checks["G1_to_G4_gcs_from_all_sources"] = "ok"
        log(f"G1-G4 ok: GCS from all sources; measured hours {gcs_info['hours_measured_first_source']:,} -> "
            f"{gcs_info['hours_measured_all_sources']:,}, stays without a GCS value "
            f"{100 * gcs_info['share_never_measured_first_source']:.1f} % -> "
            f"{100 * gcs_info['share_never_measured_all_sources']:.1f} % ({time.time() - t_gcs:.0f} s)")
    else:
        log("--gcs-first-source-only: the GCS comes from the nurse-charted total score alone")

    # write the tensor (same keys as the file of the comparison tensor, plus the stay IDs)
    np.savez_compressed(args.output, X_eicu=X_new, y_los_eicu=y_los, y_ihm_eicu=y_ihm,
                        variablen=np.array(VARIABLES), X_mask_eicu=M_new, stay_ids_eicu=stay_arr)
    arrays = {"X_eicu": X_new, "y_los_eicu": y_los, "y_ihm_eicu": y_ihm, "X_mask_eicu": M_new,
              "stay_ids_eicu": stay_arr}
    n_cells = int(X_new.size)
    totals = {
        "stays": int(len(cohort)), "cells": n_cells,
        "cells_changed_R2": sum(r["cells_changed_R2_limits_on_hourly_mean"] for r in report.values()),
        "cells_changed_R3": sum(r["cells_changed_R3_mean_pooling"] for r in report.values()),
        "cells_changed_R1": sum(r["cells_changed_R1_backward_fill"] for r in report.values()),
        "cells_changed_total": sum(r["cells_changed_total"] for r in report.values()),
    }
    if compare_legacy:
        totals["stays_changed_total"] = int((X_new != X_old).any(axis=(1, 2)).sum())
    manifest = {
        "file": os.path.basename(args.output), "script": "data/prepare_eicu.py",
        "version": VERSION, "built": datetime.now().isoformat(timespec="seconds"),
        "decision": "rules fixed on 2026-10-07, before the results were computed",
        "rules": {"R1": "forward fill, then backward fill, remainder default",
                  "R2": "plausibility limits applied to the hourly mean",
                  "R3": "all sources of a variable averaged within the hour; temperature >= 79 treated as Fahrenheit",
                  "unchanged": "cohort, sources, mappings, limits, defaults, variable order",
                  "GCS": ("all charted sources; per hour the first source with a value, starting with the "
                          "nurse-charted total score" if gcs_info["all_sources"]
                          else "nurse-charted total score only")},
        "gcs": gcs_info,
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
        "inputs": {name: {"path": table_path(args.eicu_dir, name),
                          "bytes": os.path.getsize(table_path(args.eicu_dir, name))}
                   for name in list(TABLE_COLUMNS) + ["patient"]
                   + (["physicalExam"] if gcs_info["all_sources"] else [])},
        "arrays": {k: {"shape": list(a.shape), "dtype": str(a.dtype), "sha256": sha256_array(a)}
                   for k, a in arrays.items()},
        "variables": VARIABLES, "prevalence_ihm": prevalence, "checks": checks, "totals": totals,
    }
    with open(args.manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    write_report(report, totals, checks, manifest, time.time() - t_start)
    log(f"written: {args.output} and {args.manifest}; report in {RESULTS}  ({(time.time() - t_start) / 60:.1f} min)")
    return 0


def write_report(report, totals, checks, manifest, seconds):
    """Write the comparison report as JSON and as Markdown (aggregate counts only)."""
    with open(RESULTS / "harmonization_report.json", "w", encoding="utf-8") as f:
        json.dump({"per_variable": report, "totals": totals, "checks": checks, "gcs": manifest["gcs"],
                   "built": manifest["built"], "version": VERSION}, f, indent=2)
    n_cells = totals["cells"]
    lines = [
        "# Harmonization of the eICU-CRD input tensor with the MIMIC-IV rules",
        "",
        f"Built {manifest['built']} by `{manifest['script']}` {VERSION}; run time {seconds / 60:.1f} min. "
        "The rules were fixed before the results were computed. Aggregate counts only.",
        "",
        "Changed cells are counted cumulatively in the order R2 -> R3 -> R1: R2 = limits applied to the hourly "
        "mean instead of to raw values (the MIMIC unit rule for temperature, raw values >= 79 treated as "
        "Fahrenheit and converted, enters at this step; column F->C counts the converted raw values); "
        "R3 = sources averaged within the hour instead of preferred; R1 = backward fill before the first "
        "measurement instead of the default. 'Total' compares the harmonized with the pre-harmonization tensor.",
        "",
        "### Counts",
        "",
        "| Variable | Raw values | Outside limits | F->C | R2 cells | R3 cells | R1 cells | Total cells | % of channel | Stays changed % | Never measured, before -> after |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    ch = n_cells / len(VARIABLES)
    for var, r in report.items():
        lines.append(
            f"| {var} | {r['raw_values']:,} | {r['raw_outside_limits']:,} | {r['fahrenheit_converted']:,} | "
            f"{r['cells_changed_R2_limits_on_hourly_mean']:,} | {r['cells_changed_R3_mean_pooling']:,} | "
            f"{r['cells_changed_R1_backward_fill']:,} | {r['cells_changed_total']:,} | "
            f"{100 * r['cells_changed_total'] / ch:.2f} | "
            f"{100 * r['stays_changed_total'] / totals['stays']:.1f} | "
            f"{100 * r['share_never_measured_legacy']:.1f} % -> {100 * r['share_never_measured_harmonized']:.1f} % |")
    lines += [
        "",
        "### Magnitudes",
        "",
        "Absolute change per changed cell, in units of the MIMIC-IV training-pool SD of the variable: mean and "
        "95th percentile. 'Hours lost / gained' under R2: hours whose mean falls outside the limits (lost) or "
        "that had only out-of-range raw values but a plausible mean (gained).",
        "",
        "| Variable | R2 mean / p95 (SD) | R2 hours lost / gained | R3 mean / p95 (SD) | R1 mean / p95 (SD) | Total mean / p95 (SD) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for var, r in report.items():
        f = lambda s: f"{r[s + '_mean_abs_change_sd']:.3f} / {r[s + '_p95_abs_change_sd']:.3f}"  # noqa: E731
        lines.append(f"| {var} | {f('R2')} | {r['hours_lost_R2']:,} / {r['hours_gained_R2']:,} | "
                     f"{f('R3')} | {f('R1')} | {f('total')} |")
    lines += [
        "",
        f"**Totals:** {totals['stays']:,} stays, {n_cells:,} cells. Changed: R2 {totals['cells_changed_R2']:,}, "
        f"R3 {totals['cells_changed_R3']:,}, R1 {totals['cells_changed_R1']:,}; total "
        f"{totals['cells_changed_total']:,} ({100 * totals['cells_changed_total'] / n_cells:.2f} %)"
        + (f"; stays with at least one changed cell {totals['stays_changed_total']:,} "
           f"({100 * totals['stays_changed_total'] / totals['stays']:.1f} %)." if "stays_changed_total" in totals else "."),
        "",
        "## Checks",
        "",
    ]
    for k, v in checks.items():
        lines.append(f"- {k}: {v if isinstance(v, str) else json.dumps(v)}")
    gcs = manifest["gcs"]
    lines += ["", "## Glasgow Coma Scale", ""]
    if gcs["all_sources"]:
        lines += [
            "The GCS is read from all charted sources. Per hour of a stay, the first source in the order below "
            "that has a value is taken, so a further source only fills hours without a value. The counts for "
            "R1 to R3 above refer to the first source alone.",
            "",
            "| Order | Source | Table | Hours filled | Stays with such hours |",
            "|---:|---|---|---:|---:|",
        ]
        for i, s in enumerate(gcs["sources"], start=1):
            lines.append(f"| {i} | {s['source']} | {s['table']} | {s['hours_filled']:,} | {s['stays_with_hours']:,} |")
        lines += [
            "",
            f"Measured hours: {gcs['hours_measured_first_source']:,} with the first source alone, "
            f"{gcs['hours_measured_all_sources']:,} with all sources. Stays without any GCS value: "
            f"{100 * gcs['share_never_measured_first_source']:.1f} % -> "
            f"{100 * gcs['share_never_measured_all_sources']:.1f} %. Cells of the GCS channel that differ from "
            f"the channel of the first source alone: {gcs['cells_changed']:,} in {gcs['stays_changed']:,} stays. "
            f"Stays whose charted hours all come from one component source and that therefore carry the "
            f"channel of the MIMIC-IV routine for one stay: {gcs['stays_with_component_hours_only']:,}.",
        ]
    else:
        lines.append("The GCS is read from the nurse-charted total score alone (option --gcs-first-source-only).")
    lines += ["", "## Not changed (database differences, documented in Supplementary Table 1)", "",
              "Sources and mappings of all other variables, the cohort rule, plausibility limits, default values "
              "and the variable order are identical to the pre-harmonization chain. FiO2 remains `lab` 'FiO2'; "
              "height and weight remain the static admission values.", ""]
    with open(RESULTS / "harmonization_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
