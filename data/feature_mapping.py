"""
feature_mapping.py: defines the 13 clinical variables, their item IDs, defaults and limits.

What it is for
    This is the one place that defines the thirteen input variables (the variable
    list of the Methods). It says which MIMIC-IV item IDs feed each variable, how
    the Glasgow Coma Scale (GCS) total is built, which default value fills a
    variable that was never measured, and which values count as implausible.
How to run
    Not a script. data/mimic_dataset.py (MIMIC-IV) and data/prepare_eicu.py
    (eICU-CRD) import it. It reads and writes nothing and runs no checks.

The definitions follow the benchmark of Harutyunyan et al. (its file
itemid_to_variable_map.csv), carried over to MIMIC-IV. All item IDs are MetaVision
IDs, because MIMIC-IV uses only the MetaVision schema.

Each of these is defined once, in this file:
  - POOLING        which item IDs are combined into which variable
  - UNITS          which variables need a unit conversion
  - GCS            the total is the sum of three components
  - DEFAULTS       values for variables that are completely missing for a stay
  - LIMITS         plausibility bounds, shared by MIMIC-IV and eICU-CRD

Choices made for the pooling:
  - blood pressure (systolic, diastolic, mean), oxygen saturation (SpO2) and
    glucose are pooled from several sources, as in the Harutyunyan benchmark
  - temperature, weight and height need a unit conversion only, no real pooling
  - pH and respiratory rate are deliberately not pooled: arterial and venous pH
    are clinically different quantities, and so are the spontaneous and the total
    respiratory rate
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402,F401  (every module imports config; this one needs no path from it)

# ===========================================================================
# 1. POOLING: item ID -> variable name
#    Several item IDs may map to the same variable name. The hourly mean is
#    then taken over all of them together. This is what "pooling" means here.
# ===========================================================================
ITEMID_MAPPING = {
    # --- heart rate (one source) ---
    220045: "heart_rate",

    # --- respiratory rate (not pooled: standard measurement only) ---
    220210: "respiratory_rate",

    # --- systolic blood pressure (pooled: arterial + non-invasive + manual) ---
    220050: "bp_systolic",   # Arterial Blood Pressure systolic
    225309: "bp_systolic",   # ART BP Systolic
    220179: "bp_systolic",   # Non Invasive Blood Pressure systolic
    224167: "bp_systolic",   # Manual Blood Pressure Systolic Left
    227243: "bp_systolic",   # Manual Blood Pressure Systolic Right

    # --- diastolic blood pressure (pooled) ---
    220051: "bp_diastolic",  # Arterial Blood Pressure diastolic
    225310: "bp_diastolic",  # ART BP Diastolic
    220180: "bp_diastolic",  # Non Invasive Blood Pressure diastolic
    224643: "bp_diastolic",  # Manual Blood Pressure Diastolic Left

    # --- mean blood pressure (pooled) ---
    220052: "bp_mean",       # Arterial Blood Pressure mean
    225312: "bp_mean",       # ART BP mean
    224322: "bp_mean",       # IABP Mean
    220181: "bp_mean",       # Non Invasive Blood Pressure mean

    # --- oxygen saturation (pooled: arterial + pulse oximetry) ---
    220227: "oxygen_saturation",  # Arterial O2 Saturation
    220277: "oxygen_saturation",  # O2 saturation pulseoxymetry

    # --- temperature (one source here; for the unit conversion see below) ---
    223761: "temperature",   # Temperature Fahrenheit
    223762: "temperature",   # Temperature Celsius (rare, but present)

    # --- FiO2, the fraction of inspired oxygen (one source) ---
    223835: "fio2",          # Inspired O2 Fraction

    # --- glucose (pooled: serum + finger stick + whole blood) ---
    220621: "glucose",       # Glucose (serum)
    225664: "glucose",       # Glucose finger stick
    226537: "glucose",       # Glucose (whole blood)

    # --- pH (not pooled: arterial only) ---
    223830: "ph",            # PH (Arterial)

    # --- weight (one source here; for the unit conversion see below) ---
    224639: "weight",        # Daily Weight (kg)

    # --- height is not listed here. data/mimic_dataset.py extracts it separately,
    #     following the official MIMIC concept (chartevents items 226730 and
    #     226707) and adding the OMR table. Height does not change during a stay,
    #     so it does not belong in the hourly pooling over the 48 hours.
}

# ===========================================================================
# 2. GCS components: MIMIC-IV has no item for the GCS total.
#    The total is the sum of the three components (range 3 to 15).
# ===========================================================================
GCS_COMPONENTS = {
    220739: "gcs_eye",      # GCS - Eye Opening
    223900: "gcs_verbal",   # GCS - Verbal Response
    223901: "gcs_motor",    # GCS - Motor Response
}

# ===========================================================================
# 3. The 13 final variable names (GCS as one combined variable).
#    `FINALE_VARIABLEN` means final variables. This order is the column order
#    of the feature matrix.
# ===========================================================================
FINALE_VARIABLEN = [
    "heart_rate",
    "respiratory_rate",
    "bp_systolic",
    "bp_diastolic",
    "bp_mean",
    "oxygen_saturation",
    "temperature",
    "fio2",
    "glucose",
    "ph",
    "weight",
    "height",
    "gcs_total",
]

# ===========================================================================
# 4. DEFAULT VALUES (from Table 2 of the Harutyunyan benchmark paper).
#    `IMPUTE_WERTE` means imputation values. A default is used when a variable
#    is completely missing for a stay: there is not a single measurement, so
#    no earlier value can be carried forward.
# ===========================================================================
IMPUTE_WERTE = {
    "heart_rate": 86.0,
    "respiratory_rate": 19.0,
    "bp_systolic": 118.0,
    "bp_diastolic": 59.0,
    "bp_mean": 77.0,
    "oxygen_saturation": 98.0,
    "temperature": 36.6,
    "fio2": 0.21,
    "glucose": 128.0,
    "ph": 7.4,
    "weight": 81.0,
    "height": 170.0,
    "gcs_total": 15.0,
}

# ===========================================================================
# 5. PLAUSIBILITY LIMITS (outlier filter). `GRENZEN` means limits. This table
#    is the only place where the limits are defined.
#    A value outside (low, high) is treated as a measurement error and set to
#    missing (NaN). It is then filled like any other gap: first with the
#    neighbouring value of the same stay (forward fill, then backward fill),
#    else with the default above.
#
#    Important: both the MIMIC-IV extraction and the eICU-CRD preparation use
#    this table. Both databases therefore get exactly the same outlier
#    treatment with the same limits. A change here applies to both.
#
#    The limits are deliberately wide. They catch real measurement errors (a pH
#    of 999999, an SpO2 of 20000) but not rare extreme values that are
#    medically real. All limits apply before any analysis, to all stays alike,
#    and do not depend on any result.
# ===========================================================================
GRENZEN = {
    "heart_rate":        (20, 250),    # beats/min
    "respiratory_rate":  (4, 60),      # breaths/min
    "bp_systolic":       (40, 250),    # mmHg
    "bp_diastolic":      (10, 200),    # mmHg
    "bp_mean":           (20, 220),    # mmHg
    "oxygen_saturation": (50, 100),    # percent (above 100 is physically impossible)
    "temperature":       (25, 45),     # degrees Celsius (core)
    "fio2":              (0.21, 1.0),  # fraction (0.21 = room air, 1.0 = pure O2)
    "glucose":           (10, 1000),   # mg/dL
    "ph":                (6.5, 8.0),   # blood pH (physiologically narrow)
    "weight":            (20, 400),    # kg (adults)
    "height":            (120, 230),   # cm (official MIMIC concept measurement/height.sql)
    "gcs_total":         (3, 15),      # GCS scale (minimum 3, maximum 15)
}


def fahrenheit_zu_celsius(temp_f):
    """Convert a temperature from Fahrenheit to Celsius: (F - 32) * 5/9."""
    return (temp_f - 32.0) * 5.0 / 9.0


# all item IDs that are needed from chartevents (the variables and the GCS components)
ALLE_ITEMIDS = list(ITEMID_MAPPING.keys()) + list(GCS_COMPONENTS.keys())
