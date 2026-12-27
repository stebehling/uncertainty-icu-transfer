"""
figures.py: draws the four figures on single hospitals from the tables of hospitals.py.

What it is for
    deferral           deferral curves of the single hospitals and their median, one panel
                       per model architecture (panels d-f of the deferral figure)
    class positions    position of non-survivors and survivors in the representation of the
                       model, for eICU-CRD as a whole and for each hospital, on two axes that
                       are the same in every panel
    hospitals          cohort separation against the change in discrimination and against
                       the shift along the decision direction w (panels a, b); errors by
                       class against the same shift, without deferral and after deferral
                       (panels c, d); with Spearman correlations
    loss of            change in discrimination against the class distance along w, the shift
    discrimination     orthogonal to w and the shift along w, three panels
    The numbers of the figures in the article are set in config.FIGURE_NUMBERS.
    The script only draws. Every value comes from the tables, so it needs no PhysioNet data.
Reads
    hospital_metrics.csv, hospital_deferral.csv, hospital_positions.csv,
    hospital_class_positions.csv, hospital_errors_by_class.csv, hospital_correlations.csv
    from config.HOSPITALS if a run has written them, else from results/09_hospitals of
    this package (the values of the manuscript). --tables DIR names another folder.
Writes
    config.FIGURES (07_abbildungen) or --out DIR: the four figures, each as .png (300 dpi)
    and .pdf. config.figure_file() builds the file names from the figure numbers.
Checks
    Every table has the expected columns, and every hospital occurs in every table.
How to run
    python figures.py                 (a few seconds)
    python figures.py --tables results/09_hospitals --out my_figures

The figures show the same values as the figures of the manuscript. The class positions are
drawn with the layout of the manuscript; in the other three figures, fonts, spacing and line
widths can differ slightly from the published versions.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

VERSION = "2.1 / 2026-12-26"
ALL_EICU, INTERNAL_TEST, HOSPITAL_MEDIAN = "eICU_all", "MIMIC_internal_test", "hospitals_median"
MM = 1.0 / 25.4                       # millimetres to inches
WIDTH = 180 * MM                      # full page width of the journal
BLUE, ORANGE, PURPLE = "#2c6fbb", "#eb6834", "#8e44ad"
TEAL, CRIMSON, SQUARE_GREY = "#1a9e96", "#a3123f", "#878787"    # survivors, non-survivors, all patients
DARK, GREY, GRID, AXIS = "#52514e", "#898781", "#e1e0d9", "#898781"
RHO, MINUS, DASH = chr(961), chr(8722), chr(8211)     # Greek rho, minus sign, en dash
LEFT_ARROW, RIGHT_ARROW = chr(8592), chr(8594)

# ---- figure of the class positions: layout, sizes and colours of the manuscript
# Axis limits of the manuscript figure, the same in every panel. If the values of another run
# do not fit in, class_position_limits() widens them.
CLASS_LIMITS = {"x": (-2.488493, 3.002020), "y": (-2.611997, 2.297867)}
# Distances in millimetres, measured from the upper left corner of the page
CLASS_LAYOUT = {"width": 180.0, "height_max": 170.0, "columns": 7, "left": 9.5, "right": 1.5, "top": 0.8, "gap_x": 1.6, "gap_y": 1.0,
                "bottom": 15.6, "title_gap": 0.7, "title_line": 2.05, "title_head": 2.5, "x_label": 3.1, "y_label": 2.2, "legend": 6.4}
CLASS_LINES = 4                       # lines of text above each panel
CLASS_COLOURS = {"unit": "#2a78d6", "test": "#eb6834", "threshold": "#52514e", "grid": "#e1e0d9", "axis": "#898781", "text": "#0b0b0b"}
CLASS_STYLE = {"non-survivors": ("-", "D"), "survivors": ((0, (3.2, 2.0)), "o")}       # line and marker per class
DOTTED = (0, (1.0, 1.6))
CLASS_RC = {"font.size": 6.0, "axes.linewidth": 0.4, "axes.edgecolor": "#898781", "axes.labelcolor": "#0b0b0b", "xtick.color": "#898781",
            "ytick.color": "#898781", "xtick.labelcolor": "#0b0b0b", "ytick.labelcolor": "#0b0b0b", "text.color": "#0b0b0b",
            "xtick.major.width": 0.4, "ytick.major.width": 0.4, "xtick.major.size": 1.6, "ytick.major.size": 1.6, "xtick.major.pad": 1.4,
            "ytick.major.pad": 1.4, "xtick.labelsize": 5.0, "ytick.labelsize": 5.0, "legend.fontsize": 5.5, "grid.linewidth": 0.25,
            "grid.color": "#e1e0d9"}
TABLES = ("hospital_metrics.csv", "hospital_deferral.csv", "hospital_positions.csv",
          "hospital_class_positions.csv", "hospital_errors_by_class.csv", "hospital_correlations.csv")
# Errors by class (panels c and d of the correlation figure): columns of
# hospital_errors_by_class.csv without deferral; the columns after deferral end in AFTER.
# Each column comes with its word in the figure, its legend entry, colour and marker.
AFTER = "_at_20pct_deferred"
ERROR_SERIES = (("errors_share_of_patients", "all patients", "all patients (error rate)", SQUARE_GREY, "s"),
                ("false_alarms_share_of_survivors", "survivors", "survivors (false alarms)", TEAL, "o"),
                ("missed_deaths_share_of_non_survivors", "non-survivors", "non-survivors (missed deaths)", CRIMSON, "^"))

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6, "axes.titlesize": 7, "axes.labelsize": 6, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5,
    "legend.fontsize": 6, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 2, "axes.edgecolor": AXIS, "pdf.fonttype": 42,
})


def abort(message):
    """Print the message and stop with exit code 1."""
    print("ABORT: " + message)
    raise SystemExit(1)


def number(value, digits=2):
    """Format a number with a true minus sign, as in the manuscript."""
    text = f"{value:.{digits}f}"
    if float(text) == 0:
        text = text.lstrip("-")
    return text.replace("-", MINUS)


def style(ax):
    """Light grid behind the data, no top and right frame lines."""
    ax.grid(True, color=GRID, linewidth=0.4)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def letter(ax, text, dx=-0.19):
    """Bold panel letter above the upper left corner of the panel."""
    ax.text(dx, 1.03, text, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def save(fig, out, name):
    """Write the figure as PNG and PDF and close it."""
    for ending in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ending}", dpi=300)
    plt.close(fig)
    print(f"  written: {name}.png and .pdf")


def load_tables(folder):
    """Read the six tables and check that they belong together. Returns a dict of frames
    keyed by the file name without its ending."""
    missing = [n for n in TABLES if not (folder / n).is_file()]
    if missing:
        abort(f"tables missing in {folder}: {missing}")
    t = {n[:-4]: pd.read_csv(folder / n, dtype={"seed": str}) for n in TABLES}
    needed = {
        "hospital_metrics": ["architecture", "unit", "auroc", "auroc_minus_internal_test", "cohort_separation_entropy",
                             "cohort_separation_density", "auroc_interval_below_internal_test"],
        "hospital_deferral": ["architecture", "unit", "deferred_share", "remaining_errors_share"],
        "hospital_positions": ["architecture", "unit", "seed", "shift_along_w", "shift_orthogonal_to_w", "class_distance_along_w"],
        "hospital_class_positions": ["architecture", "seed", "panel", "cohort", "class", "mean_x", "mean_y", "var_x", "var_y", "cov_xy",
                                     "shift_on_common_axis"],
        "hospital_errors_by_class": ["architecture", "unit"] + [c + ending for c, *_ in ERROR_SERIES for ending in ("", AFTER)],
        "hospital_correlations": ["architecture", "x", "y", "spearman_rho", "ci95_low", "ci95_high"],
    }
    for name, columns in needed.items():
        lacking = [c for c in columns if c not in t[name].columns]
        if lacking:
            abort(f"{name}.csv lacks the columns {lacking}")
    special = {ALL_EICU, INTERNAL_TEST, HOSPITAL_MEDIAN}
    hospitals = sorted(set(t["hospital_metrics"]["unit"]) - special)
    for name, column in (("hospital_deferral", "unit"), ("hospital_positions", "unit"), ("hospital_class_positions", "panel"),
                         ("hospital_errors_by_class", "unit")):
        if sorted(set(t[name][column]) - special) != hospitals:
            abort(f"{name}.csv does not hold the same hospitals as hospital_metrics.csv")
    return t


# ------------------------------------------------- deferral curves of the hospitals
def figure_deferral_hospitals(t, out):
    """Deferral curves per hospital. Stays are deferred in descending order of the
    predictive entropy of the single model. The y-axis gives the errors that remain among
    the accepted stays as a share of all stays of the hospital."""
    curves = t["hospital_deferral"]
    architectures = list(dict.fromkeys(curves["architecture"]))
    fig, axes = plt.subplots(1, len(architectures), figsize=(WIDTH, 68 * MM), sharey=True)
    for ax, architecture, text in zip(axes, architectures, "def"):
        part = curves[curves["architecture"] == architecture]
        for unit, c in part.groupby("unit", sort=True):
            if unit != HOSPITAL_MEDIAN:
                ax.plot(c["deferred_share"], c["remaining_errors_share"], color=GREY, linewidth=0.35, alpha=0.9)
        median = part[part["unit"] == HOSPITAL_MEDIAN]
        ax.plot(median["deferred_share"], median["remaining_errors_share"], color=BLUE, linewidth=1.3)
        ax.axvline(0.20, color=DARK, linewidth=0.6, linestyle=":")
        ax.set_xlim(0, 1)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("share of patients deferred")
        ax.set_title(architecture)
        style(ax)
        letter(ax, text, dx=0.0)
    axes[0].set_ylabel("remaining errors\n(share of the hospital's patients)")
    n = curves.loc[curves["unit"] != HOSPITAL_MEDIAN, "unit"].nunique()
    handles = [Line2D([], [], color=GREY, linewidth=0.5, label="one hospital (predictive entropy)"),
               Line2D([], [], color=BLUE, linewidth=1.3, label=f"median of the {n} hospitals"),
               Line2D([], [], color=DARK, linewidth=0.6, linestyle=":", label="20% deferred")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=0.09, right=0.985, top=0.90, bottom=0.27, wspace=0.10)
    save(fig, out, config.figure_file("deferral", "def") + "_hospitals")


# ------------------------------------------- classes in the representation, per hospital
def ellipse_of(row):
    """One-standard-deviation ellipse of a point cloud from its mean and covariance.
    Returns (centre, width, height, angle in degrees)."""
    cov = np.array([[row["var_x"], row["cov_xy"]], [row["cov_xy"], row["var_y"]]])
    values, vectors = np.linalg.eigh(cov)                   # ascending eigenvalues
    angle = math.degrees(math.atan2(vectors[1, 1], vectors[0, 1]))
    return (row["mean_x"], row["mean_y"]), 2 * math.sqrt(values[1]), 2 * math.sqrt(values[0]), angle


def class_position_limits(classes, axis):
    """Limits of the x- or y-axis: those of the manuscript, or wider (4 % margin) if an
    ellipse of the given table would reach beyond them."""
    low, high = CLASS_LIMITS[axis]
    sd = np.sqrt(classes["var_" + axis])
    bottom, top = float((classes["mean_" + axis] - sd).min()), float((classes["mean_" + axis] + sd).max())
    margin = 0.04 * (top - bottom)
    return (low if bottom >= low else bottom - margin), (high if top <= high else top + margin)


def draw_classes(ax, part):
    """One panel: the decision threshold, then the two classes of the internal test set
    (open markers), then the two classes of the panel's own stays (filled)."""
    ax.axvline(float(part.loc[part["cohort"] == "decision threshold", "mean_x"].iloc[0]), color=CLASS_COLOURS["threshold"], linewidth=0.5,
               linestyle=DOTTED, zorder=1)
    for group in ("test", "unit"):
        colour = CLASS_COLOURS[group]
        rows = part[(part["cohort"] == INTERNAL_TEST) == (group == "test")].set_index("class")
        for name in ("survivors", "non-survivors"):
            line, marker = CLASS_STYLE[name]
            centre, width, height, angle = ellipse_of(rows.loc[name])
            if group == "unit":
                ax.add_patch(Ellipse(centre, width, height, angle=angle, facecolor=colour, alpha=0.13, edgecolor="none", zorder=2))
            ax.add_patch(Ellipse(centre, width, height, angle=angle, facecolor="none", edgecolor=colour, linewidth=0.6, linestyle=line, zorder=3))
            ax.plot([centre[0]], [centre[1]], linestyle="none", marker=marker, markersize=2.4, markerfacecolor=colour if group == "unit" else "white",
                    markeredgecolor=colour, markeredgewidth=0.5, zorder=4 if group == "test" else 5)
    ax.grid(color=CLASS_COLOURS["grid"], linewidth=0.25, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def figure_class_positions(t, out):
    """Non-survivors and survivors in the representation. One panel for eICU-CRD as a whole
    and one per hospital, ordered by the AUROC of the hospital from lowest to highest.
    Horizontal axis: the decision direction w. Vertical axis: the first principal axis of all
    eICU-CRD stays after the part along w is removed (hospitals.common_axis). Both axes are
    the same in every panel. The lines above a panel give the AUROC (mean over the ten seed
    models) and the shift of the mean orthogonal to w, in units of the pooled within-class
    standard deviation: "own axis" along the direction in which this hospital is displaced,
    "y-axis" along the vertical axis of the figure."""
    table = t["hospital_class_positions"]
    architecture, seed = table["architecture"].iloc[0], table["seed"].iloc[0]
    metrics = t["hospital_metrics"][t["hospital_metrics"]["architecture"] == architecture].set_index("unit")
    positions = t["hospital_positions"]
    positions = positions[(positions["architecture"] == architecture) & (positions["seed"] == seed)].set_index("unit")
    on_axis = table[table["cohort"] == table["panel"]].groupby("panel")["shift_on_common_axis"].first()
    hospitals = [u for u in metrics.index if u not in (ALL_EICU, INTERNAL_TEST)]
    panels = [ALL_EICU] + sorted(hospitals, key=lambda u: (metrics.loc[u, "auroc"], u))
    classes = table[table["cohort"] != "decision threshold"]
    xlim, ylim = class_position_limits(classes, "x"), class_position_limits(classes, "y")

    # size of a panel: as wide as the columns allow; narrower if the page would get too high
    L, columns = CLASS_LAYOUT, CLASS_LAYOUT["columns"]
    rows = math.ceil(len(panels) / columns)
    ratio = (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])       # one unit is equally long on both axes
    title = L["title_gap"] + (CLASS_LINES - 1) * L["title_line"] + L["title_head"]
    step = (L["width"] - L["left"] - L["right"]) / columns
    width = step - L["gap_x"]
    height = width * ratio
    fixed = L["top"] + rows * title + (rows - 1) * L["gap_y"] + L["bottom"]
    if fixed + rows * height > L["height_max"]:
        height = (L["height_max"] - fixed) / rows
        width = height / ratio
    page = fixed + rows * height

    with plt.rc_context(CLASS_RC):
        fig = plt.figure(figsize=(L["width"] * MM, page * MM))

        def put(x, y, text, **style_):
            return fig.text(x / L["width"], 1.0 - y / page, text, **style_)

        for i, panel in enumerate(panels):
            row, column = divmod(i, columns)
            x0 = L["left"] + column * step
            y0 = L["top"] + row * (title + height + L["gap_y"]) + title
            ax = fig.add_axes([x0 / L["width"], 1.0 - (y0 + height) / page, width / L["width"], height / page])
            draw_classes(ax, table[table["panel"] == panel])
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.xaxis.set_major_locator(MultipleLocator(2.0))
            ax.yaxis.set_major_locator(MultipleLocator(2.0))
            ax.tick_params(length=1.6, width=0.4, labelsize=5.0, pad=1.4, labelleft=(column == 0), labelbottom=(i + columns >= len(panels)))
            lines = ["eICU-CRD as a whole" if panel == ALL_EICU else panel, f"AUROC {metrics.loc[panel, 'auroc']:.3f}", "orthogonal shift (s.d.)",
                     f"own axis {number(positions.loc[panel, 'shift_orthogonal_to_w'])}, y-axis {number(on_axis[panel])}"]
            for j, text in enumerate(reversed(lines)):
                first = j == CLASS_LINES - 1
                put(x0, y0 - L["title_gap"] - j * L["title_line"], text, fontsize=6.0 if first else 5.0, fontweight="bold" if first else "normal",
                    ha="left", va="bottom")
        below = L["top"] + rows * (title + height) + (rows - 1) * L["gap_y"]
        middle = L["left"] + 0.5 * ((columns - 1) * step + width)
        put(middle, below + L["x_label"], "Position along the decision direction w (pooled within-class s.d.)", fontsize=6.0, ha="center", va="top")
        put(L["y_label"], L["top"] + 0.5 * (below - L["top"]),
            "Position along the first principal axis of eICU-CRD orthogonal to w (pooled within-class s.d.)", fontsize=6.0, ha="center", va="center",
            rotation=90)
        handles = []
        for group, text in (("unit", "Hospital or eICU-CRD as a whole"), ("test", "Internal test set (MIMIC-IV)")):
            colour = CLASS_COLOURS[group]
            for name in ("non-survivors", "survivors"):
                line, marker = CLASS_STYLE[name]
                handles.append(Line2D([0], [0], color=colour, linewidth=0.6, linestyle=line, marker=marker, markersize=2.4,
                                      markerfacecolor=colour if group == "unit" else "white", markeredgecolor=colour, markeredgewidth=0.5,
                                      label=f"{text}: {name}"))
        handles.append(Line2D([0], [0], color=CLASS_COLOURS["threshold"], linewidth=0.5, linestyle=DOTTED, label="Decision threshold"))
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(middle / L["width"], 1.0 - (below + L["legend"]) / page), ncol=3, frameon=False,
                   fontsize=5.5, handlelength=3.4, columnspacing=2.2, labelspacing=0.35, borderpad=0.0, borderaxespad=0.0)
        save(fig, out, config.figure_file("class_positions"))


# ------------------------------------------------- correlations across the hospitals
def rho_text(correlations, architecture, x, y, prefix=""):
    """Text line with a Spearman correlation and its interval, e.g. for the panel corner."""
    hit = correlations[(correlations["architecture"] == architecture) & (correlations["x"] == x) & (correlations["y"] == y)]
    if len(hit) != 1:
        abort(f"hospital_correlations.csv: {len(hit)} rows for {architecture}, {x}, {y} (expected 1)")
    r = hit.iloc[0]
    return (f"{prefix}Spearman {RHO} = {number(r['spearman_rho'])} "
            f"(95% CI {number(r['ci95_low'])} to {number(r['ci95_high'])})")


def hospital_values(t):
    """Values per hospital that the two correlation figures share: the architecture, the
    measures and the mean positions of the hospitals (rows in the same order) and the
    correlation table."""
    positions = t["hospital_positions"]
    architecture = positions["architecture"].iloc[0]
    mean = positions[(positions["architecture"] == architecture) & (positions["seed"] == "mean")].set_index("unit")
    metrics = t["hospital_metrics"][t["hospital_metrics"]["architecture"] == architecture].set_index("unit")
    hospitals = [u for u in metrics.index if u not in (ALL_EICU, INTERNAL_TEST)]
    return architecture, metrics.loc[hospitals], mean.loc[hospitals], mean, t["hospital_correlations"]


def risk_direction(ax):
    """Two notes under the x-axis of a panel that shows the shift along w: a hospital further
    to the right has higher predicted risks."""
    for x, side, text in ((0.0, "left", f"{LEFT_ARROW} lower predicted risk"), (1.0, "right", f"higher predicted risk {RIGHT_ARROW}")):
        ax.annotate(text, xy=(x, 0.0), xycoords="axes fraction", xytext=(0, -29.5), textcoords="offset points", ha=side, va="top", fontsize=6)


def legend_group(fig, y, text, handles):
    """Bold name of a group of panels with its legend entries, in one line at height y."""
    fig.text(0.083, y, text, fontsize=6, fontweight="bold", va="center")
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.106, y), ncol=len(handles), frameon=False, handletextpad=0.3)


def figure_hospitals(t, out):
    """Four scatter panels, one point per hospital (means over the ten seed models).
    a, b: cohort separation by predictive entropy and by representation density, against
    the change in discrimination (a) and against the shift along w (b).
    c, d: misclassified patients who were not deferred, against the shift along w, without
    deferral (c) and after deferral of the 20% with the highest predictive entropy (d):
    false alarms as a percentage of all survivors of the hospital, missed deaths as a
    percentage of all its non-survivors, and both together as a percentage of all its
    patients. The rates are whole percent, as hospital_errors_by_class.csv holds them."""
    architecture, m, p, _, corr = hospital_values(t)
    errors = t["hospital_errors_by_class"]
    errors = errors[errors["architecture"] == architecture].set_index("unit").loc[m.index]
    change, shift = m["auroc_minus_internal_test"], p["shift_along_w"]

    fig = plt.figure(figsize=(WIDTH, 142 * MM))
    a = fig.add_axes([0.083, 0.615, 0.393, 0.352])
    b = fig.add_axes([0.593, 0.615, 0.393, 0.352], sharey=a)
    c = fig.add_axes([0.083, 0.123, 0.393, 0.352])
    d = fig.add_axes([0.593, 0.123, 0.393, 0.352], sharey=c)
    box = dict(facecolor="white", edgecolor="none", pad=1.0)

    # a and b: cohort separation of each hospital, two uncertainty measures
    for ax, x, x_name in ((a, change, "auroc_minus_internal_test"), (b, shift, "shift_along_w")):
        ax.scatter(x, m["cohort_separation_entropy"], s=11, color=BLUE, edgecolor="white", linewidth=0.4, zorder=3)
        ax.scatter(x, m["cohort_separation_density"], s=11, color=PURPLE, marker="^", edgecolor="white", linewidth=0.4, zorder=3)
        ax.axhline(0.5, color=AXIS, linewidth=0.6, linestyle="--", zorder=2)
        ax.axvline(0.0, ymax=0.86, color=AXIS, linewidth=0.6, linestyle="--" if ax is a else ":", zorder=2)
        first, second = (x_name, "cohort_separation_entropy"), (x_name, "cohort_separation_density")
        ax.text(0.02, 0.975, rho_text(corr, architecture, *first, prefix="Entropy: ") + "\n"
                + rho_text(corr, architecture, *second, prefix="Density: "),
                transform=ax.transAxes, va="top", ha="left", fontsize=6, bbox=box, zorder=6)
        style(ax)
    a.set_title("Uncertainty and loss of discrimination", loc="left")
    b.set_title("Uncertainty and shift along w", loc="left")
    a.set_xlabel("Change in discrimination\n(AUROC, hospital minus internal test set)")
    a.set_ylabel("Cohort separation of the hospital\n(AUROC for hospital versus internal test patients; 0.5 = chance)", fontsize=5.5)
    top = max(m["cohort_separation_entropy"].max(), m["cohort_separation_density"].max())
    bottom = min(m["cohort_separation_entropy"].min(), m["cohort_separation_density"].min())
    a.set_ylim(bottom - 0.02, top + 0.065)             # room for the two text lines

    # c and d: errors by class and of all patients, in percent
    highest = 0.0
    for ax, ending, title in ((c, "", "Errors by class without deferral"), (d, AFTER, "Errors by class after deferring 20%")):
        lines = []
        for column, word, _, colour, marker in ERROR_SERIES:
            rate = 100.0 * errors[column + ending]
            highest = max(highest, float(rate.max()))
            behind = column == ERROR_SERIES[0][0]       # all patients: smaller, behind the two classes
            ax.scatter(shift, rate, s=6 if behind else 11, color=colour, marker=marker, edgecolor="white", linewidth=0.3 if behind else 0.4,
                       zorder=3 if behind else 4, clip_on=False)
            lines.append((word, rho_text(corr, architecture, "shift_along_w", column + ending, prefix=f"{word}: ")))
        # text lines in the order survivors, non-survivors, all patients
        ax.text(0.02, 0.975, "\n".join(text for _, text in lines[1:] + lines[:1]), transform=ax.transAxes, va="top", ha="left", fontsize=6,
                bbox=box, zorder=6)
        ax.axvline(0.0, ymax=0.83, color=AXIS, linewidth=0.6, linestyle=":", zorder=2)
        ax.set_title(title, loc="left")
        style(ax)
    c.set_ylim(0.0, highest + 17.5)                    # room for the three text lines
    c.set_ylabel("Misclassified, not deferred\n(% of the hospital's survivors, non-survivors or all patients;\nmean of ten models)", fontsize=5.5)
    for ax in (b, c, d):
        ax.set_xlabel("Shift of the hospital along w\n(pooled within-class s.d.; mean of ten models)")
        risk_direction(ax)
    for ax in (b, d):
        ax.tick_params(labelleft=True)
    for ax, text in ((a, "a"), (b, "b"), (c, "c"), (d, "d")):
        letter(ax, text, dx=-0.19)
    legend_group(fig, 0.536, "a, b", [
        Line2D([], [], color=BLUE, marker="o", markersize=3.5, linestyle="none", label="Predictive entropy (single model)"),
        Line2D([], [], color=PURPLE, marker="^", markersize=3.5, linestyle="none", label="Representation density")])
    legend_group(fig, 0.019, "c, d", [Line2D([], [], color=colour, marker=marker, markersize=2.6 if marker == "s" else 3.5, linestyle="none", label=label)
                                      for _, _, label, colour, marker in ERROR_SERIES[1:] + ERROR_SERIES[:1]])
    save(fig, out, config.figure_file("hospitals"))


def figure_loss_of_discrimination(t, out):
    """Three scatter panels, one point per hospital (means over the ten seed models): the
    change in discrimination against the class distance along w (a), the shift orthogonal
    to w (b) and the shift along w (c). Filled markers: the 95% interval of the hospital's
    AUROC lies entirely below the AUROC of the internal test set."""
    architecture, m, p, mean, corr = hospital_values(t)
    change, below = m["auroc_minus_internal_test"], (m["auroc_interval_below_internal_test"] == "yes").to_numpy()

    fig = plt.figure(figsize=(WIDTH, 71.8 * MM))
    a = fig.add_axes([0.083, 0.239, 0.267, 0.696])
    b = fig.add_axes([0.401, 0.239, 0.267, 0.696], sharey=a)
    c = fig.add_axes([0.720, 0.239, 0.267, 0.696], sharey=a)
    box = dict(facecolor="white", edgecolor="none", pad=1.0)
    panels = ((a, "class_distance_along_w", "Class distance and loss of discrimination",
               "Distance between non-survivors and survivors along w\n(pooled within-class s.d.; mean of ten models)"),
              (b, "shift_orthogonal_to_w", "Orthogonal shift and loss of discrimination",
               "Shift of the hospital orthogonal to w\n(pooled within-class s.d.; mean of ten models)"),
              (c, "shift_along_w", "Shift along w and loss of discrimination",
               "Shift of the hospital along w\n(pooled within-class s.d.; mean of ten models)"))
    for ax, column, title, label in panels:
        ax.scatter(p[column][below], change[below], s=11, color=DARK, edgecolor="white", linewidth=0.4, zorder=3)
        ax.scatter(p[column][~below], change[~below], s=11, facecolor="white", edgecolor=DARK, linewidth=0.6, zorder=3)
        ax.axhline(0.0, color=AXIS, linewidth=0.6, linestyle="--", zorder=2)
        ax.text(0.03, 0.975, rho_text(corr, architecture, column, "auroc_minus_internal_test"),
                transform=ax.transAxes, va="top", ha="left", fontsize=6, bbox=box, zorder=6)
        ax.set_title(title, loc="left")
        ax.set_xlabel(label)
        style(ax)
    a.set_ylabel("Change in discrimination\n(AUROC, hospital minus internal test set)")
    a.set_ylim(change.min() - 0.012, change.max() + 0.035)
    if INTERNAL_TEST in mean.index and np.isfinite(mean.loc[INTERNAL_TEST, "class_distance_along_w"]):
        reference = float(mean.loc[INTERNAL_TEST, "class_distance_along_w"])
        a.axvline(reference, ymax=0.86, color=DARK, linewidth=0.6, linestyle=":", zorder=2)
        a.text(reference, 0.02, "internal test set ", transform=a.get_xaxis_transform(), rotation=90,
               ha="right", va="bottom", fontsize=5)
    c.axvline(0.0, ymax=0.86, color=DARK, linewidth=0.6, linestyle=":", zorder=2)
    for ax in (b, c):
        ax.tick_params(labelleft=True)
    for ax, text, dx in ((a, "a", -0.28), (b, "b", -0.165), (c, "c", -0.165)):
        letter(ax, text, dx=dx)
    legend_group(fig, 0.083, f"a{DASH}c", [
        Line2D([], [], color=DARK, marker="o", markersize=3.5, linestyle="none", label="AUROC below internal test set (95% CI)"),
        Line2D([], [], color=DARK, marker="o", markersize=3.5, markerfacecolor="white", linestyle="none", label="AUROC not below")])
    save(fig, out, config.figure_file("loss_of_discrimination"))


def main(argv=None):
    """Read the tables and draw the four figures. Returns 0 on success."""
    own = config.HOSPITALS if (config.HOSPITALS / TABLES[0]).is_file() else config.PACKAGE_DIR / "results" / "09_hospitals"
    ap = argparse.ArgumentParser(description=f"Draw {config.figure_label('deferral', 'd-f')}, {config.figure_label('class_positions')}, "
                                 f"{config.figure_label('hospitals')} and {config.figure_label('loss_of_discrimination')} from the hospital tables.")
    ap.add_argument("--tables", default=str(own), help="folder with the tables of hospitals.py "
                    "(default: the run folder if it has them, else results/09_hospitals of the package)")
    ap.add_argument("--out", default=str(config.FIGURES), help="output folder (default: config.FIGURES)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"figures.py  {VERSION}\n  tables: {args.tables}\n  output: {out}")
    tables = load_tables(Path(args.tables))
    figure_deferral_hospitals(tables, out)
    figure_class_positions(tables, out)
    figure_hospitals(tables, out)
    figure_loss_of_discrimination(tables, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
