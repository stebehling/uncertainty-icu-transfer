"""
figures.py: draws the three figures on single hospitals from the tables of hospitals.py.

What it is for
    deferral           deferral curves of the single hospitals and their median, one panel
                       per model architecture (panels d-f of the deferral figure)
    class positions    position of non-survivors and survivors in the representation of the
                       model, for eICU-CRD as a whole and for each hospital, on two axes that
                       are the same in every panel
    hospitals          cohort separation, change in discrimination and position of the
                       hospitals, five panels with Spearman correlations
    The numbers of the figures in the article are set in config.FIGURE_NUMBERS.
    The script only draws. Every value comes from the tables, so it needs no PhysioNet data.
Reads
    hospital_metrics.csv, hospital_deferral.csv, hospital_positions.csv,
    hospital_class_positions.csv, hospital_correlations.csv
    from config.HOSPITALS if a run has written them, else from results/09_hospitals of
    this package (the values of the manuscript). --tables DIR names another folder.
Writes
    config.FIGURES (07_abbildungen) or --out DIR: the three figures, each as .png (300 dpi)
    and .pdf. config.figure_file() builds the file names from the figure numbers.
Checks
    Every table has the expected columns, and every hospital occurs in every table.
How to run
    python figures.py                 (a few seconds)
    python figures.py --tables results/09_hospitals --out my_figures

The figures show the same values as the figures of the manuscript. The class positions are
drawn with the layout of the manuscript; in the other two figures, fonts, spacing and line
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

VERSION = "2.0 / 2026-12-17"
ALL_EICU, INTERNAL_TEST, HOSPITAL_MEDIAN = "eICU_all", "MIMIC_internal_test", "hospitals_median"
MM = 1.0 / 25.4                       # millimetres to inches
WIDTH = 180 * MM                      # full page width of the journal
BLUE, ORANGE, PURPLE = "#2c6fbb", "#eb6834", "#8e44ad"
DARK, GREY, GRID, AXIS = "#52514e", "#898781", "#e1e0d9", "#898781"
RHO, MINUS, DASH = chr(961), chr(8722), chr(8211)     # Greek rho, minus sign, en dash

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
          "hospital_class_positions.csv", "hospital_correlations.csv")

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
    """Read the five tables and check that they belong together. Returns a dict of frames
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
        "hospital_correlations": ["architecture", "x", "y", "spearman_rho", "ci95_low", "ci95_high"],
    }
    for name, columns in needed.items():
        lacking = [c for c in columns if c not in t[name].columns]
        if lacking:
            abort(f"{name}.csv lacks the columns {lacking}")
    special = {ALL_EICU, INTERNAL_TEST, HOSPITAL_MEDIAN}
    hospitals = sorted(set(t["hospital_metrics"]["unit"]) - special)
    for name, column in (("hospital_deferral", "unit"), ("hospital_positions", "unit"), ("hospital_class_positions", "panel")):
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


def figure_hospitals(t, out):
    """Five scatter panels, one point per hospital (means over the ten seed models).
    a, b: cohort separation by predictive entropy and by representation density, against
    the change in discrimination (a) and against the shift along w (b).
    c-e: change in discrimination against the class distance along w (c), the shift
    orthogonal to w (d) and the shift along w (e). Filled markers: the 95% interval of the
    hospital's AUROC lies entirely below the AUROC of the internal test set."""
    positions = t["hospital_positions"]
    architecture = positions["architecture"].iloc[0]
    mean = positions[(positions["architecture"] == architecture) & (positions["seed"] == "mean")].set_index("unit")
    metrics = t["hospital_metrics"][t["hospital_metrics"]["architecture"] == architecture].set_index("unit")
    hospitals = [u for u in metrics.index if u not in (ALL_EICU, INTERNAL_TEST)]
    m, p, corr = metrics.loc[hospitals], mean.loc[hospitals], t["hospital_correlations"]
    change, below = m["auroc_minus_internal_test"], (m["auroc_interval_below_internal_test"] == "yes").to_numpy()

    fig = plt.figure(figsize=(WIDTH, 140 * MM))
    grid = fig.add_gridspec(2, 6, left=0.085, right=0.99, top=0.955, bottom=0.115, hspace=0.50, wspace=1.05)
    a = fig.add_subplot(grid[0, 0:3])
    b = fig.add_subplot(grid[0, 3:6], sharey=a)
    c = fig.add_subplot(grid[1, 0:2])
    d = fig.add_subplot(grid[1, 2:4], sharey=c)
    e = fig.add_subplot(grid[1, 4:6], sharey=c)
    box = dict(facecolor="white", edgecolor="none", pad=1.0)

    # a and b: cohort separation of each hospital, two uncertainty measures
    for ax, x, x_name in ((a, change, "auroc_minus_internal_test"), (b, p["shift_along_w"], "shift_along_w")):
        ax.scatter(x, m["cohort_separation_entropy"], s=11, color=BLUE, edgecolor="white", linewidth=0.4, zorder=3)
        ax.scatter(x, m["cohort_separation_density"], s=11, color=PURPLE, marker="^", edgecolor="white", linewidth=0.4, zorder=3)
        ax.axhline(0.5, color=AXIS, linewidth=0.6, linestyle="--", zorder=2)
        ax.axvline(0.0, color=AXIS, linewidth=0.6, linestyle="--" if ax is a else ":", zorder=2)
        first, second = (x_name, "cohort_separation_entropy"), (x_name, "cohort_separation_density")
        ax.text(0.02, 0.975, rho_text(corr, architecture, *first, prefix="Entropy: ") + "\n"
                + rho_text(corr, architecture, *second, prefix="Density: "),
                transform=ax.transAxes, va="top", ha="left", fontsize=6, bbox=box, zorder=6)
        style(ax)
    a.set_title("Uncertainty and loss of discrimination", loc="left")
    b.set_title("Uncertainty and shift along w", loc="left")
    a.set_xlabel("Change in discrimination\n(AUROC, hospital minus internal test set)")
    b.set_xlabel("Shift of the hospital along w\n(pooled within-class s.d.; mean of ten models)")
    a.set_ylabel("Cohort separation of the hospital\n(AUROC for hospital versus internal test patients; 0.5 = chance)", fontsize=5.5)
    top = max(m["cohort_separation_entropy"].max(), m["cohort_separation_density"].max())
    bottom = min(m["cohort_separation_entropy"].min(), m["cohort_separation_density"].min())
    a.set_ylim(bottom - 0.02, top + 0.065)             # room for the two text lines

    # c to e: change in discrimination against three measures of position
    panels = ((c, "class_distance_along_w", "Class distance and loss of discrimination",
               "Distance between non-survivors and survivors along w\n(pooled within-class s.d.; mean of ten models)"),
              (d, "shift_orthogonal_to_w", "Orthogonal shift and loss of discrimination",
               "Shift of the hospital orthogonal to w\n(pooled within-class s.d.; mean of ten models)"),
              (e, "shift_along_w", "Shift along w and loss of discrimination",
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
    c.set_ylabel("Change in discrimination\n(AUROC, hospital minus internal test set)")
    c.set_ylim(change.min() - 0.012, change.max() + 0.035)
    if INTERNAL_TEST in mean.index and np.isfinite(mean.loc[INTERNAL_TEST, "class_distance_along_w"]):
        reference = float(mean.loc[INTERNAL_TEST, "class_distance_along_w"])
        c.axvline(reference, ymax=0.86, color=DARK, linewidth=0.6, linestyle=":", zorder=2)
        c.text(reference, 0.02, "internal test set ", transform=c.get_xaxis_transform(), rotation=90,
               ha="right", va="bottom", fontsize=5)
    e.axvline(0.0, ymax=0.86, color=DARK, linewidth=0.6, linestyle=":", zorder=2)
    for ax in (b, d, e):
        ax.tick_params(labelleft=True)
    for ax, text, dx in ((a, "a", -0.19), (b, "b", -0.19), (c, "c", -0.30), (d, "d", -0.17), (e, "e", -0.17)):
        letter(ax, text, dx=dx)

    def group(y, text, handles):
        fig.text(0.085, y, text, fontsize=6, fontweight="bold", va="center")
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.115, y), ncol=2, frameon=False, handletextpad=0.3)
    group(0.532, "a, b", [
        Line2D([], [], color=BLUE, marker="o", markersize=3.5, linestyle="none", label="Predictive entropy (single model)"),
        Line2D([], [], color=PURPLE, marker="^", markersize=3.5, linestyle="none", label="Representation density")])
    group(0.022, f"c{DASH}e", [
        Line2D([], [], color=DARK, marker="o", markersize=3.5, linestyle="none", label="AUROC below internal test set (95% CI)"),
        Line2D([], [], color=DARK, marker="o", markersize=3.5, markerfacecolor="white", linestyle="none", label="AUROC not below")])
    save(fig, out, config.figure_file("hospitals"))


def main(argv=None):
    """Read the tables and draw the three figures. Returns 0 on success."""
    own = config.HOSPITALS if (config.HOSPITALS / TABLES[0]).is_file() else config.PACKAGE_DIR / "results" / "09_hospitals"
    ap = argparse.ArgumentParser(description=f"Draw {config.figure_label('deferral', 'd-f')}, {config.figure_label('class_positions')} "
                                 f"and {config.figure_label('hospitals')} from the hospital tables.")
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
