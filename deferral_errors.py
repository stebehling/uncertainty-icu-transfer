"""
deferral_errors.py: shows which errors the deferral by predictive entropy captures, and gives the numbers per 100 patients.

What it is for
    The 20 % of patients with the highest predictive entropy are deferred to clinical review.
    Part 1 answers three questions for the external cohort (eICU-CRD): which share of the
    false alarms (flagged as at risk, survived) is among the deferred patients, which share
    of the missed deaths (not flagged, died) is among them, and what the errors that remain
    are made of. These are the shares named in the abstract and in the Results.
    Part 2 sorts the patients of the external cohort by predictive entropy into ten groups
    of equal size and gives, per group, the mean entropy and the share of all
    misclassifications.
    Part 3 turns both into the numbers of the figure "Deferral per 100 patients". That
    figure is a schematic that is set by hand; no script draws it.
Reads
    config.SIGNALS/scores_<family>_seed<n>.npz   (p_transfer, y_transfer; patient level,
                                                  stays on the local machine)
    config.REPORT/ebene3_natural.csv, ebene3_e14.csv   (only for the checks)
Writes
    config.APPENDIX/fehlerarten_deferral.csv   error types under deferral, one row per
                                               architecture (fehlerarten = error types)
    config.APPENDIX/entropie_dezile.csv        the ten groups, one row per architecture and
                                               group (entropie_dezile = entropy tenths)
    config.APPENDIX/<config.PER_100_TABLE>     the numbers of that schematic (its number in
                                               the article is part of the file name)
    Only summary values are written.
Checks
    Part 1: the misclassification rate equals the stored rate of the whole cohort, and the
    rate among the patients that are kept equals the stored risk at 80 % coverage (both
    within 0.001); deferred errors plus remaining errors give all errors.
    Part 2: the misclassification rate of groups 3 to 10 equals the stored risk at 80 %
    coverage (within 0.002); the rate over all groups equals the stored rate (within 0.001).
    If a check fails, nothing is written.
How to run
    python deferral_errors.py          (all three parts, in order)
    or through run_pipeline.py --deferral-errors / --all
    It runs after --signals, --evaluate and --levels, because it reads their outputs.

German names that stay in the code and in the output columns
    fehlerrate              misclassification rate at the threshold 0.1288
    risiko_akzeptiert       misclassification rate among the 80 % of patients that are kept
    anteil_fn_an_fehlern    share of missed deaths among all misclassifications
    fp_erfasst              share of the false alarms that is among the deferred patients
    fn_erfasst              share of the missed deaths that is among the deferred patients
    fn_anteil_verbleibend   share of missed deaths among the misclassifications that remain
    p_median_fn             median predicted risk of the missed deaths
    fn_unter_5              share of the missed deaths with a predicted risk below 5 %
    familie, gruppe         architecture, group (1 = the tenth with the highest entropy)
    entropie_mittel, entropie_min, entropie_max   mean, lowest and highest entropy of a group
    p_mittel                mean predicted risk of a group
    anteil_fehler           share of all misclassifications that falls into a group
"""
from __future__ import annotations

import csv
import os
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

SKRIPT_STAND = "2.0 / 2026-12-17"
# Folders of the run, as text. SIG holds the patient-level scores files, REP the summary
# tables of the evaluation, APP the tables this file writes.
SIG = str(config.SIGNALS)
REP = str(config.REPORT)
APP = str(config.APPENDIX)
# Pairs of the name in the tables and the name of the model family.
FAM = [(config.LABELS[f], f) for f in config.BASE_FAMILIES]
SEEDS = range(42, 52)
# TAU: classification threshold. EPS keeps the logarithm finite. ABDECKUNG and COVERAGE are
# the same number: the share of patients that is kept (0.8), so 20 % are deferred.
TAU, EPS, ABDECKUNG = config.THRESHOLD, 1e-7, config.COVERAGE
COVERAGE = config.COVERAGE
# Part 3 addresses the working directory as <RECOMPUTE>/<name>; see evaluate().
RECOMPUTE = str(config.ROOT.parent)
if list(SEEDS) != list(config.SEEDS):
    raise SystemExit("deferral_errors.SEEDS does not match config.SEEDS.")


def abbruch(t):
    """Stop the program with the message t (abbruch = abort)."""
    raise SystemExit("ABORT (fail-fast): " + t)


# ==========================================================================================
# Part 1: error types under deferral
# ------------------------------------------------------------------------------------------
# Definitions
#   error             the prediction at the threshold differs from the outcome
#   false alarm       an error on a patient who survived
#   missed death      an error on a patient who died
#   kept              the floor(0.8 n) patients with the lowest predictive entropy (stable
#                     sorting); the other patients are deferred
# All values are computed per trained model (seed) and then averaged over the ten seeds.
#
# Reads:    config.SIGNALS/scores_<family>_seed<n>.npz, config.REPORT/ebene3_e14.csv,
#           config.REPORT/ebene3_natural.csv
# Writes:   config.APPENDIX/fehlerarten_deferral.csv
# Checks:   A1 misclassification rate against ebene3_e14.csv (within 0.001)
#           A2 rate among the kept patients against ebene3_natural.csv (within 0.001)
#           A3 per seed: deferred errors + remaining errors = all errors
# ==========================================================================================


def je_seed(p, y):
    """Return the error types under deferral for one trained model (je_seed = per seed).
    p: predicted risks, y: outcomes (1 = died)."""
    yhat = (p > TAU).astype(int)
    y = y.astype(int)
    e = (yhat != y)
    fp, fn = e & (y == 0), e & (y == 1)
    pc = np.clip(p, EPS, 1 - EPS)
    h = -(pc * np.log(pc) + (1 - pc) * np.log(1 - pc))
    o = np.argsort(h, kind="stable")                  # most certain patients first
    k = int(np.floor(ABDECKUNG * len(p)))
    akzeptiert = np.zeros(len(p), bool)
    akzeptiert[o[:k]] = True
    zur = ~akzeptiert
    if (e & zur).sum() + (e & akzeptiert).sum() != e.sum():
        abbruch("A3: deferred errors and remaining errors do not add up to all errors.")
    return {"fehlerrate": e.mean(),
            "risiko_akzeptiert": e[akzeptiert].mean(),
            "anteil_fn_an_fehlern": fn.sum() / e.sum(),
            "fp_erfasst": (fp & zur).sum() / fp.sum(),
            "fn_erfasst": (fn & zur).sum() / fn.sum(),
            "fn_anteil_verbleibend": (fn & akzeptiert).sum() / max((e & akzeptiert).sum(), 1),
            "p_median_fn": float(np.median(p[fn])),
            "fn_unter_5": (fn & (p < 0.05)).sum() / fn.sum()}


def main_error_types(argv=None):
    print("=" * 78)
    print("ERROR TYPES when patients are deferred by predictive entropy")
    print(f"  script version: {SKRIPT_STAND}")
    print("=" * 78)
    e14 = pd.read_csv(os.path.join(REP, "ebene3_e14.csv"))
    e3 = pd.read_csv(os.path.join(REP, "ebene3_natural.csv"))
    zeilen, ok = [], True
    for name, fam in FAM:
        res = []
        for s in SEEDS:
            z = np.load(os.path.join(SIG, f"scores_{fam}_seed{s}.npz"))
            res.append(je_seed(np.asarray(z["p_transfer"], float).ravel(),
                               np.asarray(z["y_transfer"], float).ravel()))
        df = pd.DataFrame(res)
        soll_fr = float(e14[(e14.verfahren == "mc_mi") & (e14.familie == fam) & (e14.signal == "mi_gesamt")
                            & (e14.domaene == "transfer")].fehlerrate_voll.mean())
        soll_r80 = float(e3[(e3.familie == fam) & (e3.signal == "softmax_entropie")
                            & (e3.domaene == "transfer")].risiko80.mean())
        a1 = abs(df.fehlerrate.mean() - soll_fr) < 0.001
        a2 = abs(df.risiko_akzeptiert.mean() - soll_r80) < 0.001
        ok &= a1 and a2
        print(f"\n  {name}")
        print(f"    [{'PASS' if a1 else 'FAIL'}] A1  misclassification rate {df.fehlerrate.mean():.4f} vs {soll_fr:.4f}")
        print(f"    [{'PASS' if a2 else 'FAIL'}] A2  rate among the kept patients {df.risiko_akzeptiert.mean():.4f} vs {soll_r80:.4f}")
        for spalte, text in (("anteil_fn_an_fehlern", "share of missed deaths among all errors"),
                             ("fp_erfasst", "false alarms among the deferred"),
                             ("fn_erfasst", "missed deaths among the deferred"),
                             ("fn_anteil_verbleibend", "share of missed deaths among the remaining errors"),
                             ("p_median_fn", "median predicted risk of the missed deaths"),
                             ("fn_unter_5", "missed deaths with a predicted risk below 5 %")):
            print(f"    {text:<58} {100*df[spalte].mean():5.1f} %  [{100*df[spalte].min():.1f}; {100*df[spalte].max():.1f}]")
        z_ = df.mean().to_dict(); z_["familie"] = name
        zeilen.append(z_)
    if not ok:
        abbruch("A1/A2 failed -- not the same errors as in the stored tables, nothing written.")
    os.makedirs(APP, exist_ok=True)
    out = os.path.join(APP, "fehlerarten_deferral.csv")
    pd.DataFrame(zeilen).to_csv(out, index=False)
    t = pd.DataFrame(zeilen).set_index("familie")
    print("\n  Ranges over the three architectures:")
    for spalte, text in (("fp_erfasst", "false alarms among the deferred"), ("fn_erfasst", "missed deaths among the deferred"),
                         ("fn_anteil_verbleibend", "share of missed deaths among the remaining errors"),
                         ("p_median_fn", "median predicted risk of the missed deaths")):
        print(f"    {text:<52} {100*t[spalte].min():.1f} % to {100*t[spalte].max():.1f} %")
    print(f"\n  written: {out}  (the patient-level files stay on the local machine)")
    print("=" * 78)


# ==========================================================================================
# Part 2: entropy and errors per tenth of the external cohort
# ------------------------------------------------------------------------------------------
# The patients of the external cohort are sorted by predictive entropy, highest first, and
# cut into ten groups of equal size (group 1 = the 10 % with the highest entropy). Per group
# and architecture, averaged over the ten seeds: mean entropy (nats), lowest and highest
# entropy, mean predicted risk, misclassification rate at the threshold, and the share of all
# misclassifications that falls into the group.
#
# Reads:    config.SIGNALS/scores_<family>_seed<n>.npz, config.REPORT/ebene3_natural.csv,
#           config.REPORT/ebene3_e14.csv
# Writes:   config.APPENDIX/entropie_dezile.csv
# Checks:   A1 rate of groups 3 to 10 against the risk at 80 % coverage (within 0.002)
#           A2 rate over all groups against ebene3_e14.csv (within 0.001)
# Inside main_entropy_tenths the name je_seed is a list of per-seed results, not the
# function of Part 1.
# ==========================================================================================


def main_entropy_tenths(argv=None):
    print("=" * 78)
    print("ENTROPY TENTHS  external cohort")
    print(f"  script version: {SKRIPT_STAND}")
    print("=" * 78)
    e3 = pd.read_csv(os.path.join(REP, "ebene3_natural.csv"))
    e14 = pd.read_csv(os.path.join(REP, "ebene3_e14.csv"))
    zeilen, ok = [], True
    for name, fam in FAM:
        je_seed = []
        for s in SEEDS:
            z = np.load(os.path.join(SIG, f"scores_{fam}_seed{s}.npz"))
            p = np.asarray(z["p_transfer"], float).ravel()
            y = np.asarray(z["y_transfer"], float).ravel()
            e = ((p > TAU).astype(int) != y.astype(int)).astype(float)
            pc = np.clip(p, EPS, 1 - EPS)
            h = -(pc * np.log(pc) + (1 - pc) * np.log(1 - pc))
            o = np.argsort(-h, kind="stable")
            gruppen = np.array_split(o, 10)
            je_seed.append([(h[g].mean(), h[g].min(), h[g].max(), p[g].mean(), e[g].mean(),
                             e[g].sum() / max(e.sum(), 1)) for g in gruppen])
            # the values for the checks are taken from this list below
        m = np.array(je_seed).mean(axis=0)
        rest = np.mean([np.mean([je[k][4] for k in range(2, 10)]) for je in je_seed])
        r80 = float(e3[(e3.familie == fam) & (e3.signal == "softmax_entropie")
                       & (e3.domaene == "transfer")].risiko80.mean())
        gesamt = float(np.mean([np.mean([je[k][4] for k in range(10)]) for je in je_seed]))
        fr = float(e14[(e14.verfahren == "mc_mi") & (e14.familie == fam) & (e14.signal == "mi_gesamt")
                       & (e14.domaene == "transfer")].fehlerrate_voll.mean())
        a1, a2 = abs(rest - r80) < 0.002, abs(gesamt - fr) < 0.001
        ok &= a1 and a2
        print(f"\n  {name}")
        print(f"    [{'PASS' if a1 else 'FAIL'}] A1  rate of groups 3-10 {rest:.4f} vs risk at 80 % {r80:.4f}")
        print(f"    [{'PASS' if a2 else 'FAIL'}] A2  rate over all groups {gesamt:.4f} vs {fr:.4f}")
        print("    group   entropy (range)            mean p     error rate  share of all errors")
        for k, (hm, hlo, hhi, pm, er, an) in enumerate(m, 1):
            print(f"    {k:>2}      {hm:.3f} ({hlo:.3f}-{hhi:.3f})     {pm:.3f}      {er:.3f}       {an:.3f}")
            zeilen.append({"familie": name, "gruppe": k, "entropie_mittel": hm, "entropie_min": hlo,
                           "entropie_max": hhi, "p_mittel": pm, "fehlerrate": er, "anteil_fehler": an})
    if not ok:
        abbruch("a check failed, nothing written.")
    df = pd.DataFrame(zeilen)
    mittel = df.groupby("gruppe")[["entropie_mittel", "p_mittel", "fehlerrate", "anteil_fehler"]].mean()
    print("\n  Mean over the three architectures")
    print(mittel.round(3).to_string())
    os.makedirs(APP, exist_ok=True)
    df.to_csv(os.path.join(APP, "entropie_dezile.csv"), index=False)
    print(f"\n  written: {os.path.join(APP, 'entropie_dezile.csv')}")
    print("=" * 78)


# ==========================================================================================
# Part 3: the numbers of the schematic "Deferral per 100 patients"
# ------------------------------------------------------------------------------------------
# The schematic is set by hand. It shows two things.
#   Bars     per tenth of patients (Part 2): the mean entropy and the share of all
#            misclassifications, each as the mean over the three architectures. The figure
#            shows the entropy with two decimals and the shares as whole percent. The ten
#            shares are rounded by the largest-remainder method, so that they add up to 100.
#   Counts   patients per 100 (counts_per_100): misclassified = 100 x mean misclassification
#            rate; misclassified among the kept = 80 x mean misclassification rate among the
#            kept patients. Both are rounded once (half up). Misclassified among the deferred
#            is the difference, so the two parts add up.
# evaluate() also gives counts per error type, per 100 and per 350 patients. It rounds at every
# step (errors, then missed deaths, then the deferred part of each type), so a count per 100
# patients can differ by one from the count in the figure. These counts are not written here.
#
# Reads:    config.SIGNALS/scores_<family>_seed<n>.npz, config.APPENDIX/entropie_dezile.csv
# Writes:   config.APPENDIX/<config.PER_100_TABLE>
# Checks:   none of its own; Parts 1 and 2 must have run (their checks guard the inputs)
# ==========================================================================================


def half_up(x, decimals=0):
    """Round x half up to the given number of decimals. Returns an int for 0 decimals,
    else the number as text."""
    q = Decimal(1).scaleb(-decimals)
    v = Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP)
    return int(v) if decimals == 0 else str(v)


def largest_remainder(values, total=100):
    """Round shares of a whole to integers that sum to `total` (Hamilton, largest remainder):
    round every value down, then give the missing units to the largest remainders."""
    v = np.asarray(values, float)
    floor = np.floor(v).astype(int)
    missing = int(round(total - floor.sum()))
    order = np.argsort(-(v - floor), kind="stable")
    out = floor.copy()
    out[order[:missing]] += 1
    return [int(x) for x in out]


def family_fractions(sandbox, fam):
    """Return the means over the seeds for one model family: error rate, shares of the error
    types, and the shares among the deferred and the kept patients. The first argument is the
    working directory that holds rerun_natural/."""
    rows = []
    for s in SEEDS:
        z = np.load(os.path.join(sandbox, "rerun_natural", "05_signale", f"scores_{fam}_seed{s}.npz"))
        p, y = np.asarray(z["p_transfer"], float), np.asarray(z["y_transfer"], int)
        e = (p > TAU).astype(int) != y
        fa, md = e & (y == 0), e & (y == 1)
        pc = np.clip(p, EPS, 1 - EPS)
        h = -(pc * np.log(pc) + (1 - pc) * np.log(1 - pc))
        kept = np.zeros(len(p), bool)
        kept[np.argsort(h, kind="stable")[:int(np.floor(COVERAGE * len(p)))]] = True
        rows.append(dict(err=e.mean(), md_share_all=md.sum() / e.sum(), fp_captured=fa[~kept].sum() / fa.sum(),
                         fn_captured=md[~kept].sum() / md.sum(), err_kept=e[kept].mean(),
                         fa_share_review=fa[~kept].sum() / e[~kept].sum(),
                         md_share_remaining=md[kept].sum() / e[kept].sum()))
    return pd.DataFrame(rows).mean()


def evaluate(variant):
    """Return the numbers of the schematic for the working directory <RECOMPUTE>/<variant>:
    the counts per 100 patients ("per_100") and per 350 patients ("per_350"), the bars, the error
    rates, and the values per model family."""
    sandbox = os.path.join(RECOMPUTE, variant)
    per_family = {name: family_fractions(sandbox, fam) for name, fam in FAM}
    mean = pd.DataFrame(per_family).T.mean()
    res = {"per_family": per_family}
    for N, key in ((100, "per_100"), (350, "per_350")):
        total = half_up(N * mean.err)
        md = half_up(total * mean.md_share_all)
        fa = total - md
        rfa, rmd = half_up(fa * mean.fp_captured), half_up(md * mean.fn_captured)
        c = dict(total=total, md=md, fa=fa, review_fa=rfa, review_md=rmd, review=rfa + rmd)
        c.update(remaining=total - c["review"], remaining_md=md - rmd, remaining_fa=fa - rfa)
        res[key] = c
    dez = pd.read_csv(os.path.join(sandbox, "rerun_natural", "08_appendix", "entropie_dezile.csv"))
    g = dez[dez.familie.isin([f for f, _ in FAM])].groupby("gruppe")[["entropie_mittel", "anteil_fehler"]].mean()
    g = g.sort_index()
    shares = largest_remainder(100 * g.anteil_fehler.to_numpy())
    res["bars"] = [(half_up(r.entropie_mittel, 2), s) for (_, r), s in zip(g.iterrows(), shares)]
    res["bars_plain"] = [half_up(100 * r.anteil_fehler) for _, r in g.iterrows()]   # rounded half up, for comparison
    res["shares_exact"] = [float(r.anteil_fehler) for _, r in g.iterrows()]
    res["bars_double"] = [half_up(float(half_up(r.entropie_mittel, 3)), 2) for _, r in g.iterrows()]
    res["bars_exact"] = [float(r.entropie_mittel) for _, r in g.iterrows()]
    kept = [100 * per_family[n].err_kept for n, _ in FAM]
    allr = [100 * per_family[n].err for n, _ in FAM]
    res["rates"] = {"kept": f"{half_up(min(kept))}–{half_up(max(kept))}%", "all": f"{half_up(min(allr))}–{half_up(max(allr))}%"}
    return res


def counts_per_100(res):
    """Return three counts per 100 patients from the result of evaluate(): misclassified,
    misclassified among the deferred, misclassified among the kept. They come from the unrounded
    error rates, averaged over the three architectures."""
    rates = pd.DataFrame(res["per_family"]).T[["err", "err_kept"]].mean()
    total = half_up(100 * rates.err)
    kept = half_up(100 * COVERAGE * rates.err_kept)
    return total, total - kept, kept


def per_100_rows(res):
    """Return the header and the rows of config.PER_100_TABLE from the result of evaluate().
    The bars are written unrounded (four and two decimals); the note of each share row names
    the rounded shares that the figure shows."""
    (total, deferred, remaining), fam = counts_per_100(res), [n for n, _ in FAM]
    figure = config.figure_label("deferral_per_100_patients", word="Figure")
    shares = ", ".join(str(b[1]) for b in res["bars"])
    note_mean = "mean over " + ", ".join(fam) + " (ten seeds each)"
    note_share = f"unrounded; the figure shows the shares rounded by largest remainder ({shares} %)"
    rows = [(figure, "ranking bar", f"decile {i} (highest entropy first)", round(float(m), 4), "mean predictive entropy", note_mean)
            for i, m in enumerate(res["bars_exact"], start=1)]
    rows += [(figure, "ranking bar", f"decile {i} (highest entropy first)", round(100.0 * float(a), 2),
              "share of all misclassifications, %", note_share) for i, a in enumerate(res["shares_exact"], start=1)]
    # the ranges of the error rates, written with a plain hyphen and without the percent sign
    kept, alle = (res["rates"][k].replace(chr(8211), "-").rstrip("%") for k in ("kept", "all"))
    rows += [(figure, "text", "external cohort: misclassified per 100 patients", total, "patients of 100", f"about {total} of 100"),
             (figure, "text", "deferral of the 20 % most uncertain: misclassified among the deferred", deferred,
              f"patients of {total} misclassified", f"about {deferred} of {total}"),
             (figure, "text", "80 % remaining: misclassified among the remaining", remaining, f"patients of {total} misclassified",
              f"about {remaining} of {total}"),
             (figure, "text", "error rate among the remaining 80 %", kept, "%", f"compared with {alle} % across all patients")]
    pf = {name: {k: float(v) for k, v in res["per_family"][name].items()} for name in fam}
    rows += [(figure, "per family", f"{n}: false alarms among the reviewed errors", round(100.0 * pf[n]["fa_share_review"], 1), "%", "") for n in fam]
    rows += [(figure, "per family", f"{n}: missed deaths among the remaining errors", round(100.0 * pf[n]["md_share_remaining"], 1), "%", "") for n in fam]
    rows += [(figure, "per family", f"{n}: error rate all / kept 80 %", f"{100.0 * pf[n]['err']:.1f} / {100.0 * pf[n]['err_kept']:.1f}", "%", "")
             for n in fam]
    return ["figure", "element", "item", "value", "unit", "note"], rows


def main_per_100(argv=None):
    print("=" * 78)
    print(f"NUMBERS OF {config.figure_label('deferral_per_100_patients').upper()}  deferral per 100 patients")
    print(f"  script version: {SKRIPT_STAND}")
    print("=" * 78)
    if not os.path.exists(os.path.join(APP, "entropie_dezile.csv")):
        abbruch("entropie_dezile.csv is missing (Part 2 writes it).")
    res = evaluate(config.ROOT.name)
    header, rows = per_100_rows(res)
    out = os.path.join(APP, config.PER_100_TABLE)
    with open(out, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    total, deferred, remaining = counts_per_100(res)
    print(f"  per 100 patients: {total} misclassified, {deferred} of them among the deferred, {remaining} among the kept")
    print("  bars (mean entropy, share of all errors in %): " + ", ".join(f"{h} / {s}" for h, s in res["bars"]))
    print(f"\n  written: {out}")
    print("=" * 78)


def main(argv=None):
    """Run the three parts in order. Returns 0."""
    config.ensure_run_folders()
    for part in (main_error_types, main_entropy_tenths, main_per_100):
        rc = part([])
        if rc not in (None, 0):
            return int(rc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
