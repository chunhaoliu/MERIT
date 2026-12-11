"""Recreate Figures 2, 3, 5 and 6 of MERIT from the released derived statistics.

Panels are drawn at their printed size with aligned physical plot areas.
Insert PDFs without width/scale options and typeset panel captions with subfig.
Cases follow the fixed seed-42 rule in results/figure_cases.json without loading checkpoints.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.transforms import Bbox
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
# Blue, grey and red, each with its own line style; red and a solid line mark the main series.
BLUE, GREY, RED = "#1F4E9E", "#7F7F7F", "#C8102E"
LIGHT_BLUE, LIGHT_GREY, GRID = "#9DB4DC", "#D0D0D0", "#DDDDDD"
DASH, DASHDOT = (0, (4, 1.6)), (0, (5, 1.3, 1, 1.3))
OPEN = dict(markerfacecolor="white", markeredgewidth=.8)
METHODS = {"IMM": dict(color=BLUE, linestyle=DASH, linewidth=1.1, marker="s", markersize=3.2, **OPEN),
           "LSTM, isotropic": dict(color=GREY, linestyle=DASHDOT, linewidth=1.1, marker="^", markersize=3.4, **OPEN),
           "LSTM, MERIT": dict(color=RED, linestyle="-", linewidth=1.3, marker="o", markersize=3.2)}
FILLS = {"IMM": LIGHT_BLUE, "LSTM, isotropic": LIGHT_GREY, "LSTM, MERIT": RED}
PAGE_WIDTH, GUTTER = 6.80, .07  # IEEEtaes text width
EXPERIMENT_WIDTH, EXPERIMENT_HEIGHT = 2.22, 1.82


def style():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "mathtext.fontset": "stix",
                         "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
                         "pdf.fonttype": 42, "svg.fonttype": "none",
                         "axes.spines.top": True, "axes.spines.right": True, "axes.linewidth": .6,
                         "axes.edgecolor": "black", "axes.labelpad": 2,
                         "figure.facecolor": "white", "figure.frameon": False,
                         "axes.facecolor": "white", "axes.axisbelow": True,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": .4, "lines.dash_capstyle": "butt",
                         "legend.frameon": True, "legend.fancybox": False, "legend.framealpha": 1,
                         "legend.edgecolor": "black", "patch.linewidth": .5, "legend.fontsize": 9,
                         "legend.handlelength": 1.8, "legend.handletextpad": .45,
                         "legend.labelspacing": .25, "legend.borderaxespad": .45,
                         "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                         "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
                         "xtick.major.pad": 2, "ytick.major.pad": 2,
                         "xtick.major.width": .6, "ytick.major.width": .6,
                         "xtick.minor.width": .4, "ytick.minor.width": .4})


def save(fig, out, name, bbox=None):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches=bbox, pad_inches=0)


def panel_row(left=.44, n=3, width=EXPERIMENT_WIDTH, height=EXPERIMENT_HEIGHT):
    """Fixed physical rectangles leave room for ticks/labels within every PDF."""
    total = n * width + (n - 1) * GUTTER
    fig = plt.figure(figsize=(total, height))
    axes = [fig.add_axes([(i * (width + GUTTER) + left) / total, .35 / height,
                          (width - left - .08) / total, (height - .43) / height])
            for i in range(n)]
    return fig, axes


def save_panels(fig, out, name, width=EXPERIMENT_WIDTH):
    fig.canvas.draw()
    height = fig.get_figheight()
    for i in range(len(fig.axes)):
        letter = chr(97 + i)
        # Exclude the other panels' invisible off-page text from each PDF.
        for j, ax in enumerate(fig.axes):
            ax.set_visible(i == j)
        left = i * (width + GUTTER)
        save(fig, out, f"{name}_{letter}", Bbox.from_extents(left, 0, left + width, height))
    plt.close(fig)


def save_legend(handles, out, name):
    """One boxed row shared by the panels of a figure."""
    fig = plt.figure(figsize=(PAGE_WIDTH, .23))
    fig.legend(handles=handles, loc="center", ncol=len(handles), borderaxespad=0, borderpad=.3, columnspacing=1.4, handlelength=2.6)
    save(fig, out, f"{name}_legend")
    plt.close(fig)


def error_structure(out):
    summary = json.loads((RESULTS / "measurement/summary.json").read_text())
    pool = np.load(ROOT / "merit/residual_pool.npz")
    age = np.load(ROOT / "merit/ages_kbtp.npz")["changed_position_age_s"].ravel()
    fig, axes = panel_row()
    ax = axes[0]
    bins = np.linspace(-150, 150, 301)
    for key, color, line, label in (("along", RED, "-", "Along-track"), ("cross", BLUE, DASH, "Cross-track")):
        r = pool[key]
        density, edges = np.histogram(r, bins=bins, density=True)
        visible = (edges[:-1] >= -100) & (edges[1:] <= 100)
        shown = np.flatnonzero(visible)
        ax.stairs(np.maximum(density[visible], 1e-5), edges[shown[0]:shown[-1] + 2], baseline=None,
                  color=color, linestyle=line, linewidth=1.1, label=label)
    # Gaussian with the along-track scaled MAD: the measured tail lies far above it.
    r = pool["along"]; sd = 1.4826 * np.median(np.abs(r - np.median(r))); g = np.linspace(-100, 100, 401)
    ax.plot(g, np.exp(-.5 * (g / sd) ** 2) / (sd * np.sqrt(2 * np.pi)), color=GREY, linestyle=DASHDOT, linewidth=1.0, label="Gaussian")
    ax.set_yscale("log"); ax.set_xlabel("Position residual (m)"); ax.set_ylabel("Density")
    ax.set_xlim(-100, 100); ax.set_ylim(1e-5, 1e3)
    ax.set_yticks([1e-4, 1e-2, 1, 1e2])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.yaxis.set_major_formatter(matplotlib.ticker.LogFormatterMathtext(base=10))
    ax.set_xticks([-80, -40, 0, 40, 80])
    ax.legend(loc="upper left")
    ax = axes[1]
    lags = [1, 2, 3, 5, 10]
    measured = summary["raw"]["half10"]["along"]["acf_clipped"]
    ax.plot(lags, [measured[str(l)] for l in lags], color=RED, linewidth=1.2,
            marker="o", markersize=3.2, label="Measured")
    for key, color, line, marker, label in (("sigma25_rho0_half10", GREY, DASHDOT, "^", "White noise"),
                                            ("sigma25_rho0.8_half10", BLUE, DASH, "s", r"AR(1), $\rho=0.8$")):
        c = summary["calibration"][key]["acf_clipped"]
        ax.plot(lags, [c[str(l)] for l in lags], color=color, linestyle=line, linewidth=1.0,
                marker=marker, markersize=3.2, label=label, **OPEN)
    ax.set_xlabel("Lag (s)"); ax.set_ylabel("Residual autocorrelation"); ax.set_xticks(lags)
    ax.set_xlim(.5, 10.5); ax.set_ylim(-.5, .75); ax.set_yticks([-.4, 0, .4])
    ax.legend(loc="upper right")
    ax = axes[2]
    kagc = np.load(ROOT / "merit/ages_kagc.npz")["changed_position_age_s"].ravel()
    for a, color, line, label in ((age, BLUE, "-", "KBTP"), (kagc, GREY, DASHDOT, "KAGC")):
        x = np.sort(a)
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=color, linestyle=line, linewidth=1.1, label=label)
    ax.set_xscale("log"); ax.set_xlim(.05, 100); ax.set_ylim(0, 1.03); ax.set_xlabel("Displayed-position age (s)")
    ax.set_xticks([.1, 1, 10], labels=["0.1", "1", "10"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylabel("Cumulative fraction")
    ax.text(.4, .62, "KBTP", ha="right"); ax.text(16, .46, "KAGC")
    save_panels(fig, out, "fig_error")
    print("error c medians", np.median(age), np.median(kagc))


def results(out):
    z = np.load(RESULTS / "raw_eval_test_final/test_errors.npz")
    names = list(z["names"]); err = z["errors"]; strict = z["train_overlap_fraction"] < .1
    def get(n):
        return err[names.index(n)]

    width = (PAGE_WIDTH - 3 * GUTTER) / 4
    fig, axes = panel_row(left=.42, n=4, width=width, height=1.62)
    ax = axes[0]; h = np.arange(1, 31)
    iso, mer = get("iso direct")[strict].mean(0), get("merit direct")[strict].mean(0)
    with np.load(RESULTS / "imm/kbtp_test_errors.npz") as f:
        imm_kbtp = f["errors"]  # report-time IMM, tuned on KBTP validation
    track = imm_kbtp[strict].mean(0)
    for curve, label in ((track, "IMM"), (iso, "LSTM, isotropic"), (mer, "LSTM, MERIT")):
        ax.plot(h, curve, label=label, markevery=(4, 5), **METHODS[label])
    ax.set_xlabel("Prediction horizon (s)"); ax.set_ylabel("Displacement error (m)")
    ax.set_xticks([0, 10, 20, 30]); ax.set_xlim(0, 31); ax.set_ylim(0, 400)
    save_legend(ax.get_legend_handles_labels()[0], out, "fig_results")

    # (b) Moving strict-unseen windows grouped by the turn of the reference path.
    ax = axes[1]
    with np.load(RESULTS / "motion/kbtp_test.npz") as f:
        moving, turn = f["history_speed_mps"] >= 15, f["reference_turn_deg"]
    groups = [strict & moving & (turn >= lo) & (turn < hi) for lo, hi in ((0, 15), (15, 45), (45, np.inf))]
    for j, (e, label) in enumerate(((imm_kbtp, "IMM"), (get("iso direct"), "LSTM, isotropic"), (get("merit direct"), "LSTM, MERIT"))):
        ade = [e[g].mean() for g in groups]
        ax.bar(np.arange(3) + .27 * (j - 1), ade, .27, color=FILLS[label], edgecolor="black", linewidth=.5)
        print("turn groups", [int(g.sum()) for g in groups], np.round(ade, 1))
    ax.set_xticks([0, 1, 2], labels=["<15", "15\u201345", "\u226545"]); ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Reference turn (deg)"); ax.set_ylabel("ADE (m)"); ax.set_ylim(0, 250); ax.grid(False, axis="x")

    # (c) Second site: fraction of windows whose ADE exceeds a level, so the tail is visible.
    k = np.load(RESULTS / "kagc_eval_test/test_errors.npz")
    kn = list(k["names"]); ax = axes[2]
    with np.load(RESULTS / "imm/kagc_test_errors.npz") as f:
        imm = f["errors"]  # report-time IMM, tuned on KAGC validation
    for e, label in ((imm, "IMM"), (k["errors"][kn.index("iso direct")], "LSTM, isotropic"),
                     (k["errors"][kn.index("merit direct")], "LSTM, MERIT")):
        v = np.sort(e.mean(1))
        ax.step(v, 1 - np.arange(len(v)) / len(v), where="post", **{**METHODS[label], "marker": None})
        print("kagc P95", label, round(float(np.percentile(v, 95))))
    ax.axhline(.05, color="black", linewidth=.6, linestyle=":")
    ax.set_yscale("log"); ax.set_ylim(.01, 1.2); ax.set_xlim(0, 1800)
    ax.set_yticks([.01, .1, 1], labels=["0.01", "0.1", "1"])
    ax.set_xticks([0, 500, 1000, 1500])
    ax.set_xlabel("Window ADE (m)"); ax.set_ylabel("Exceedance fraction")

    # (d) Gain against history age, in quantile bins.
    ax = axes[3]; s = z["mean_staleness_s"]; day = z["day"]
    edges = np.quantile(s, [0, .2, .4, .6, .8, .95, 1])
    centers, gains, counts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (s >= lo) & (s <= hi)
        centers.append(np.median(s[m])); counts.append(m.sum())
        gains.append(100 * (1 - get("merit direct").mean(1)[m].mean() / get("iso direct").mean(1)[m].mean()))
    ax.plot(centers, gains, color="black", linewidth=1.0, marker="o", markersize=3.4, **OPEN)
    ax.set_xscale("log"); ax.set_xlabel("Mean position age (s)"); ax.set_ylabel("ADE reduction (%)")
    ax.set_xticks([.5, 1, 2, 4]); ax.set_xticklabels(["0.5", "1", "2", "4"]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(0, 25)
    save_panels(fig, out, "fig_results", width)
    print("staleness bins", np.round(centers, 2), "gain", np.round(gains, 1), "n", counts)


def influence(out):
    """Column-width panels: residual spread versus range and speed, and per-aircraft timing spread."""
    data = json.loads((RESULTS / "measurement/influence.json").read_text(encoding="utf-8"))
    width, height, left, right, bottom, top = 3.45, 1.35, .54, .08, .34, .05
    for letter, key, scale, xlabel in (("a", "residual_range", 1e-3, "Range from receiver (km)"),
                                       ("b", "residual_speed", 1, "Ground speed (m/s)")):
        fig = plt.figure(figsize=(width, height))
        ax = fig.add_axes([left / width, bottom / height, (width - left - right) / width, (height - bottom - top) / height])
        bins = data[key]["bins"]; x = np.array([b["median"] for b in bins]) * scale
        for comp, label, look in (("along", "Along-track", dict(color=RED, marker="o")),
                                  ("cross", "Cross-track", dict(color=BLUE, linestyle=DASH, marker="s", **OPEN))):
            ax.plot(x, [b[f"{comp}_mad"]["value"] for b in bins], linewidth=1.1, label=label, markersize=3, **look)
        if letter == "b":
            k = np.median([b["along_mad"]["value"] / b["median"] for b in bins]); v = np.linspace(20, 100, 81)
            ax.plot(v, k * v, color=GREY, linestyle=DASHDOT, linewidth=1.0, label=f"{k:.2f} s $\\times\\, v$")
            print("along MAD / speed", round(k, 3))
        ax.set_ylim(0, 25); ax.set_yticks([0, 5, 10, 15, 20])
        ax.set_xlabel(xlabel); ax.set_ylabel("MAD (m)")
        ax.set_xlim(*((20, 100) if letter == "b" else (0, 22)))
        if letter == "a":
            ax.set_xticks([0, 5, 10, 15, 20])
        else:
            ax.set_xticks([30, 40, 50, 60, 70, 80, 90])
        ax.legend(loc="upper left", ncol=2 if letter == "a" else 3, columnspacing=.7, handlelength=1.5, handletextpad=.35)
        save(fig, out, f"fig_influence_{letter}")
        plt.close(fig)
        print("influence", letter, np.round(x, 1))
    stamps = json.loads((RESULTS / "measurement/timestamps.json").read_text(encoding="utf-8"))
    spread, split = np.array(stamps["aircraft_timing_mad_s"]), stamps["aircraft_split_s"]
    height = 1.25
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([left / width, bottom / height, (width - left - right) / width, (height - bottom - top) / height])
    bins = np.arange(.04, .2801, .01)
    ax.hist(spread[spread < split], bins=bins, color=LIGHT_GREY, edgecolor="black", linewidth=.5, label=f"Below {split:.2f} s ({np.sum(spread < split)} aircraft)")
    ax.hist(spread[spread >= split], bins=bins, color=LIGHT_BLUE, edgecolor="black", linewidth=.5, label=f"Above {split:.2f} s ({np.sum(spread >= split)} aircraft)")
    ax.axvline(split, color="black", linestyle=":", linewidth=.9)
    ax.grid(False, axis="x"); ax.set_yticks([0, 10, 20, 30, 40]); ax.set_ylim(0, 42); ax.set_xlim(.04, .28); ax.set_xlabel(r"Per-aircraft timing spread, MAD$(e_\parallel/v)$ (s)"); ax.set_ylabel("Aircraft")
    ax.legend(loc="upper right")
    save(fig, out, "fig_influence_c")
    plt.close(fig)


def cases(out):
    """Turning strict-unseen windows at the quartiles of the gain over the IMM: plan view of each forecast."""
    data = np.load(RESULTS / "figure_cases.npz")
    history, ref = data["history_m"], data["reference_m"]
    paths = (("IMM", 9, data["imm_m"]), ("LSTM, isotropic", 7, data["iso_m"]), ("LSTM, MERIT", 5, data["merit_m"]))
    height, left, bottom, top = 1.80, .44, .35, .05
    fig = plt.figure(figsize=(PAGE_WIDTH, height))
    panel = (PAGE_WIDTH - 2 * GUTTER) / 3
    size = (panel - left - .08, height - bottom - top)
    for i in range(3):
        ax = fig.add_axes([(i * (panel + GUTTER) + left) / PAGE_WIDTH, bottom / height, size[0] / PAGE_WIDTH, size[1] / height])
        # Turn the final 10-s displacement to the right; both axes keep one scale.
        d = history[i, -1] - history[i, -11]; u = d / np.linalg.norm(d)
        turn = np.array([[u[0], -u[1]], [u[1], u[0]]]) / 1e3
        shown, ades = [history[i, -21:] @ turn, ref[i] @ turn], []
        ax.plot(*shown[0].T, color="black", linewidth=.6, marker="o", markersize=2.4,
                markerfacecolor="white", markeredgewidth=.6, label="Displayed history")
        ax.plot(*shown[1].T, color="black", linewidth=1.3, label="Reference")
        for label, first, path in paths:
            shown.append(path[i] @ turn)
            ax.plot(*shown[-1].T, label=label, markevery=(first, 10), **METHODS[label])
            ades.append(np.linalg.norm(path[i] - ref[i], axis=-1).mean())
        both = np.concatenate(shown); lo, hi = both.min(0), both.max(0); mid = (lo + hi) / 2
        half = max((hi - lo)[0] / 2, (hi - lo)[1] / 2 * size[0] / size[1]) * 1.08
        ax.set_xlim(mid[0] - half, mid[0] + half)
        ax.set_ylim(mid[1] - half * size[1] / size[0], mid[1] + half * size[1] / size[0])
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4))
        y = .42 if i == 0 else .94
        for k, line in enumerate(("ADE (m)", *(f"{n}: {v:.0f}" for n, v in zip(("IMM", "Isotropic", "MERIT"), ades)))):
            ax.text(.04, y - .095 * k, line, transform=ax.transAxes, va="top", fontsize=8)
        ax.set_xlabel("Along heading (km)"); ax.set_ylabel("Across (km)")
    save_legend(ax.get_legend_handles_labels()[0], out, "fig_cases")
    save_panels(fig, out, "fig_cases", panel)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/figures"), help="figure output directory")
    parser.add_argument("--only", nargs="+", choices=["error_structure", "influence", "results", "cases"], default=None)
    args = parser.parse_args()
    style()
    figures = {"error_structure": error_structure, "influence": influence,
               "results": results, "cases": cases}
    selected = args.only or tuple(figures)
    for name, draw in figures.items():
        if name in selected:
            draw(args.output)
            print("drew", name)


if __name__ == "__main__":
    main()
