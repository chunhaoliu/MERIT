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
# Okabe-Ito colors, with vermilion and a heavier stroke reserved for MERIT.
BLUE, MERIT, GREY = "#0072B2", "#D55E00", "#777777"
RESIDUAL = "#C00000"  # position residuals; blue is reserved for report timing
ISO, CROSS = "#7E2F8E", "#009E73"  # solid lines, separated by color
TIMING2 = "#56B4E9"  # second series of a timing panel; grey marks synthetic or fitted references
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
                         "axes.grid": False,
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
    """One frameless row shared by the panels of a figure."""
    fig = plt.figure(figsize=(PAGE_WIDTH, .17))
    fig.legend(handles=handles, loc="center", ncol=len(handles), frameon=False, borderaxespad=0, borderpad=0, columnspacing=1.8)
    save(fig, out, f"{name}_legend")
    plt.close(fig)


def error_structure(out):
    summary = json.loads((RESULTS / "measurement/summary.json").read_text())
    pool = np.load(ROOT / "merit/residual_pool.npz")
    age = np.load(ROOT / "merit/ages_kbtp.npz")["changed_position_age_s"].ravel()
    fig, axes = panel_row()
    ax = axes[0]
    bins = np.linspace(-150, 150, 301)
    for key, color, label in (("along", RESIDUAL, "Along-track"), ("cross", CROSS, "Cross-track")):
        r = pool[key]
        density, edges = np.histogram(r, bins=bins, density=True)
        visible = (edges[:-1] >= -100) & (edges[1:] <= 100)
        shown = np.flatnonzero(visible)
        ax.stairs(np.maximum(density[visible], 1e-5), edges[shown[0]:shown[-1] + 2], baseline=None,
                  color=color, linewidth=1.0, label=label)
    # Gaussian with the along-track scaled MAD: the measured tail lies far above it.
    r = pool["along"]; sd = 1.4826 * np.median(np.abs(r - np.median(r))); g = np.linspace(-100, 100, 401)
    ax.plot(g, np.exp(-.5 * (g / sd) ** 2) / (sd * np.sqrt(2 * np.pi)), color=GREY, linewidth=1.0, label="Gaussian")
    ax.set_yscale("log"); ax.set_xlabel("Position residual (m)"); ax.set_ylabel("Density")
    ax.set_xlim(-100, 100); ax.set_ylim(1e-5, 1e3)
    ax.set_yticks([1e-4, 1e-2, 1, 1e2])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.yaxis.set_major_formatter(matplotlib.ticker.LogFormatterMathtext(base=10))
    ax.get_xticklabels()[0].set_ha("left")
    ax.get_xticklabels()[-1].set_ha("right")
    ax.legend(loc="upper left")
    ax = axes[1]
    lags = [1, 2, 3, 5, 10]
    measured = summary["raw"]["half10"]["along"]["acf_clipped"]
    ax.plot(lags, [measured[str(l)] for l in lags], color=RESIDUAL, linewidth=1.2,
            marker="o", markersize=2.8, label="Measured")
    for key, color, label in (("sigma25_rho0_half10", GREY, "White noise"),
                              ("sigma25_rho0.8_half10", "black", r"AR(1), $\rho=0.8$")):
        c = summary["calibration"][key]["acf_clipped"]
        ax.plot(lags, [c[str(l)] for l in lags], color=color, linewidth=1.0, marker="o", markersize=2.8, label=label)
    ax.set_xlabel("Lag (s)"); ax.set_ylabel("Residual autocorrelation"); ax.set_xticks(lags)
    ax.set_xlim(.5, 10.5); ax.set_ylim(-.5, .75); ax.set_yticks([-.4, 0, .4])
    ax.legend(loc="upper right")
    ax = axes[2]
    kagc = np.load(ROOT / "merit/ages_kagc.npz")["changed_position_age_s"].ravel()
    for a, color, label in ((age, BLUE, "KBTP"), (kagc, TIMING2, "KAGC")):
        x = np.sort(a)
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=color, linewidth=1.1, label=label)
    ax.set_xscale("log"); ax.set_xlim(.05, 100); ax.set_ylim(0, 1.03); ax.set_xlabel("Displayed-position age (s)")
    ax.set_xticks([.1, 1, 10, 100], labels=["0.1", "1", "10", "100"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylabel("Cumulative fraction")
    ax.get_xticklabels()[-1].set_ha("right")
    ax.legend(loc="lower right", handlelength=1.1)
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
    for curve, label, color in ((track, "IMM", CROSS), (iso, "LSTM, isotropic", ISO), (mer, "LSTM, MERIT", MERIT)):
        ax.plot(h, curve, color=color, linewidth=1.3 if color == MERIT else 1.0, label=label)
    ax.set_xlabel("Prediction horizon (s)"); ax.set_ylabel("Displacement error (m)")
    ax.set_xticks([0, 10, 20, 30]); ax.set_xlim(0, 31); ax.set_ylim(0, None)
    save_legend(ax.get_legend_handles_labels()[0], out, "fig_results")

    # (b) Moving strict-unseen windows grouped by the turn of the reference path.
    ax = axes[1]
    with np.load(RESULTS / "motion/kbtp_test.npz") as f:
        moving, turn = f["history_speed_mps"] >= 15, f["reference_turn_deg"]
    groups = [strict & moving & (turn >= lo) & (turn < hi) for lo, hi in ((0, 15), (15, 45), (45, np.inf))]
    for j, (e, color) in enumerate(((imm_kbtp, CROSS), (get("iso direct"), ISO), (get("merit direct"), MERIT))):
        ade = [e[g].mean() for g in groups]
        ax.bar(np.arange(3) + .27 * (j - 1), ade, .25, color=color)
        print("turn groups", [int(g.sum()) for g in groups], np.round(ade, 1))
    ax.set_xticks([0, 1, 2], labels=["<15", "15\u201345", "\u226545"]); ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Reference turn (deg)"); ax.set_ylabel("ADE (m)"); ax.set_ylim(0, 250)

    # (c) Second site: fraction of windows whose ADE exceeds a level, so the tail is visible.
    k = np.load(RESULTS / "kagc_eval_test/test_errors.npz")
    kn = list(k["names"]); ax = axes[2]
    with np.load(RESULTS / "imm/kagc_test_errors.npz") as f:
        imm = f["errors"]  # report-time IMM, tuned on KAGC validation
    for e, label, color, lw in ((imm, "IMM (local)", CROSS, 1.0),
                                (k["errors"][kn.index("iso direct")], "LSTM, isotropic", ISO, 1.0),
                                (k["errors"][kn.index("merit direct")], "LSTM, MERIT", MERIT, 1.3)):
        v = np.sort(e.mean(1))
        ax.step(v, 1 - np.arange(len(v)) / len(v), where="post", color=color, linewidth=lw, label=label)
        print("kagc P95", label, round(float(np.percentile(v, 95))))
    ax.axhline(.05, color="#aaaaaa", linewidth=.4, linestyle="--")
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
    ax.plot(centers, gains, color=MERIT, linewidth=1.3, marker="o", markersize=3)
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
        for comp, color, label in (("along", RESIDUAL, "Along-track"), ("cross", CROSS, "Cross-track")):
            ax.plot(x, [b[f"{comp}_mad"]["value"] for b in bins], color=color, linewidth=1.1, label=label,
                    marker="o", markersize=2.5)
        if letter == "b":
            k = np.median([b["along_mad"]["value"] / b["median"] for b in bins]); v = np.linspace(20, 100, 81)
            ax.plot(v, k * v, color=GREY, linewidth=1.0, label=f"{k:.2f} s $\\times\\, v$")
            print("along MAD / speed", round(k, 3))
        ax.set_ylim(0, 25); ax.set_yticks([0, 5, 10, 15, 20])
        ax.set_xlabel(xlabel); ax.set_ylabel("MAD (m)")
        ax.set_xlim(*((20, 100) if letter == "b" else (0, 22)))
        if letter == "a":
            ax.set_xticks([0, 5, 10, 15, 20])
        else:
            ax.set_xticks([20, 40, 60, 80, 100]); ax.get_xticklabels()[-1].set_ha("right")
        ax.get_xticklabels()[0].set_ha("left")
        ax.legend(loc="upper left", ncol=2 if letter == "a" else 3, columnspacing=.9, handlelength=1.3)
        save(fig, out, f"fig_influence_{letter}")
        plt.close(fig)
        print("influence", letter, np.round(x, 1))
    stamps = json.loads((RESULTS / "measurement/timestamps.json").read_text(encoding="utf-8"))
    spread, split = np.array(stamps["aircraft_timing_mad_s"]), stamps["aircraft_split_s"]
    height = 1.25
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([left / width, bottom / height, (width - left - right) / width, (height - bottom - top) / height])
    bins = np.arange(.04, .2801, .01)
    ax.hist(spread[spread < split], bins=bins, color=TIMING2, label=f"Below {split:.2f} s ({np.sum(spread < split)} aircraft)")
    ax.hist(spread[spread >= split], bins=bins, color=BLUE, label=f"Above {split:.2f} s ({np.sum(spread >= split)} aircraft)")
    ax.axvline(split, color=GREY, linestyle=":", linewidth=.9)
    ax.set_xlim(.04, .28); ax.set_xlabel(r"Per-aircraft timing spread, MAD$(e_\parallel/v)$ (s)"); ax.set_ylabel("Aircraft")
    ax.legend(loc="upper right")
    save(fig, out, "fig_influence_c")
    plt.close(fig)


def cases(out):
    """Turning strict-unseen windows at the quartiles of the gain over the IMM: plan view of each forecast."""
    data = np.load(RESULTS / "figure_cases.npz")
    history, ref = data["history_m"], data["reference_m"]
    paths = (("IMM", CROSS, data["imm_m"]), ("LSTM, isotropic", ISO, data["iso_m"]), ("LSTM, MERIT", MERIT, data["merit_m"]))
    height, left, bottom, top = 1.80, .44, .35, .05
    fig = plt.figure(figsize=(PAGE_WIDTH, height))
    panel = (PAGE_WIDTH - 2 * GUTTER) / 3
    size = (panel - left - .08, height - bottom - top)
    for i in range(3):
        ax = fig.add_axes([(i * (panel + GUTTER) + left) / PAGE_WIDTH, bottom / height, size[0] / PAGE_WIDTH, size[1] / height])
        # Turn the final 10-s displacement to the right; both axes keep one scale.
        d = history[i, -1] - history[i, -11]; u = d / np.linalg.norm(d)
        turn = np.array([[u[0], -u[1]], [u[1], u[0]]]) / 1e3
        shown = [history[i, -21:] @ turn, ref[i] @ turn]
        ax.plot(*shown[0].T, color=GREY, linewidth=.6, marker="o", markersize=2, label="Displayed history")
        ax.plot(*shown[1].T, color="black", linewidth=1.3, label="Reference")
        for label, color, path in paths:
            shown.append(path[i] @ turn)
            ax.plot(*shown[-1].T, color=color, linewidth=1.3 if color == MERIT else 1.0, label=label)
            print(f"case {chr(97 + i)} {label}: ADE {np.linalg.norm(path[i] - ref[i], axis=-1).mean():.1f} m")
        both = np.concatenate(shown); lo, hi = both.min(0), both.max(0); mid = (lo + hi) / 2
        half = max((hi - lo)[0] / 2, (hi - lo)[1] / 2 * size[0] / size[1]) * 1.08
        ax.set_xlim(mid[0] - half, mid[0] + half)
        ax.set_ylim(mid[1] - half * size[1] / size[0], mid[1] + half * size[1] / size[0])
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4))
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
