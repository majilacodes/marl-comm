"""Builds the five analysis figures for the paper from the raw trial data.

The JSON files in ``results/`` store one list per metric per condition. This
module reshapes them into tidy pandas frames -- one row per (seed, condition,
sweep value) -- so every number in the figures comes from a groupby or a pivot
over that frame rather than from a hand-transcribed constant. Re-running the
experiments and re-running this script keeps the manuscript in sync with the
data.

Tidy schema
    comparison frames:  seed | condition | collisions | comm_events | ...
    sweep frames:       seed | <param> | condition | collisions | comm_events

Figures produced (vector PDF for LaTeX, PNG for preview):

    fig_frontier       Safety/efficiency frontier in the (collisions, messages)
                       plane, with standard error on both axes.
    fig_paired         The paired structure behind the Wilcoxon tests: per-seed
                       messages saved vs. extra collisions, plus the
                       win/tie/loss split the means conceal.
    fig_radius         Communication-radius sweep (figure form of Table III).
    fig_horizon        Forecast-horizon sweep (figure form of Table IV).
    fig_distribution   Per-trial collision-count distribution by controller
                       (figure form of Tables I and V).

Design notes: the three communication *triggers* carry the three categorical
hues; the two trivial endpoints are neutral, because they are reference
conditions rather than peers of the triggers. Every series also carries a
distinct marker and dash pattern so the figures survive grayscale printing,
and no figure uses a second y-axis.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
OUT_DIRS = [os.path.join(ROOT, "paper", "figures"),
            os.path.join(ROOT, "paper_overleaf", "figures")]

# ----------------------------------------------------------------------------
# Palette. Three categorical slots (validated colorblind-safe on all pairs) for
# the triggers; neutral ink for the reference conditions and every chart label.
# ----------------------------------------------------------------------------
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK_2, INK_3 = "#0b0b0b", "#52514e", "#8a8a85"
GRID, SURFACE = "#e5e4e0", "#ffffff"
REF_DARK, REF_LIGHT = "#52514e", "#a8a7a1"
RED = "#e34948"
# Ordinal ramp for collision counts: neutral "none", then one hue light -> dark.
ORDINAL = ["#d7d6d1", "#5598e7", "#2a78d6", "#184f95"]

STYLE = {
    "reactive":          dict(color=BLUE,   marker="o", ls="-",  label="Reactive"),
    "predictive_kalman": dict(color=ORANGE, marker="s", ls="--", label="Predictive (Kalman)"),
    "predictive_arima":  dict(color=AQUA,   marker="^", ls="-.", label="Predictive (ARIMA)"),
    "no_comm":           dict(color=REF_DARK,  marker="x", ls=":", label="No comm."),
    "always_comm":       dict(color=REF_LIGHT, marker="d", ls=":", label="Always comm."),
}
TRIGGERS = ["reactive", "predictive_kalman", "predictive_arima"]
FORECASTERS = ["predictive_kalman", "predictive_arima"]
PRETTY = {"no_comm": "No comm.", "reactive": "Reactive",
          "predictive_kalman": "Predictive (Kalman)",
          "predictive_arima": "Predictive (ARIMA)",
          "always_comm": "Always comm."}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.edgecolor": INK_3,
    "axes.linewidth": 0.6,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "legend.frameon": False,
    "lines.linewidth": 1.3,
    "lines.markersize": 4.5,
})


# ----------------------------------------------------------------------------
# Loading: JSON (metric -> list) into tidy frames
# ----------------------------------------------------------------------------
def _read(filename):
    with open(os.path.join(RESULTS, filename)) as fh:
        return json.load(fh)


def load_trials(filename):
    """One comparison file -> seed | condition | <metrics...>."""
    frames = []
    for condition, metrics in _read(filename).items():
        frame = pd.DataFrame(metrics)
        frame.insert(0, "condition", condition)
        frame.insert(0, "seed", np.arange(len(frame)))
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def load_sweep(filename, param):
    """One sensitivity file -> seed | <param> | condition | <metrics...>."""
    frames = []
    for value, conditions in _read(filename).items():
        for condition, metrics in conditions.items():
            frame = pd.DataFrame(metrics)
            frame.insert(0, "condition", condition)
            frame.insert(0, param, int(value))
            frame.insert(0, "seed", np.arange(len(frame)))
            frames.append(frame)
    return pd.concat(frames, ignore_index=True).sort_values([param, "condition", "seed"])


def summarize(frame, by, metrics=("collisions", "comm_events")):
    """Mean and standard error of each metric, grouped by ``by``."""
    return frame.groupby(by)[list(metrics)].agg(["mean", "sem"])


def paired_deltas(frame, metric, baseline="reactive"):
    """Wide seed x condition frame of per-seed differences from the baseline."""
    wide = frame.pivot(index="seed", columns="condition", values=metric)
    return wide.sub(wide[baseline], axis=0)


def wilcoxon_stars(frame, metric, condition, baseline="reactive"):
    """Significance marker for a paired Wilcoxon test against the baseline."""
    wide = frame.pivot(index="seed", columns="condition", values=metric)
    sample, base = wide[condition], wide[baseline]
    if sample.equals(base):
        return ""
    try:
        p = wilcoxon(sample, base).pvalue
    except ValueError:
        return ""
    return "**" if p < 0.01 else ("*" if p < 0.05 else "")


# ----------------------------------------------------------------------------
# Shared chart helpers
# ----------------------------------------------------------------------------
def tidy_axes(ax, grid_axis="y"):
    """Recessive grid, no top/right spines -- data ink over chart ink."""
    ax.grid(True, axis=grid_axis, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def save(fig, stem):
    for out_dir in OUT_DIRS:
        os.makedirs(out_dir, exist_ok=True)
        fig.savefig(os.path.join(out_dir, stem + ".pdf"),
                    bbox_inches="tight", pad_inches=0.01)
        fig.savefig(os.path.join(out_dir, stem + ".png"), dpi=300,
                    bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print(f"  wrote {stem}.pdf / .png")


# ----------------------------------------------------------------------------
# Figure 1 -- safety/efficiency frontier
# ----------------------------------------------------------------------------
def fig_frontier(trials):
    fig, ax = plt.subplots(figsize=(3.45, 2.7))
    stats = summarize(trials, "condition")

    for condition, row in stats.iterrows():
        ax.errorbar(row[("collisions", "mean")], row[("comm_events", "mean")],
                    xerr=row[("collisions", "sem")], yerr=row[("comm_events", "sem")],
                    fmt="none", ecolor=STYLE[condition]["color"], elinewidth=0.9,
                    capsize=2.0, alpha=0.65, zorder=4)

    # Pareto frontier (minimize both axes): walking up in collisions, a point
    # survives only if it costs strictly fewer messages than everything with
    # fewer-or-equal collisions. The messages tiebreak resolves equal-collision
    # pairs so the cheaper of the two dominates the other.
    ordered = stats.sort_values([("collisions", "mean"), ("comm_events", "mean")])
    messages = ordered[("comm_events", "mean")]
    best_so_far = messages.shift().cummin().fillna(np.inf)
    frontier = ordered[messages < best_so_far]
    ax.plot(frontier[("collisions", "mean")], frontier[("comm_events", "mean")],
            ls="--", lw=0.9, color=INK_3, zorder=3)
    ax.annotate("Pareto frontier\n(non-dominated)", (0.19, 20), fontsize=6.5,
                color=INK_3, ha="center", va="center", zorder=6)

    for condition, row in stats.iterrows():
        ax.scatter([row[("collisions", "mean")]], [row[("comm_events", "mean")]],
                   s=46, color=STYLE[condition]["color"], marker=STYLE[condition]["marker"],
                   edgecolors=SURFACE, linewidths=1.1, zorder=5)

    labels = {
        "no_comm":           ("no comm.",             0.000, 62, "center"),
        "predictive_kalman": ("predictive\n(Kalman)", 0.000, 72, "center"),
        "predictive_arima":  ("predictive\n(ARIMA)",  0.048, 32, "left"),
        "reactive":          ("reactive",             0.035,  2, "left"),
        "always_comm":       ("always comm.",         0.035,  2, "left"),
    }
    for condition, (name, dx, dy, ha) in labels.items():
        row = stats.loc[condition]
        ax.annotate(name, (row[("collisions", "mean")] + dx,
                           row[("comm_events", "mean")] + dy),
                    ha=ha, va="center", fontsize=7, color=INK_2, zorder=6)

    # The one dominated condition, called out explicitly.
    reactive_msgs = stats.loc["reactive", ("comm_events", "mean")]
    always_msgs = stats.loc["always_comm", ("comm_events", "mean")]
    ax.annotate("", xy=(0, reactive_msgs + 16), xytext=(0, always_msgs - 16),
                arrowprops=dict(arrowstyle="->", lw=0.8, color=INK_3))
    ax.annotate(f"dominated:\nsame safety,\n${always_msgs / reactive_msgs:.1f}\\times$ the messages",
                (0.025, 258), fontsize=6.5, color=INK_3, ha="left", va="center")
    ax.annotate("", xy=(0.40, 250), xytext=(0.56, 330),
                arrowprops=dict(arrowstyle="->", lw=0.8, color=INK_3))
    ax.annotate("better", (0.575, 340), fontsize=7, color=INK_3, ha="center", va="bottom")

    ax.set_xlabel("Mean collisions per episode")
    ax.set_ylabel("Mean communication events")
    ax.set_xlim(-0.05, 0.70)
    ax.set_ylim(-18, 430)
    tidy_axes(ax, grid_axis="both")
    save(fig, "fig_frontier")


# ----------------------------------------------------------------------------
# Figure 2 -- the paired structure behind the significance tests
# ----------------------------------------------------------------------------
def fig_paired(trials):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.5),
                                   gridspec_kw={"width_ratios": [1.5, 1]})
    rng = np.random.default_rng(1)

    saved = -paired_deltas(trials, "comm_events")   # positive = messages saved
    extra = paired_deltas(trials, "collisions")     # positive = safety paid
    n_seeds = len(saved)

    ax1.axhline(0, color=INK_3, lw=0.8, zorder=2)
    for condition in FORECASTERS:
        # Extra collisions are small integers, so jitter y to separate the seeds
        # that would otherwise stack on top of each other at zero.
        ax1.scatter(saved[condition],
                    extra[condition] + rng.uniform(-0.075, 0.075, n_seeds),
                    s=17, color=STYLE[condition]["color"], marker=STYLE[condition]["marker"],
                    alpha=0.8, edgecolors=SURFACE, linewidths=0.7, zorder=4,
                    label=STYLE[condition]["label"])

    ax1.annotate("no safety cost", (0.985, 0.055), xycoords="axes fraction",
                 ha="right", va="bottom", fontsize=6.5, color=INK_3)
    ax1.set_xlabel("Communication events saved vs. reactive (per seed)")
    ax1.set_ylabel("Extra collisions\nvs. reactive (per seed)")
    ax1.set_yticks([0, 1, 2])
    ax1.set_ylim(-0.42, 2.45)
    ax1.legend(loc="upper right", handletextpad=0.4, borderaxespad=0.2, labelspacing=0.3)
    tidy_axes(ax1, grid_axis="both")

    # Win / tie / loss -- the means hide that no seed ever improves on reactive.
    outcome = extra[FORECASTERS].apply(np.sign).replace(
        {-1: "safer", 0: "tied", 1: "more collisions"})
    split = outcome.apply(lambda col: col.value_counts()).T.fillna(0)
    share = 100.0 * split / n_seeds

    colors = {"safer": ORDINAL[2], "tied": ORDINAL[0], "more collisions": RED}
    y = np.arange(len(FORECASTERS))[::-1]
    for idx, condition in enumerate(FORECASTERS):
        left = 0.0
        for name in ["safer", "tied", "more collisions"]:
            if name not in share.columns or share.loc[condition, name] == 0:
                continue
            width = share.loc[condition, name]
            count = int(split.loc[condition, name])
            ax2.barh(y[idx], width, left=left, height=0.42, color=colors[name],
                     edgecolor=SURFACE, linewidth=1.2, zorder=3)
            if width >= 18:
                ax2.annotate(f"{name}\n{count}/{n_seeds}", (left + width / 2, y[idx]),
                             ha="center", va="center", fontsize=6.5, zorder=4,
                             color=INK if name == "tied" else SURFACE)
            else:
                # Too narrow to hold its label -- put it outside, with a leader.
                ax2.annotate(f"{name} {count}/{n_seeds}",
                             (left + width / 2, y[idx] - 0.30), ha="right", va="top",
                             fontsize=6.5, color=INK_2, zorder=4,
                             arrowprops=dict(arrowstyle="-", lw=0.6, color=INK_3,
                                             shrinkA=0, shrinkB=1),
                             xytext=(left + width / 2 - 6, y[idx] - 0.44))
            left += width

    ax2.set_yticks(y)
    ax2.set_yticklabels([PRETTY[c].replace(" (", "\n(") for c in FORECASTERS], fontsize=7)
    ax2.set_xlim(0, 100)
    ax2.set_xlabel(f"Share of the {n_seeds} matched seeds (%)")
    ax2.set_ylim(-0.75, 1.5)
    tidy_axes(ax2, grid_axis="x")
    fig.subplots_adjust(wspace=0.30)
    save(fig, "fig_paired")


# ----------------------------------------------------------------------------
# Figures 3 & 4 -- sensitivity sweeps (two panels, one shared x-axis)
# ----------------------------------------------------------------------------
def fig_sweep(sweep, param, xlabel, stem):
    fig, (ax_c, ax_m) = plt.subplots(2, 1, figsize=(3.45, 3.6), sharex=True)
    stats = summarize(sweep, [param, "condition"])
    xs = sorted(sweep[param].unique())

    reference = stats.xs("no_comm", level="condition")[("collisions", "mean")]
    ax_c.plot(reference.index, reference.values, ls=":", lw=1.0, color=REF_DARK,
              marker="x", ms=3.5, zorder=3, label="No comm. (reference)")

    top = max(reference.max(), 0.7)
    star_dx = {"predictive_kalman": -0.075, "predictive_arima": 0.075}
    for condition in TRIGGERS:
        style = STYLE[condition]
        series = stats.xs(condition, level="condition")
        means, errs = series[("collisions", "mean")], series[("collisions", "sem")]
        top = max(top, float((means + errs).max()))
        ax_c.errorbar(means.index, means.values, yerr=errs.values, color=style["color"],
                      marker=style["marker"], ls=style["ls"], capsize=1.8,
                      elinewidth=0.7, zorder=4, label=style["label"],
                      markeredgecolor=SURFACE, markeredgewidth=0.6)

        if condition != "reactive":
            for x in xs:
                at_x = sweep[sweep[param] == x]
                mark = wilcoxon_stars(at_x, "collisions", condition)
                if mark:
                    ax_c.annotate(mark, (x + star_dx[condition], means[x] + errs[x]),
                                  xytext=(0, 3), textcoords="offset points",
                                  ha="center", fontsize=7.5, color=INK_2, zorder=6)

        msgs, msg_errs = series[("comm_events", "mean")], series[("comm_events", "sem")]
        ax_m.errorbar(msgs.index, msgs.values, yerr=msg_errs.values, color=style["color"],
                      marker=style["marker"], ls=style["ls"], capsize=1.8,
                      elinewidth=0.7, zorder=4, markeredgecolor=SURFACE,
                      markeredgewidth=0.6)

    ax_c.set_ylabel("Mean collisions")
    ax_c.set_ylim(-0.06 * top, 1.22 * top)
    tidy_axes(ax_c)

    ax_m.set_ylabel("Mean comm. events")
    ax_m.set_xlabel(xlabel)
    ax_m.set_xticks(xs)
    ax_m.set_xlim(min(xs) - 0.25, max(xs) + 0.25)
    tidy_axes(ax_m)

    handles, labels = ax_c.get_legend_handles_labels()
    order = [1, 2, 3, 0]  # triggers first, reference condition last
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="lower center", bbox_to_anchor=(0.54, 0.912), ncol=2,
               handletextpad=0.5, columnspacing=1.2, labelspacing=0.3, handlelength=2.0)

    fig.align_ylabels([ax_c, ax_m])
    fig.subplots_adjust(hspace=0.12, top=0.90)
    save(fig, stem)


# ----------------------------------------------------------------------------
# Figure 5 -- what the means hide: the per-trial collision distribution
# ----------------------------------------------------------------------------
def collision_buckets(trials):
    """condition x {0, 1, 2, >=3} counts, in display order."""
    bucketed = trials.assign(bucket=trials["collisions"].clip(upper=3))
    counts = pd.crosstab(bucketed["condition"], bucketed["bucket"])
    return counts.reindex(columns=[0, 1, 2, 3], fill_value=0)


def fig_distribution(heuristic, learned):
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.3), sharex=True)
    order = ["no_comm", "predictive_kalman", "predictive_arima", "reactive", "always_comm"]
    bucket_labels = ["0", "1", "2", "$\\geq$3"]
    n_seeds = heuristic["seed"].nunique()

    panels = [(axes[0], heuristic, "Heuristic controller"),
              (axes[1], learned, "Tabular Q-learning controller")]
    for ax, trials, title in panels:
        counts = collision_buckets(trials).reindex(order)
        share = 100.0 * counts.div(counts.sum(axis=1), axis=0)
        y = np.arange(len(order))[::-1]
        for idx, condition in enumerate(order):
            left = 0.0
            for bucket, color in zip(counts.columns, ORDINAL):
                width = share.loc[condition, bucket]
                if width == 0:
                    continue
                ax.barh(y[idx], width, left=left, height=0.62, color=color,
                        edgecolor=SURFACE, linewidth=1.1, zorder=3)
                if width >= 9:
                    ax.annotate(f"{int(counts.loc[condition, bucket])}",
                                (left + width / 2, y[idx]), ha="center", va="center",
                                fontsize=6.5, zorder=4,
                                color=INK if color in ORDINAL[:2] else SURFACE)
                left += width
        ax.set_yticks(y)
        ax.set_yticklabels([PRETTY[c] for c in order], fontsize=7)
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.7, len(order) - 0.3)
        ax.set_title(title, loc="left", fontsize=7.5, color=INK_2, pad=3)
        tidy_axes(ax, grid_axis="x")

    axes[1].set_xlabel(f"Share of the {n_seeds} matched-seed trials (%)")
    handles = [Patch(facecolor=c, edgecolor=SURFACE, label=b)
               for c, b in zip(ORDINAL, bucket_labels)]
    axes[0].legend(handles=handles, title="Collisions in trial", ncol=4, fontsize=6.5,
                   title_fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.12),
                   handlelength=1.1, handletextpad=0.4, columnspacing=1.0)
    fig.subplots_adjust(hspace=0.22)
    save(fig, "fig_distribution")


# ----------------------------------------------------------------------------
def main():
    heuristic = load_trials("comparison_raw_sidestep.json")
    learned = load_trials("comparison_raw_sidestep_qlearning.json")
    radius = load_sweep("sensitivity_comm_radius_sidestep.json", "r")
    horizon = load_sweep("sensitivity_horizon_sidestep.json", "h")

    # The horizon sweep omits h=3 because h=3 IS the default configuration; its
    # trials live in the radius sweep's r=2 slice (same seeds, verified by the
    # identical reactive and no-comm columns). Splice it in so the curve is
    # complete rather than gapped.
    default_slice = radius[radius["r"] == 2].drop(columns="r").assign(h=3)
    horizon = pd.concat([horizon, default_slice], ignore_index=True)

    print("Core comparison (heuristic controller):")
    print(summarize(heuristic, "condition").round(2).to_string(), "\n")

    print("Generating paper figures:")
    fig_frontier(heuristic)
    fig_paired(heuristic)
    fig_sweep(radius, "r", "Communication radius $r$", "fig_radius")
    fig_sweep(horizon, "h", "Forecast horizon $h$", "fig_horizon")
    fig_distribution(heuristic, learned)


if __name__ == "__main__":
    main()
