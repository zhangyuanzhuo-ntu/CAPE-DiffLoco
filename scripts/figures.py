"""Rebuild paper figures from benchmark outputs. Run from repository root."""

from pathlib import Path
import pandas as pd, numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--data", type=Path, default=Path("outputs/bench"))
parser.add_argument("--out", type=Path, default=Path("outputs/figures"))
args = parser.parse_args()
D = args.out
D.mkdir(exist_ok=True, parents=True)


def read(k):
    return pd.concat(
        [pd.read_csv(f) for f in sorted(args.data.glob("*/" + k + ".csv"))]
    )


L, E, P, T, W, A = map(
    read, ["learning", "episodes", "prediction", "traces", "warnings", "events"]
)
G = pd.read_csv(args.data.parent / "gradient.csv")
S = (
    E.groupby(["method", "k", "delay", "seed"])[["vx", "yaw", "reward"]]
    .mean()
    .reset_index()
)
S.to_csv(D / "seed_summary.csv", index=False)
blue = "#14568d"
orange = "#c55622"
cyan = "#008978"
grey = "#778391"
ink = "#162c42"
purple = "#87538e"
colors = dict(Current=orange, Forecast=blue, Hold=grey, Uniform=grey, Preview=cyan)
mpl.rcParams.update(
    {
        "font.size": 8.3,
        "font.family": "DejaVu Sans",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#728594",
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.labelcolor": ink,
        "text.color": ink,
        "axes.linewidth": 0.65,
        "axes.titlesize": 8.8,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "legend.fontsize": 7.6,
        "legend.frameon": False,
        "lines.linewidth": 1.55,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "cape",
        "axes.axisbelow": True,
        "grid.linewidth": 0.5,
        "grid.color": "#dce3e8",
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
    }
)


def save(f, name):
    for ext in ["pdf", "svg", "png"]:
        f.savefig(
            D / (name + "." + ext), bbox_inches="tight", pad_inches=0.055, dpi=260
        )
    plt.close(f)


def grid(a, title, x, y):
    a.grid(axis="y")
    a.set(xlabel=x, ylabel=y)
    a.set_title(title, pad=6)


def curve(a, data, x, y, methods=("Current", "Forecast"), scale=1):
    for n in methods:
        d = data[data.method == n].groupby(x)[y].agg(["mean", "std"]).fillna(0)
        xx = d.index.to_numpy() * scale
        a.plot(
            xx,
            d["mean"],
            color=colors[n],
            marker="o" if len(d) < 8 else ".",
            ms=3.6,
            label=n,
            ls="--" if n == "Hold" else "-",
        )
        a.fill_between(
            xx,
            d["mean"] - d["std"],
            d["mean"] + d["std"],
            color=colors[n],
            alpha=0.22,
            lw=0,
        )


def key(f, a, n=3):
    f.legend(
        *a.get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.992),
        ncol=n,
        handlelength=2.4,
        borderaxespad=0.1,
    )


f, axes = plt.subplots(1, 3, figsize=(7.02, 1.76), layout="constrained")
for a, y, t, ylabel in zip(
    axes,
    ["reward", "vx", "yaw"],
    ["a   Closed-loop score", "b   Forward tracking", "c   Yaw tracking"],
    ["Reward / step", "RMSE (m/s)", "RMSE (rad/s)"],
):
    grid(a, t, "Sampled windows (×1,000)", ylabel)
    curve(a, L, "windows", y, scale=0.001)
    a.set_xticks([0, 20, 40, 60, 80])
key(f, axes[0])
save(f, "learning")
f, axes = plt.subplots(
    3,
    1,
    figsize=(7.02, 3.18),
    sharex=True,
    layout="constrained",
    height_ratios=[1, 1, 0.86],
)
for j, (a, y, lab) in enumerate(
    zip(axes, ["vx", "yaw", "reward"], ["$v_x$ (m/s)", r"$\omega_z$ (rad/s)", "Reward"])
):
    if j < 2:
        d = T.query("method=='Forecast' and seed==0")
        a.step(
            d.tick * 0.01,
            d[y + "_cmd"],
            color=ink,
            ls="--",
            lw=1.05,
            where="post",
            label="Command",
            zorder=5,
        )
    for name in ["Uniform", "Current", "Forecast", "Preview"]:
        d = T.query("method==@name and seed==0")
        a.plot(
            d.tick * 0.01,
            d[y],
            label=name,
            lw=0.96 if name == "Preview" else 1.35,
            color=colors[name],
            ls=":" if name == "Preview" else "-",
        )
    a.set_ylabel(lab)
    a.grid()
    a.set_xlim(0, 6)
axes[2].set_xlabel("Time (s)")
key(f, axes[0], 5)
save(f, "tracking")
f, (a, b) = plt.subplots(
    1, 2, figsize=(7.02, 2.05), layout="constrained", width_ratios=[0.87, 1.2]
)
grid(a, "a   Fixed 50 ms forecast", "Applied delay (ms)", "RMSE change (mm/s)")
base = S.query("method=='Current'").set_index(["delay", "seed"]).vx
d = (S.query("method=='Forecast'").set_index(["delay", "seed"]).vx - base) * 1000
d = d.groupby(level=0).agg(["mean", "std"])
a.bar(
    d.index * 10,
    d["mean"],
    width=7.4,
    color=[orange if y > 0 else blue for y in d["mean"]],
    yerr=d["std"],
    error_kw={"lw": 0.8, "capsize": 2},
)
a.axhline(0, c=ink, lw=0.7)
a.set_xticks(d.index * 10)
u = (
    S.query("method=='Readout'").pivot_table(index="delay", columns="k", values="vx")
    * 1000
)
v = u.sub(u[0], axis=0)
b.imshow(v, cmap="RdBu_r", vmin=-10, vmax=10, aspect="auto")
b.set_xticks(range(6), np.arange(6) * 10)
b.set_yticks(range(5), u.index * 10)
b.set_ylabel("Applied delay (ms)")
b.set_xlabel("Selected forecast head (ms)")
b.set_title("b   Change from the 0 ms head (mm/s)")
for i, row in enumerate(v.to_numpy()):
    for j, y in enumerate(row):
        b.text(
            j,
            i,
            f"{y:+.1f}" if j else "0",
            va="center",
            ha="center",
            fontsize=7.8,
            color="white" if abs(y) > 5.8 else ink,
            weight="bold" if y == row.min() else "normal",
        )
save(f, "delay")
f, axes = plt.subplots(1, 3, figsize=(7.02, 1.96), layout="constrained")
for a, y, title, label in zip(
    axes,
    ["accuracy", "f1"],
    ["a   Contact state", "b   Support change"],
    ["Accuracy", "Change F1"],
):
    grid(a, title, "Horizon (ms)", label)
    curve(a, P.query("subset=='all'"), "k", y, ["Hold", "Current", "Forecast"], 10)
    a.set_xticks([10, 20, 30, 40, 50])
a = axes[2]
grid(a, "c   Forecast by context", "Horizon (ms)", "Change F1")
for m, color, label in [("regular", blue, "No gap"), ("gap", purple, "Gap window")]:
    d = (
        P.query("method=='Forecast' and subset==@m")
        .groupby("k")
        .f1.agg(["mean", "std"])
    )
    a.errorbar(
        d.index * 10,
        d["mean"],
        yerr=d["std"],
        c=color,
        label=label,
        capsize=2,
        marker="o",
        ms=3,
    )
a.legend(loc="lower right", fontsize=7)
a.set_xticks([10, 20, 30, 40, 50])
a.set_ylim(0, 1)
key(f, axes[0])
save(f, "transitions")
f, (a, b) = plt.subplots(
    1, 2, figsize=(7.02, 1.91), layout="constrained", width_ratios=[1.34, 1]
)
grid(a, "a   Front left foot, episode 0", "Issue time (s)", "Probability")
d = A.query("seed==0 and tick<151")
a.step(d.tick * 0.01, d.contact, color=ink, where="post", lw=1.05, label="Contact")
a.plot(d.tick * 0.01, d.p0, c=orange, label="Now")
a.plot(d.tick * 0.01, d.p5, c=blue, label="+50 ms")
a.set_xlim(0, 1.5)
a.legend(ncol=3, loc="upper center", fontsize=7.4)
a.set_ylim(-0.04, 1.33)
grid(b, "b   First alarm before a switch", "Lead (ms)", "Events (%)")
for j, name in enumerate(["Current", "Forecast"]):
    d = (
        W[W.method == name]
        .lead_ms.value_counts(normalize=True)
        .reindex(range(0, 51, 10), fill_value=0)
    )
    b.bar(
        np.arange(6) + 0.36 * (j - 0.5),
        d.values * 100,
        0.36,
        color=colors[name],
        label=name,
    )
b.set_xticks(range(6), ["Miss", "10", "20", "30", "40", "50"])
b.legend(loc="upper center", fontsize=7)
save(f, "warnings")
f, (a, b) = plt.subplots(1, 2, figsize=(6.88, 1.78), layout="constrained")
for ax, col, title, yl in [
    (a, "cosine", "a   Direction", "Cosine similarity"),
    (b, "relative_error", "b   Scale and direction", "Relative error"),
]:
    grid(ax, title, "", "" + yl)
    for i, name in enumerate(["correct", "uniform", "inverted"]):
        d = G[G.gate == name][col]
        ax.bar(
            i,
            d.mean(),
            0.55,
            color=[blue, grey, orange][i],
            yerr=d.std(),
            error_kw={"lw": 1, "capsize": 3},
        )
        ax.text(i, d.mean() + d.std() + 0.04, f"{d.mean():.3f}", ha="center")
    ax.set_xticks(range(3), ["Correct", "All feet", "Swapped"])
    ax.set_ylim(0, 1.25 if col == "cosine" else 1.94)
save(f, "gradient")
f, a = plt.subplots(figsize=(7.12, 2.39))
f.subplots_adjust(0, 0, 1, 1)
a.set(xlim=(0, 100), ylim=(0, 34))
a.axis("off")


def box(x, y, w, h, title, sub, c):
    a.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=.1,rounding_size=1.1",
            fc=c + "0f",
            ec=c,
            lw=0.85,
        )
    )
    a.text(
        x + w / 2,
        y + h * 0.665,
        title,
        color=c,
        weight="bold",
        size=8.3,
        ha="center",
        va="center",
    )
    a.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", size=7.6)


def arrow(x, y, u, v, c=ink):
    a.annotate(
        "",
        (u, v),
        (x, y),
        arrowprops=dict(
            arrowstyle="-|>", lw=1, color=c, shrinkA=0, shrinkB=0, mutation_scale=8
        ),
    )


a.text(0.3, 32.25, "INFERENCE    /    100 Hz", weight="bold", c=blue, fontsize=8)
a.text(99.4, 32.25, "4 feet   •   6 offsets   •   3 channels", ha="right", color=ink)
for x, w, t, s in [
    (0.4, 17, "History", "10 × 45 inputs"),
    (21, 22, "Estimate + predict", "contact, load, slip"),
    (47, 16, "Embedding", "72 → 16"),
    (67, 14, "Actor", "+ current obs."),
    (85, 14.5, "Targets", "12 offsets"),
]:
    box(x, 22, w, 8, t, s, blue)
for x, u in [(17.4, 21), (43, 47), (63, 67), (81, 85)]:
    arrow(x, 26, u, 26, blue)
a.text(0.3, 17.7, "TRAINING ONLY", weight="bold", c=cyan, fontsize=8)
box(0.4, 5, 17, 8, "Event loss", "masked BCE", cyan)
box(21, 5, 22, 8, "Local dynamics", "weighted forces", cyan)
box(47, 5, 16, 8, "PD + solve", "torque → force", cyan)
box(67, 5, 14, 8, "Alignment", "value + VJP", purple)
box(85, 5, 14.5, 8, "Simulator", "state, labels", ink)
arrow(32, 22, 32, 13, cyan)
a.text(33, 17, "gate at +10 ms", color=cyan, size=7.5)
arrow(92, 22, 92, 13)
a.plot([92, 55], [19, 19], c=cyan, lw=1)
arrow(55, 19, 55, 13, cyan)
arrow(47, 9, 43, 9, cyan)
arrow(85, 9, 81, 9)
a.plot([38, 38, 74], [5, 2.8, 2.8], c=purple, lw=1)
arrow(74, 2.8, 74, 5, purple)
a.text(56, 1.2, "Surrogate derivative × α", ha="center", color=purple, fontsize=7.4)
a.plot([92, 92, 9], [5, 0.25, 0.25], c=ink, lw=0.9)
arrow(9, 0.25, 9, 5)
a.plot([25, 25, 15], [22, 15, 15], c=cyan, lw=0.9)
arrow(15, 15, 15, 13, cyan)
save(f, "architecture")
