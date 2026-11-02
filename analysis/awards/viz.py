"""Chart helpers for the awards analysis.

Two encodings do all the work here:

  separation bars   AUC has a true midpoint -- 0.50 is a coin flip -- so it gets
                    a diverging blue/red scale around it. Blue means the stat
                    pushes toward selection, red means it pushes away.
  magnitude bars    AUC *loss* has a zero, not a midpoint, so it gets one hue.

Colors are the validated categorical/diverging slots; era comparisons use the
first three categorical slots only, which is the set that clears the all-pairs
CVD gate.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e6e5e1"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]     # all-pairs safe trio
POS, NEG, MID = "#2a78d6", "#d03b3b", "#c9c8c3"
SEQ = ["#b7d3f6", "#86b6ef", "#5598e7", "#2a78d6", "#256abf", "#184f95"]

mpl.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRID, "grid.linewidth": 0.8,
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "semibold",
    "figure.dpi": 120,
})

PRETTY = {
    "ppg": "Points/g", "pts_total": "Points (season)", "fgapg": "FGA/g",
    "fgmpg": "FGM/g", "fg3a": "3PA/g", "fg3m": "3PM/g", "ftapg": "FTA/g",
    "ftmpg": "FTM/g", "usg": "Usage %", "ts": "True shooting %",
    "efg": "eFG%", "fg": "FG%", "fg3": "3P%", "ft": "FT%", "ftr": "FT rate",
    "par3": "3PA rate", "apg": "Assists/g", "astp": "Assist %",
    "ast_to": "Ast/TO", "tpg": "Turnovers/g", "tovp": "Turnover %",
    "rpg": "Rebounds/g", "orbp": "OREB %", "drbp": "DREB %", "trbp": "REB %",
    "spg": "Steals/g", "bpg": "Blocks/g", "stocks": "Steals+blocks/g",
    "stlp": "Steal %", "blkp": "Block %", "rapm": "RAPM",
    "orapm": "Offensive RAPM", "drapm": "Defensive RAPM", "onoff": "On/off",
    "non": "Net on-court", "noff": "Net off-court", "ortg": "Off. rating",
    "drtg": "Def. rating", "netrtg": "Net rating", "resp": "Points resp.",
    "resp_sc": "Points resp. (scoring)", "resp_ast": "Points resp. (assists)",
    "team_w": "Team wins", "team_winpct": "Team win %", "team_net": "Team net rtg",
    "team_off": "Team off. rtg", "team_def": "Team def. rtg",
    "team_rank": "Team rank", "team_pace": "Team pace", "gp": "Games played",
    "mpg": "Minutes/g", "min_total": "Minutes (season)", "poss": "Possessions",
    "age": "Age", "is_c": "Is a center", "is_g": "Is a guard",
}


def label(stat: str) -> str:
    return PRETTY.get(stat, stat)


def _finish(ax, title, subtitle=None, xlabel=None):
    """Title above subtitle, both flush left, with room reserved for each."""
    ax.set_title(title, loc="left", y=1.11 if subtitle else 1.02)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9,
                color=INK_2, va="bottom")
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.tick_params(length=0)


def separation_bars(table, title, subtitle=None, top=14, ax=None):
    """Per-stat AUC, diverging around the 0.50 coin-flip line."""
    t = table.head(top).iloc[::-1]
    ax = ax or plt.subplots(figsize=(7.2, 0.34 * len(t) + 1.6))[1]
    y = np.arange(len(t))
    vals = t["auc"].to_numpy() - 0.5
    colors = [POS if v >= 0 else NEG for v in vals]
    ax.barh(y, vals, color=colors, height=0.62)
    ax.set_yticks(y, [label(s) for s in t["stat"]])
    ax.axvline(0, color=INK_2, lw=1)
    for yi, v, a in zip(y, vals, t["auc"]):
        ax.text(v + (0.006 if v >= 0 else -0.006), yi, f"{a:.2f}",
                va="center", ha="left" if v >= 0 else "right",
                fontsize=8.5, color=INK_2)
    # Symmetric limits only when both signs are actually present -- otherwise
    # half the canvas is empty and the diverging scale earns nothing.
    hi, lo = max(vals.max(), 0), min(vals.min(), 0)
    pad = max(hi, -lo) * 0.22
    ax.set_xlim(lo - (pad if lo < 0 else pad * 0.12), hi + pad)
    left, right = ax.get_xlim()
    ticks = [0.0] if lo >= 0 else [left, 0.0]
    names = ["0.50\ncoin flip"] if lo >= 0 else ["← against", "0.50\ncoin flip"]
    ax.set_xticks(ticks + [right], names + ["toward →"])
    ax.xaxis.grid(False)
    _finish(ax, title, subtitle)
    return ax


def magnitude_bars(values, title, subtitle=None, xlabel=None, ax=None,
                   fmt="{:.3f}", color=SEQ[3], xmax=None):
    """One-hue bars for a quantity with a zero rather than a midpoint.

    `xmax` forces a shared scale across small multiples -- without it each
    panel self-scales and three different magnitudes draw the same bar.
    """
    v = values.iloc[::-1]
    ax = ax or plt.subplots(figsize=(7.2, 0.36 * len(v) + 1.6))[1]
    y = np.arange(len(v))
    top = xmax if xmax is not None else max(v)
    ax.barh(y, v.to_numpy(), color=color, height=0.62)
    ax.set_yticks(y, [label(s) for s in v.index])
    for yi, val in zip(y, v.to_numpy()):
        ax.text(val + top * 0.015, yi, fmt.format(val), va="center",
                fontsize=8.5, color=INK_2)
    ax.set_xlim(min(0, min(v) * 1.1), top * 1.28)
    ax.xaxis.grid(False)
    _finish(ax, title, subtitle, xlabel)
    return ax


def era_bars(frame, title, subtitle=None, xlabel=None, ax=None):
    """Grouped bars, one group per stat, one colored bar per era."""
    f = frame.iloc[::-1]
    eras = list(f.columns)
    ax = ax or plt.subplots(figsize=(7.6, 0.46 * len(f) + 1.9))[1]
    y = np.arange(len(f))
    h = 0.78 / len(eras)
    for i, era in enumerate(eras):
        # Negate so the earliest era sits at the top of each group, matching
        # the left-to-right reading order of the legend.
        off = -(i - (len(eras) - 1) / 2) * h
        ax.barh(y + off, f[era].to_numpy(), height=h * 0.88,
                color=SERIES[i], label=era)
    ax.set_yticks(y, [label(s) for s in f.index])
    ax.axvline(0, color=INK_2, lw=1)
    # Below the plot: a long subtitle and a right-anchored legend collide when
    # both live in the header strip.
    ax.legend(frameon=False, ncols=len(eras), loc="upper center",
              bbox_to_anchor=(0.5, -0.13), fontsize=9)
    ax.xaxis.grid(False)
    _finish(ax, title, subtitle, xlabel)
    return ax


def trend_line(frame, title, subtitle=None, ylabel=None, ax=None, hline=None):
    """One line per column over seasons; direct-labeled at the right edge."""
    ax = ax or plt.subplots(figsize=(7.6, 4.0))[1]
    x = np.arange(len(frame))
    for i, col in enumerate(frame.columns):
        ax.plot(x, frame[col].to_numpy(), lw=2, color=SERIES[i], label=col)
        ax.text(x[-1] + 0.4, frame[col].iloc[-1], label(col), color=SERIES[i],
                fontsize=9, va="center", fontweight="semibold")
    if hline is not None:
        ax.axhline(hline, color=MID, lw=1.2, ls=(0, (4, 3)), zorder=0)
    step = max(1, len(frame) // 10)
    ax.set_xticks(x[::step], [s for s in frame.index[::step]], rotation=45,
                  ha="right")
    ax.set_xlim(-0.5, len(frame) + 4.5)
    ax.yaxis.grid(True)
    ax.xaxis.grid(False)
    if ylabel:
        ax.set_ylabel(ylabel)
    _finish(ax, title, subtitle)
    return ax


def figure_title(fig, title, subtitle=None, top=0.88):
    """Flush-left figure title and subtitle, with reserved headroom.

    Returns the `rect` for tight_layout so the panels never climb into it.
    """
    fig.text(0.005, 0.985, title, ha="left", va="top", fontsize=13,
             fontweight="semibold", color=INK)
    if subtitle:
        fig.text(0.005, 0.925, subtitle, ha="left", va="top", fontsize=9,
                 color=INK_2)
    return (0, 0, 1, top)
