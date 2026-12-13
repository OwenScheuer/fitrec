"""The portfolio's demo figure: one of my runs, my heart rate against the two fold-0 models.

Reads the JSON written by own_runs.py and draws a 2400x1500 PNG in the same style as the
site's other FitRec figures (warm off-white, ink, one coral line).

  .venv/bin/python demo/site_figure.py --runs own-runs.json --date 2026-11-26 --out fitrec-myrun.png
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BG, INK, MID, GREY, CORAL = "#f8f7f4", "#1a1a1a", "#6b6b6b", "#9a9a9a", "#e8613c"


def twmae(hr, pred, w):
    hr, pred, w = (np.array(x, dtype=float) for x in (hr, pred, w))
    ok = ~np.isnan(hr) & ~np.isnan(pred) & (w > 0)
    return float(np.sum(w[ok] * np.abs(hr[ok] - pred[ok])) / np.sum(w[ok]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = json.load(open(a.runs))
    run = next(r for r in d["runs"] if r["date"] == a.date)
    f = lambda xs: np.array([np.nan if v is None else v for v in xs], dtype=float)  # noqa: E731
    t, hr, pop, pers = f(run["t"]), f(run["hr"]), f(run["population"]), f(run["personalised"])
    pm, om = twmae(hr, pers, run["w"]), twmae(hr, pop, run["w"])

    plt.rcParams.update({"font.family": ["Helvetica Neue", "Helvetica", "Arial"], "font.size": 22})
    fig = plt.figure(figsize=(12, 7.5), dpi=200, facecolor=BG)
    ax = fig.add_axes([0.095, 0.13, 0.67, 0.66], facecolor=BG)
    fig.text(0.04, 0.925, "It learned my heart from my earlier runs", fontsize=30, fontweight="bold", color=INK)
    fig.text(0.04, 0.865, f"My {run['km']:.1f} km run on {np.datetime64(run['date']).astype(object):%b %-d}. "
             f"The model never trained on me; it saw {run['prior_runs']} of my earlier runs.",
             fontsize=17, color=MID)

    ax.plot(t, pop, color=GREY, lw=2.2, ls=(0, (4, 3)))
    ax.plot(t, hr, color=INK, lw=1.8)
    ax.plot(t, pers, color=CORAL, lw=3)
    end = np.nanmax(t)
    for y, label, c, bold in ((np.nanmean(pers[-30:]) + 2, f"Learns from my runs\noff by {pm:.1f} bpm", CORAL, True),
                              (np.nanmean(pop[-30:]), f"Average runner\noff by {om:.0f} bpm", MID, False)):
        ax.text(end + 0.5, y, label, color=c, fontsize=17, va="center", fontweight="bold" if bold else "normal",
                linespacing=1.3)
    i = int(np.nanargmin(np.abs(t - end * 0.55)))
    ax.text(t[i], np.nanmax(hr[i:]) + 4, "My actual heart rate", color=INK, fontsize=17, ha="center")

    lo = np.floor((np.nanmin(np.concatenate([hr, pop, pers])) - 2) / 10) * 10
    ax.set_ylim(lo, np.nanmax(hr) + 10)
    ax.set_xticks(np.arange(0, end + 0.01, 5))
    ax.set_xlim(0, end)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(axis="y", color="#e3e1dc", lw=1.2)
    ax.tick_params(length=0, colors=MID, labelsize=17, pad=10)
    ax.set_xlabel("Minutes into the run", color=MID, fontsize=17, labelpad=14)
    ax.set_ylabel("Heart rate, bpm", color=MID, fontsize=17, labelpad=14)
    fig.savefig(a.out, facecolor=BG)


if __name__ == "__main__":
    main()
