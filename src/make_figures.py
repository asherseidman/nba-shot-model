"""Figures for the writeup. Reads data/processed/ and reports/ only; fits no model.

No player names: only the columns listed here are ever read from the data.
Every figure is checked against the saved reports before any file is written.

Usage: python src/make_figures.py
"""

import re
import textwrap
from io import StringIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FINAL = REPORTS / "final_2025-26"
OUT_DIR = REPORTS / "figures"
DPI = 150

EARLIER = [f"{y}-{str(y + 1)[-2:]}" for y in range(2017, 2025)]
HOLDOUT = "2025-26"
SEASONS = EARLIER + [HOLDOUT]
LOCATION_SEASONS = [f"{y}-{str(y + 1)[-2:]}" for y in range(2015, 2026)]
MIN_SHOTS = 300
DUNK_BINS = ["0 ft", "1 ft", "2 ft", "3+ ft"]

BLUE = "#257de0"
RAMP = ["#84b9f3", "#519ced", "#2370cd", "#0f4a96"]  # light to dark: 0 to 3+ ft
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


# ---------------------------------------------------------------- checking

def check(label, value, printed, decimals):
    """Stop unless value, rounded as the report prints it, equals the report."""
    shown = f"{value:.{decimals}f}"
    if float(shown) != float(printed):
        raise SystemExit(f"MISMATCH {label}: computed {shown}, report says {printed}")


def table_after(text, heading) -> pd.DataFrame:
    """The whitespace table under a heading, up to a blank line, as strings."""
    if heading not in text:
        raise SystemExit(f"heading not found in report: {heading!r}")
    block = text.split(heading, 1)[1].lstrip("\n").split("\n\n", 1)[0]
    rows = [line.split() for line in block.splitlines()]
    body = [r for r in rows if re.match(r"\d{4}-\d{2}$", r[0])]
    return pd.DataFrame([r[1:] for r in body], index=[r[0] for r in body],
                        columns=rows[0][-len(body[0]) + 1:])


def parse_tau(text) -> pd.DataFrame:
    """Per-season tau estimate and interval, kept as the printed strings."""
    found = re.findall(r"^tau (\d{4}-\d{2})\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$",
                       text, flags=re.M)
    if not found:
        raise SystemExit("no tau rows found")
    return pd.DataFrame(found, columns=["season", "estimate", "ci_low", "ci_high"]
                        ).set_index("season")


def parse_r(text, kind, group) -> tuple:
    """(estimate, low, high) for one year-over-year correlation at >=300."""
    pattern = (rf"^r {kind} \| {re.escape(group)} \| >={MIN_SHOTS}"
               r"\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$")
    found = re.findall(pattern, text, flags=re.M)
    if len(found) != 1:
        raise SystemExit(f"expected one line for r {kind} | {group}, got {len(found)}")
    return found[0]


# ---------------------------------------------------------------- shared style

def style(ax):
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def caption(fig, text, width):
    fig.text(0.01, -0.01, textwrap.fill(text, width), va="top", ha="left",
             fontsize=8.5, color=MUTED)


# ---------------------------------------------------------------- (a) tau

def figure_tau(report):
    tau = parse_tau(report)
    assert list(tau.index) == SEASONS, "unexpected seasons in tau table"
    ratings = load_ratings()
    run1 = parse_tau((REPORTS / "ratings_run1.txt").read_text())
    for season in SEASONS:
        tau2 = ratings.loc[ratings["season"] == season, "tau2"].iloc[0]
        check(f"tau {season}", np.sqrt(tau2) * 100, tau.loc[season, "estimate"], 3)
        if season in EARLIER:  # point estimates only; see Amendment 10(a)
            check(f"tau {season} vs run1", float(run1.loc[season, "estimate"]),
                  tau.loc[season, "estimate"], 3)

    t = tau.astype(float)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    style(ax)
    x = np.arange(len(t))
    ax.errorbar(x, t["estimate"],
                yerr=[t["estimate"] - t["ci_low"], t["ci_high"] - t["estimate"]],
                fmt="o", color=BLUE, markersize=7, linewidth=2, capsize=3)
    ax.set_xticks(x, t.index)
    ax.set_ylim(0, 10)
    ax.set_ylabel("tau (points per 100 shots)", color=MUTED)
    ax.set_title("Spread in true shot-making by season", color=INK, loc="left")
    caption(fig, "Tau is the estimated standard deviation of true shot-making among "
            "players with 300+ shots from 10 to 35 ft. Bars are 95% player-bootstrap "
            "intervals, from reports/final_2025-26/ratings.txt.", 120)
    return fig


# ---------------------------------------------------------------- (b) scatter

def load_ratings() -> pd.DataFrame:
    columns = ["PLAYER_ID", "season", "n", "raw", "shrunk", "tau2"]
    frames = [pd.read_parquet(PROCESSED / name, columns=columns)
              for name in ["ratings.parquet", f"ratings_{HOLDOUT}.parquet"]]
    ratings = pd.concat(frames, ignore_index=True)
    assert set(ratings["season"]) == set(SEASONS), "unexpected seasons in ratings"
    return ratings


def season_pair(ratings, first, second) -> pd.DataFrame:
    """Players with MIN_SHOTS or more in both seasons."""
    keep = ratings[ratings["n"] >= MIN_SHOTS]
    return keep[keep["season"] == first].merge(
        keep[keep["season"] == second], on="PLAYER_ID", suffixes=("_1", "_2"))


def figure_scatter(report):
    ratings = load_ratings()
    pair = season_pair(ratings, "2024-25", HOLDOUT)
    pooled = pd.concat([season_pair(ratings, a, b) for a, b in zip(SEASONS, SEASONS[1:])])

    counts = re.search(rf"^>={MIN_SHOTS}: (\d+) pairs.*\n\s+(\d+) in 2024-25 to 2025-26",
                       report, flags=re.M)
    check("pooled pair count", len(pooled), counts.group(1), 0)
    check("2024-25 to 2025-26 pair count", len(pair), counts.group(2), 0)

    r = {}
    for key, kind, group, data in [("raw", "raw", "2024-25 to 2025-26", pair),
                                   ("shrunk", "shrunk", "2024-25 to 2025-26", pair),
                                   ("pooled", "raw", "all 8 pairs", pooled)]:
        r[key] = parse_r(report, kind, group)
        check(f"r {kind} {group}", data[f"{kind}_1"].corr(data[f"{kind}_2"]), r[key][0], 3)

    x, y = pair["shrunk_1"] * 100, pair["shrunk_2"] * 100
    low = np.floor(min(x.min(), y.min()) - 1)
    high = np.ceil(max(x.max(), y.max()) + 1)
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    style(ax)
    ax.plot([low, high], [low, high], color=MUTED, linewidth=1, linestyle=":")
    ax.scatter(x, y, s=42, color=BLUE, edgecolor="white", linewidth=1)
    ax.set(xlim=(low, high), ylim=(low, high), aspect="equal")
    ax.set_xlabel("2024-25 shrunken rating", color=MUTED)
    ax.set_ylabel("2025-26 shrunken rating", color=MUTED)
    ax.set_title(f"2024-25 vs 2025-26: raw r {r['raw'][0]}, shrunken r "
                 f"{r['shrunk'][0]} ({len(pair)} player pairs)",
                 color=INK, loc="left", fontsize=11)
    caption(fig, "Points per 100 shots from 10 to 35 ft, relative to the season's "
            "all-shot mean; 300+ such shots in both seasons. Dotted line: same rating "
            f"both years. 95% intervals for this pair: raw [{r['raw'][1]}, "
            f"{r['raw'][2]}], shrunken [{r['shrunk'][1]}, {r['shrunk'][2]}]. Pooled "
            f"over eight pairs, raw r {r['pooled'][0]} [{r['pooled'][1]}, "
            f"{r['pooled'][2]}]. Quoted from reports/final_2025-26/ratings.txt.", 95)
    return fig


# ---------------------------------------------------------------- (c) calibration

def load_expectations() -> pd.DataFrame:
    columns = ["season", "SHOT_MADE_FLAG", "p_oof_player", "value"]
    earlier = pd.read_parquet(PROCESSED / "shot_expectations.parquet", columns=columns)
    holdout = pd.read_parquet(PROCESSED / f"shot_expectations_{HOLDOUT}.parquet",
                              columns=columns + ["SHOT_DISTANCE", "SHOT_TYPE"])
    shots = pd.concat([earlier, holdout], ignore_index=True)
    assert set(shots["season"]) == set(SEASONS), "unexpected seasons in expectations"
    return shots


# Duplicates the decile logic in ratings_expected.py; checked against its saved output for 2017-18 to 2024-25 to four decimals.
def decile_table(shots) -> pd.DataFrame:
    """Same deciles as ratings_expected.py: cut on predicted p within each season."""
    decile = shots.groupby("season")["p_oof_player"].transform(
        lambda p: pd.qcut(p, 10, labels=False, duplicates="drop") + 1)
    return shots.groupby(["season", decile.rename("decile")]).agg(
        predicted=("p_oof_player", "mean"), observed=("SHOT_MADE_FLAG", "mean"),
        n=("SHOT_MADE_FLAG", "size"))


def check_holdout(shots):
    """2025-26 deciles were never printed, so check what was: count and bands."""
    holdout = shots[shots["season"] == HOLDOUT]
    printed = re.search(r"([\d,]+) in-scope shots",
                        (FINAL / "ratings_expected.txt").read_text()).group(1)
    check("2025-26 shot count", len(holdout), printed.replace(",", ""), 0)

    three = holdout["SHOT_TYPE"].astype(str).str.startswith("3PT")
    near = holdout["SHOT_DISTANCE"] < 16
    resid = ((holdout["SHOT_MADE_FLAG"] - holdout["p_oof_player"])
             * holdout["value"] * 100)
    row = re.search(r"Mean residual per 100 shots by season and band\n.*\n.*\n"
                    r"2025-26\s+(\S+)\s+(\S+)\s+(\S+)",
                    (FINAL / "ratings.txt").read_text())
    for label, mask, value in zip(["10-15 ft", "16+ ft two", "three"],
                                  [~three & near, ~three & ~near, three], row.groups()):
        check(f"2025-26 residual {label}", resid[mask].mean(), value, 2)


def figure_calibration():
    shots = load_expectations()
    table = decile_table(shots)
    run2 = (REPORTS / "ratings_expected_run2.txt").read_text()
    for column in ["predicted", "observed"]:
        printed = table_after(run2, f"player folds | {column} by decile\n")
        for season in EARLIER:
            for decile, value in printed.loc[season].items():
                check(f"{column} {season} decile {decile}",
                      table.loc[(season, int(decile)), column], value, 4)
    check_holdout(shots)

    fig, axes = plt.subplots(3, 3, figsize=(9, 9), sharex=True, sharey=True)
    for ax, season in zip(axes.flat, SEASONS):
        t = table.loc[season]
        half_width = 1.96 * np.sqrt(t["observed"] * (1 - t["observed"]) / t["n"])
        style(ax)
        ax.plot([0.3, 0.5], [0.3, 0.5], color=MUTED, linewidth=1, linestyle=":")
        ax.errorbar(t["predicted"], t["observed"], yerr=half_width, fmt="o",
                    color=BLUE, markersize=5, linewidth=1.5, capsize=2)
        ax.set_title(season, color=INK, fontsize=10)
        ax.set_aspect("equal")
    # Fail rather than silently clip a point or an error bar.
    half = 1.96 * np.sqrt(table["observed"] * (1 - table["observed"]) / table["n"])
    lowest = min((table["observed"] - half).min(), table["predicted"].min())
    highest = max((table["observed"] + half).max(), table["predicted"].max())
    limits = (np.floor(lowest * 50) / 50, np.ceil(highest * 50) / 50)
    axes[0, 0].set(xlim=limits, ylim=limits)
    fig.supxlabel("predicted make rate", color=MUTED)
    fig.supylabel("observed make rate", color=MUTED)
    fig.suptitle("Calibration by predicted-probability decile, 10 to 35 ft", color=INK)
    fig.tight_layout()
    caption(fig, "Primary spline logistic, out-of-fold predictions. Dotted line: perfect "
            "calibration. Error bars: 95% binomial intervals on the observed rate "
            "(normal approximation). These intervals treat shots as independent and are "
            "probably too narrow, so read them as at least that wide. The 2025-26 decile "
            "table is computed from the saved shot_expectations_2025-26.parquet and was "
            "not printed in the final reports.", 135)
    return fig


# ---------------------------------------------------------------- (d) dunks

def dunk_table() -> pd.DataFrame:
    shots = pd.read_parquet(PROCESSED / "shots.parquet",
                            columns=["season", "ACTION_TYPE", "SHOT_DISTANCE"],
                            filters=[("season", "in", LOCATION_SEASONS)])
    dunks = shots[shots["ACTION_TYPE"].astype(str).str.contains("Dunk")]
    season = dunks["season"].astype(str)
    feet = dunks["SHOT_DISTANCE"].clip(upper=3).map(dict(enumerate(DUNK_BINS)))
    table = pd.crosstab(season, feet, normalize="index")[DUNK_BINS] * 100
    table.insert(0, "dunks", season.value_counts())
    assert list(table.index) == LOCATION_SEASONS, "unexpected seasons in dunk table"
    return table


def figure_dunks():
    table = dunk_table()
    report = (FINAL / "check_location_break.txt").read_text()
    block = report.split("a. Dunk labels", 1)[1].split("\n\n", 1)[0]
    rows = {line.split()[0]: line.split()[1:6] for line in block.splitlines()
            if re.match(r"\d{4}-\d{2}\s", line)}
    for season in LOCATION_SEASONS:
        check(f"dunk count {season}", table.loc[season, "dunks"], rows[season][0], 0)
        for column, printed in zip(DUNK_BINS, rows[season][1:]):
            check(f"dunks {column} {season}", table.loc[season, column], printed, 2)

    fig, ax = plt.subplots(figsize=(9, 5))
    style(ax)
    ax.grid(axis="x", visible=False)
    x = np.arange(len(table))
    bottom = np.zeros(len(table))
    for column, colour in zip(DUNK_BINS, RAMP):
        ax.bar(x, table[column], bottom=bottom, width=0.7, color=colour,
               edgecolor="white", linewidth=1, label=column)
        bottom += table[column].to_numpy()
    for i, share in enumerate(table["3+ ft"]):
        ax.text(i, 101, f"{share:.1f}", ha="center", fontsize=8, color=INK)
    for position, year in [(1.5, "2017"), (4.5, "2020")]:
        ax.axvline(position, ymax=105.5 / 112, color=INK, linewidth=1.2,
                   linestyle="--")  # stop below the year label
        ax.text(position, 107, year, ha="center", fontsize=9, color=INK)
    ax.set_xticks(x, table.index, fontsize=8)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("share of dunks (%)", color=MUTED)
    ax.set_title("Recorded dunk distance by season (number above each bar: % at 3+ ft)",
                 color=INK, loc="left", fontsize=11)
    ax.legend(title="SHOT_DISTANCE", frameon=False, bbox_to_anchor=(1, 1),
              loc="upper left", reverse=True)
    caption(fig, "The 2017 line marks the change in how dunk locations are recorded; the "
            "2020 line marks the change in shots recorded at (0,0). Dunks at 3+ ft were "
            f"{table.loc[HOLDOUT, '3+ ft']:.1f}% in 2025-26 against "
            f"{table.loc['2024-25', '3+ ft']:.1f}% in 2024-25, so the rise is not steady. "
            "No cause is claimed.", 130)
    return fig


def main():
    report = (FINAL / "ratings.txt").read_text()
    # Build (and so check) all four before writing any of them.
    figures = {
        "tau_by_season": figure_tau(report),
        "ratings_scatter": figure_scatter(report),
        "calibration_by_season": figure_calibration(),
        "dunk_distance": figure_dunks(),
    }
    OUT_DIR.mkdir(exist_ok=True)
    for name, fig in figures.items():
        path = OUT_DIR / f"{name}.png"
        fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
