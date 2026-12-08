"""Amendment 5: descriptive analyses. Aggregates only; no name column is used.

Reads 2017-18 through 2024-25. --final (Amendment 8) reads 2025-26 alone: the
Amendment 5(a) reliability table and the ACTION_TYPE sensitivity.
"""

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import spearmanr

from evaluate import HOLDOUT_SEASON
from features import build_features, load_modeling_table
from final_run import is_final, require_seasons
from ratings import (N_BOOTSTRAP, N_SIMULATIONS, PROCESSED, build_ratings, pooled_tau2,
                     rate_season, reliability_gap, yearly_pairs)
from ratings_expected import (FINAL_PATH, MAX_FEET, MIN_SHOTS, SEASONS, SEED, SLOPE_RANGE,
                              candidates, fit_logit_line, oof_probabilities, recalibrate)
from shrinkage import estimate_tau2, implied_reliability, player_summary

PRIMARY_FEET = 10
TEAM_SHARE = 0.80
GROUP_PATTERNS = [("dunk", "dunk"), ("hook", "hook"), ("layup", "layup|finger roll"),
                  ("step_back", "step back"), ("pull_up", "pull"),
                  ("floater", "floating"), ("fadeaway", "fadeaway|turnaround")]


def load_scope(min_feet, seasons=SEASONS) -> pd.DataFrame:
    shots = load_modeling_table(MAX_FEET, seasons=seasons)
    shots = shots[shots["SHOT_DISTANCE"] >= min_feet].reset_index(drop=True)
    shots = shots[["season", "GAME_ID", "GAME_EVENT_ID", "PLAYER_ID", "TEAM_ID",
                   "SHOT_MADE_FLAG", "SHOT_TYPE", "SHOT_DISTANCE", "LOC_X", "LOC_Y",
                   "ACTION_TYPE"]].copy()
    shots["season"] = shots["season"].astype(str)
    shots["GAME_ID"] = shots["GAME_ID"].astype(str)
    shots["value"] = np.where(shots["SHOT_TYPE"].astype(str).str.startswith("3PT"), 3, 2)
    assert set(shots["season"]) == set(seasons), "unexpected seasons loaded"
    return shots


def action_features(shots) -> pd.DataFrame:
    """Dummies for the fixed keyword groups (jump_shot is the reference) and is_bank."""
    label = shots["ACTION_TYPE"].astype(str).str.lower()
    group = np.select([label.str.contains(pattern) for _, pattern in GROUP_PATTERNS],
                      [name for name, _ in GROUP_PATTERNS], default="jump_shot")
    columns = {f"group_{name}": (group == name).astype(int) for name, _ in GROUP_PATTERNS}
    columns["is_bank"] = label.str.contains("bank").astype(int)
    return pd.DataFrame(columns, index=shots.index)


def expected_values(shots, X, name, seasons=SEASONS, return_raw=False):
    """Spline logistic, player folds, plus the Amendment 1 calibration gate."""
    p = oof_probabilities(shots, X, candidates()["S"], "PLAYER_ID", SEED, seasons)
    slopes = []
    for season in seasons:
        mask = (shots["season"] == season).to_numpy()
        y = shots["SHOT_MADE_FLAG"].to_numpy()[mask].astype(float)
        slopes.append(fit_logit_line(logit(p[mask]), y, np.ones(mask.sum()))[1])
    outside = any(not SLOPE_RANGE[0] <= s <= SLOPE_RANGE[1] for s in slopes)
    print(f"{name}: calibration slopes {min(slopes):.3f} to {max(slopes):.3f}; "
          f"{'recalibrated' if outside else 'no recalibration'}")
    gated = recalibrate(shots, p, seasons) if outside else p
    return (gated, p) if return_raw else gated


# ---------------------------------------------------------------- (a)

def print_reliability(shots, ratings, seasons=SEASONS):
    rng = np.random.default_rng(SEED)  # same draws as run 1
    rows = []
    for season in seasons:
        df = shots[shots["season"] == season]
        resid = df["value"] * (df["SHOT_MADE_FLAG"] - df["p"])
        df = df.assign(residual=resid - resid.mean(), half=df["GAME_ID"].astype(int) % 2)
        r_season = ratings[ratings["season"] == season]
        q = r_season[r_season["qualifies"]]
        halves = [player_summary(df[df["half"] == h], "residual", "value", "p",
                                 "PLAYER_ID").loc[q["PLAYER_ID"]] for h in (0, 1)]
        a, b = (h["mean"].to_numpy() for h in halves)
        n_a, n_b = (h["n"].to_numpy() for h in halves)
        v_a, v_b = (h["sampling_var"].to_numpy() for h in halves)
        gap, implied_half, r, sb = reliability_gap(a, b, n_a, n_b, v_a, v_b)

        tau2, mu = r_season[["tau2", "mu"]].iloc[0]
        null = []
        for _ in range(N_SIMULATIONS):
            skill = rng.normal(mu, np.sqrt(tau2), len(q))
            null.append(reliability_gap(rng.normal(skill, np.sqrt(v_a)),
                                        rng.normal(skill, np.sqrt(v_b)),
                                        n_a, n_b, v_a, v_b)[0])
        below = np.mean(np.array(null) <= gap)
        rows.append({"season": season, "half r": r, "implied half": implied_half,
                     "spearman_brown": sb,
                     "implied full": implied_reliability(q["sampling_var"], tau2).mean(),
                     "gap": gap, "null percentile": below * 100,
                     "two-sided p": min(1.0, 2 * min(below, 1 - below))})
    print("\n(a) Reliability in matching units: half r vs implied half; "
          "spearman_brown vs implied full")
    print(pd.DataFrame(rows).to_string(index=False, float_format="%.3f"))


# ---------------------------------------------------------------- (b)

def main_team(shots) -> pd.DataFrame:
    """Each player-season's most frequent team and its share of in-scope shots."""
    counts = shots.groupby(["season", "PLAYER_ID", "TEAM_ID"]).size().rename("shots")
    counts = counts.reset_index()
    total = counts.groupby(["season", "PLAYER_ID"])["shots"].transform("sum")
    counts["share"] = counts["shots"] / total
    return counts.sort_values("share").drop_duplicates(["season", "PLAYER_ID"], keep="last")


def group_stats(pairs, w, tau2) -> dict:
    """Correlations and cov/tau^2 for one group; w = bootstrap weight per pair."""
    out = {}
    for kind in ["raw", "shrunk"]:
        x, y = pairs[f"{kind}_1"], pairs[f"{kind}_2"]
        mx, my = np.average(x, weights=w), np.average(y, weights=w)
        cov = np.average((x - mx) * (y - my), weights=w)
        out[f"r {kind}"] = cov / np.sqrt(np.average((x - mx) ** 2, weights=w)
                                         * np.average((y - my) ** 2, weights=w))
    products, tau_sum, df_sum = 0.0, 0.0, 0.0
    for first, second in zip(SEASONS, SEASONS[1:]):
        m = pairs["pair"] == first
        n = w[m].sum()
        if n < 2:
            continue
        x, y = pairs["raw_1"][m], pairs["raw_2"][m]
        products += np.sum(w[m] * (x - np.average(x, weights=w[m]))
                           * (y - np.average(y, weights=w[m])))
        tau_sum += (tau2[first] + tau2[second]) / 2 * (n - 1)
        df_sum += n - 1
    out["cov/tau^2"] = (products / df_sum) / (tau_sum / df_sum)
    return out


def print_movers(shots, ratings):
    pairs = yearly_pairs(ratings, MIN_SHOTS)
    teams = main_team(shots).set_index(["season", "PLAYER_ID"])
    next_season = dict(zip(SEASONS, SEASONS[1:]))
    first = teams.loc[list(zip(pairs["pair"], pairs["PLAYER_ID"]))]
    second = teams.loc[list(zip(pairs["pair"].map(next_season), pairs["PLAYER_ID"]))]
    settled = ((first["share"].to_numpy() >= TEAM_SHARE)
               & (second["share"].to_numpy() >= TEAM_SHARE))
    same = first["TEAM_ID"].to_numpy() == second["TEAM_ID"].to_numpy()
    pairs["group"] = np.select([settled & same, settled & ~same],
                               ["stayers", "movers"], default="excluded")

    counts = pd.crosstab(pairs["pair"], pairs["group"], margins=True, margins_name="total")
    print("\n(b) Pair counts by first season of the pair")
    print(counts.to_string())

    players = pd.Index(ratings["PLAYER_ID"].unique())
    code = players.get_indexer(pairs["PLAYER_ID"])
    qualifiers = [(s, players.get_indexer(g["PLAYER_ID"]), g["raw"].to_numpy(),
                   g["sampling_var"].to_numpy())
                  for s, g in ratings[ratings["qualifies"]].groupby("season")]
    groups = {}
    for name in ["stayers", "movers", "all pairs"]:
        mask = np.full(len(pairs), True) if name == "all pairs" else pairs["group"] == name
        groups[name] = ({c: pairs.loc[mask, c].to_numpy() for c in
                         ["pair", "raw_1", "raw_2", "shrunk_1", "shrunk_2"]}, code[mask])

    def stats(times):
        tau2 = {s: estimate_tau2(np.repeat(raw, times[c]), np.repeat(var, times[c]))
                for s, c, raw, var in qualifiers}
        out = {}
        for name, (data, codes) in groups.items():
            w = times[codes]
            use = w > 0
            result = group_stats({k: v[use] for k, v in data.items()}, w[use], tau2)
            out.update({(name, key): value for key, value in result.items()})
        for key in ["r raw", "r shrunk", "cov/tau^2"]:
            out[("movers - stayers", key)] = out[("movers", key)] - out[("stayers", key)]
        return out

    estimate = stats(np.ones(len(players), dtype=int))
    rng = np.random.default_rng(SEED)
    draws = pd.DataFrame([stats(np.bincount(rng.integers(0, len(players), len(players)),
                                            minlength=len(players)))
                          for _ in range(N_BOOTSTRAP)])
    table = pd.DataFrame({"estimate": pd.Series(estimate),
                          "ci_low": draws.quantile(0.025),
                          "ci_high": draws.quantile(0.975)}).loc[list(estimate)]
    sizes = {name: (len(codes), len(np.unique(codes))) for name, (_, codes) in groups.items()}
    print("\n" + " | ".join(f"{k}: {n} pairs, {p} players" for k, (n, p) in sizes.items()))
    print(table.to_string(float_format="%.3f"))


# ---------------------------------------------------------------- (c)

def rate_all(shots, seasons=SEASONS) -> pd.DataFrame:
    frames = []
    for season in seasons:
        table, tau2, _ = rate_season(shots[shots["season"] == season], p_col="p")
        frames.append(table.assign(season=season, tau2=tau2))
    return pd.concat(frames).reset_index().rename(columns={"mean": "raw"})


def compare(primary, variant, name, with_pairs=True):
    keys = ["season", "PLAYER_ID"]
    both = primary[primary["n"] >= MIN_SHOTS].merge(
        variant[variant["n"] >= MIN_SHOTS], on=keys, suffixes=("_primary", "_variant"))
    rows, inputs = [], {"primary": ([], []), "variant": ([], [])}
    for season, g in both.groupby("season"):
        row = {"season": season, "players": len(g),
               "spearman": spearmanr(g["shrunk_primary"], g["shrunk_variant"]).statistic,
               "abs diff/100": (g["shrunk_primary"] - g["shrunk_variant"]).abs().mean() * 100}
        for which in ["primary", "variant"]:
            mean, var = g[f"raw_{which}"].to_numpy(), g[f"sampling_var_{which}"].to_numpy()
            row[f"tau {which}"] = np.sqrt(estimate_tau2(mean, var)) * 100
            inputs[which][0].append(mean)
            inputs[which][1].append(var)
        rows.append(row)
    table = pd.DataFrame(rows)
    print(f"\n(c) {name} vs primary, players with >= {MIN_SHOTS} shots under both")
    print(table.to_string(index=False, float_format="%.4f"))
    print(f"mean spearman {table['spearman'].mean():.4f} | mean abs diff/100 "
          f"{table['abs diff/100'].mean():.4f}")

    if not with_pairs:  # a single season has no consecutive pairs
        return []

    footer, pair_keys = [], []
    for which, source in [("primary", primary), ("variant", variant)]:
        members = source.merge(both[keys], on=keys)
        pairs = yearly_pairs(members, 0)  # membership already applied
        pair_keys.append(set(zip(pairs["pair"], pairs["PLAYER_ID"])))
        footer.append({"comparison": name, "model": which, "pairs": len(pairs),
                       "pooled tau": np.sqrt(pooled_tau2(*inputs[which])) * 100,
                       "r raw": pairs["raw_1"].corr(pairs["raw_2"]),
                       "r shrunk": pairs["shrunk_1"].corr(pairs["shrunk_2"])})
    assert pair_keys[0] == pair_keys[1], "primary and variant pairs differ"
    print(pd.DataFrame(footer).to_string(index=False, float_format="%.3f"))
    return footer


def run_final():
    season = [HOLDOUT_SEASON]
    saved = pd.read_parquet(FINAL_PATH)
    require_seasons(saved, season)
    base = load_scope(PRIMARY_FEET, season)
    base = base.merge(saved[["GAME_ID", "GAME_EVENT_ID", "p_oof_player", "p_oof_raw"]],
                      on=["GAME_ID", "GAME_EVENT_ID"], validate="one_to_one")
    assert len(base) == len(saved), "shot keys do not match the saved file"

    shots = load_scope(PRIMARY_FEET, season)
    X = build_features(shots).join(action_features(shots))
    gated, raw = expected_values(shots, X, "ACTION_TYPE", season, return_raw=True)

    versions = [("primary", "p_oof_player", gated)]
    if not (np.allclose(base["p_oof_player"], base["p_oof_raw"])
            and np.allclose(gated, raw)):  # either gate triggered
        versions.append(("unrecalibrated", "p_oof_raw", raw))
    for label, column, variant_p in versions:
        print(f"\n===== {label} version =====")
        df = base.assign(p=base[column], p_oof_player=base[column])
        print_reliability(df, build_ratings(df, season, out_path=None), season)
        compare(rate_all(df, season), rate_all(shots.assign(p=variant_p), season),
                "ACTION_TYPE", with_pairs=False)
    # Amendment 9(c): no script saves variant ratings, so there is nothing to join.
    print("\n2024-25 to 2025-26 year-over-year correlation under the ACTION_TYPE "
          "variant: not computed, because its 2024-25 ratings are not saved on disk.")


def main(argv=None):
    if is_final(argv):
        return run_final()
    base = load_scope(PRIMARY_FEET)
    saved = pd.read_parquet(PROCESSED / "shot_expectations.parquet")
    base = base.merge(saved[["GAME_ID", "GAME_EVENT_ID", "p_oof_player"]],
                      on=["GAME_ID", "GAME_EVENT_ID"], how="left", validate="one_to_one")
    assert len(base) == len(saved), "shot keys do not match the saved file"
    refit = expected_values(base, build_features(base), "primary 10 ft")
    assert np.allclose(refit, base["p_oof_player"]), "could not reproduce saved p"
    base["p"] = base["p_oof_player"]

    ratings = pd.read_parquet(PROCESSED / "ratings.parquet")
    require_seasons(ratings, SEASONS)
    print_reliability(base, ratings)
    print_movers(base, ratings)

    print()
    primary = rate_all(base)
    footers = []
    for name, feet in [("8 ft cutoff", 8), ("12 ft cutoff", 12), ("ACTION_TYPE", 10)]:
        shots = load_scope(feet)
        X = build_features(shots)
        if name == "ACTION_TYPE":
            X = X.join(action_features(shots))
        shots["p"] = expected_values(shots, X, name)
        footers += compare(primary, rate_all(shots), name)
    print("\nAll variant comparisons: same players and pairs within each comparison")
    print(pd.DataFrame(footers).to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
