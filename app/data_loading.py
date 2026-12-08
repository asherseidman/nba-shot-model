"""Reading and shaping what the app shows. No Streamlit calls, so it is easy to test.

Sources: app/data/, README.md and reports/figures/. Nothing shot-level.
"""

import math
import re
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RATINGS_PATH = ROOT / "app" / "data" / "ratings_public.parquet"
TAU_PATH = ROOT / "app" / "data" / "tau_by_season.csv"
README_PATH = ROOT / "README.md"

ALLOWED_COLUMNS = ["PLAYER_ID", "PLAYER_NAME", "season", "shots", "raw_mean",
                   "posterior_mean", "posterior_sd", "mu_hat", "ci_low", "ci_high"]
PER_SHOT = ["raw_mean", "posterior_mean", "posterior_sd", "mu_hat", "ci_low", "ci_high"]
PER = 100  # ratings are stored per shot and shown per 100 shots

SORTS = {"Name (A to Z)": ("name_key", True),
         "Rating, high to low": ("posterior_mean", False),
         "Rating, low to high": ("posterior_mean", True)}


def plain(name: str) -> str:
    """Lower case without accents, so 'doncic' finds 'Dončić'."""
    decomposed = unicodedata.normalize("NFKD", name)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


def load_ratings(path=RATINGS_PATH) -> pd.DataFrame:
    """The public ratings, in points per 100 shots. Refuses unexpected columns."""
    ratings = pd.read_parquet(path)
    if list(ratings.columns) != ALLOWED_COLUMNS:
        raise ValueError(f"unexpected columns in {path}: {list(ratings.columns)}")
    ratings[PER_SHOT] = ratings[PER_SHOT] * PER
    ratings["vs_typical"] = ratings["posterior_mean"] - ratings["mu_hat"]
    ratings["name_key"] = ratings["PLAYER_NAME"].map(plain)
    return ratings


def load_tau(path=TAU_PATH) -> pd.DataFrame:
    """Per-season tau, already in points per 100 shots, as the printed strings."""
    return pd.read_csv(path, dtype=str)


def interval_level(ratings: pd.DataFrame) -> int:
    """Coverage in percent, worked out from how wide the stored intervals are."""
    z = ((ratings["ci_high"] - ratings["posterior_mean"]) / ratings["posterior_sd"]).median()
    return round(100 * math.erf(z / math.sqrt(2)))


def select_players(ratings, season, search="", sort="Name (A to Z)", rows=None):
    """(rows to show, number of matches). Search and sort come before the row limit."""
    found = ratings[ratings["season"] == season]
    if search.strip():
        found = found[found["name_key"].str.contains(plain(search.strip()), regex=False)]
    column, ascending = SORTS[sort]
    found = found.sort_values([column, "name_key"], ascending=[ascending, True])
    return (found if rows is None else found.head(rows)), len(found)


def display_table(rows: pd.DataFrame, first: str, level: int) -> pd.DataFrame:
    """Formatted strings. Every rating sits next to its interval; there is no rank."""
    label = {"PLAYER_NAME": "Player", "season": "Season"}[first]
    return pd.DataFrame({
        label: rows[first],
        "In-scope shots": rows["shots"].map("{:,}".format),
        "Posterior mean": rows["posterior_mean"].map("{:+.1f}".format),
        f"{level}% interval": [f"{low:+.1f} to {high:+.1f}"
                               for low, high in zip(rows["ci_low"], rows["ci_high"])],
        "vs typical qualifier": rows["vs_typical"].map("{:+.1f}".format),
    })


def readme_text(path=README_PATH) -> str:
    return Path(path).read_text(encoding="utf-8")


def readme_section(text: str, title: str) -> str:
    """The body under '## title', up to the next '## ' heading."""
    found = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", text, flags=re.M | re.S)
    if not found:
        raise ValueError(f"README.md has no section '## {title}'")
    return found.group(1).strip()


def readme_bullet(text: str, label: str) -> str:
    """The one-line bullet that starts '- **label:**', without the dash."""
    found = re.search(rf"^- (\*\*{re.escape(label)}:\*\*.*)$", text, flags=re.M)
    if not found:
        raise ValueError(f"README.md has no bullet '{label}'")
    return found.group(1)


def readme_figures(text: str) -> list:
    """(alt text, path, caption) for each figure in the Figures section."""
    found = re.findall(r"^!\[(.*?)\]\((reports/figures/.*?)\)\n\n(.+)$",
                       readme_section(text, "Figures"), flags=re.M)
    if not found:
        raise ValueError("README.md lists no figures")
    return [(alt, ROOT / path, caption) for alt, path, caption in found]
