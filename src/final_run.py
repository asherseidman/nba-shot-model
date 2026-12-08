"""Guards shared by the --final runs (Amendment 8)."""

import argparse

from evaluate import HOLDOUT_SEASON


def is_final(argv=None) -> bool:
    """True only if --final was passed. Unknown arguments are an error."""
    # allow_abbrev=False: "--fin" must not count as --final.
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--final", action="store_true",
                        help=f"include {HOLDOUT_SEASON}; run once (Amendment 8)")
    return parser.parse_args(argv).final


def refuse_existing(path):
    """A final output is written once; keep the old one before any bug-fix rerun."""
    if path.exists():
        raise SystemExit(f"{path} already exists. See Amendment 8(d) before rerunning.")


def require_seasons(df, seasons):
    found = sorted(set(df["season"].astype(str)))
    if found != sorted(seasons):
        raise SystemExit(f"expected seasons {sorted(seasons)}, found {found}")
