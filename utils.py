"""
utils.py – Pure helper utilities shared across the project.

Responsibilities
----------------
- Column normalisation (lowercase, strip, collapse separators)
- Reading the expected schema CSV
- Building a side-by-side comparison DataFrame
- Safe JSON extraction from LLM text responses
"""

import json
import re
from typing import List, Optional

import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# Normalisation
# ─────────────────────────────────────────────────────────────────────────────

def normalize_column(col: str) -> str:
    """
    Normalise a single column name to a canonical form for comparison.

    Steps
    -----
    1. Cast to str and strip surrounding whitespace.
    2. Lowercase.
    3. Replace underscores and hyphens with a single space.
    4. Remove any remaining non-alphanumeric, non-space characters.
    5. Collapse multiple spaces to one and strip again.

    Examples
    --------
    >>> normalize_column("Radius_Mean")
    'radius mean'
    >>> normalize_column("RADIUS-MEAN")
    'radius mean'
    >>> normalize_column("  radius__mean  ")
    'radius mean'
    """
    col = str(col).strip().lower()
    col = col.replace("_", " ").replace("-", " ")
    col = re.sub(r"[^a-z0-9 ]", "", col)
    col = re.sub(r"\s+", " ", col).strip()
    return col


def normalize_columns(columns) -> List[str]:
    """Return a list of normalised column names from an iterable."""
    return [normalize_column(c) for c in columns]


# ─────────────────────────────────────────────────────────────────────────────
# Schema IO
# ─────────────────────────────────────────────────────────────────────────────

def read_expected_schema(schema_df: pd.DataFrame) -> List[str]:
    """
    Parse the expected-schema CSV.

    The CSV must have at least one column. The first column is assumed to
    contain the expected column names (one per row, first row is the header).

    Returns the names **as-is** (not normalised) so the final healed DataFrame
    matches exactly what downstream systems expect.
    """
    raw = (
        schema_df.iloc[:, 0]
        .dropna()
        .astype(str)
        .str.strip()
        .tolist()
    )
    # Drop the literal header if it slipped through (e.g. "expected_column_name")
    if raw and raw[0].lower().replace(" ", "_") == "expected_column_name":
        raw = raw[1:]
    return raw


# ─────────────────────────────────────────────────────────────────────────────
# Comparison DataFrame
# ─────────────────────────────────────────────────────────────────────────────

def build_comparison_df(
    expected_cols: List[str],
    actual_cols: List[str],
) -> pd.DataFrame:
    """
    Side-by-side DataFrame of expected vs. incoming columns.
    Pads the shorter list with empty strings so lengths match.
    """
    max_len = max(len(expected_cols), len(actual_cols))
    pad = lambda lst: lst + [""] * (max_len - len(lst))  # noqa: E731
    return pd.DataFrame(
        {
            "Expected Columns": pad(expected_cols),
            "Incoming Columns": pad(list(actual_cols)),
        }
    )


# ─────────────────────────────────────────────────────────────────────────────
# JSON extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_json(text: str) -> Optional[dict]:
    """
    Attempt to extract a JSON object from a raw LLM response string.

    Tries three strategies in order:
    1. Direct ``json.loads`` on the entire text.
    2. Regex extraction of the first ``{...}`` block.
    3. Returns ``None`` if all strategies fail.
    """
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try extracting the first {...} block (handles markdown-fenced responses)
    match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    return None