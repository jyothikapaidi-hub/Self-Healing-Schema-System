"""
schema_healer.py – Orchestrates the full schema healing pipeline.

Pipeline stages
---------------
1. Check Ollama health
2. Run MatchEngine (exact → normalised → fuzzy → AI)
3. Run SchemaValidator
4. Reconstruct DataFrame with healed schema
5. Return HealingResult
"""

import json
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd
import requests

from config import (
    AI_CONFIDENCE_THRESHOLD,
    OLLAMA_GENERATE,
    OLLAMA_MODEL,
    OLLAMA_RETRY_DELAY,
    OLLAMA_RETRIES,
    OLLAMA_TAGS,
    OLLAMA_TIMEOUT,
)
from logger import logger
from matcher import MatchEngine, MatchReport, MatchResult
from utils import extract_json
from validator import SchemaValidator, ValidationReport


# ─────────────────────────────────────────────────────────────────────────────
# Ollama helpers
# ─────────────────────────────────────────────────────────────────────────────

def check_ollama() -> bool:
    """Return True if the local Ollama server is reachable."""
    try:
        r = requests.get(OLLAMA_TAGS, timeout=5)
        return r.status_code == 200
    except Exception:
        return False


def _call_ollama_with_retry(payload: dict) -> Optional[dict]:
    """POST to Ollama with exponential-ish retry."""
    for attempt in range(1, OLLAMA_RETRIES + 1):
        try:
            r = requests.post(OLLAMA_GENERATE, json=payload, timeout=OLLAMA_TIMEOUT)
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            logger.warning("Ollama attempt %d/%d failed: %s", attempt, OLLAMA_RETRIES, exc)
            if attempt < OLLAMA_RETRIES:
                time.sleep(OLLAMA_RETRY_DELAY * attempt)
    return None


# ─────────────────────────────────────────────────────────────────────────────
# AI matching callable (injected into MatchEngine)
# ─────────────────────────────────────────────────────────────────────────────

def _ai_match_columns(
    unmatched_expected: List[str],
    unmatched_actual: List[str],
) -> List[MatchResult]:
    """
    Call the LLM with only the unresolved columns.

    The prompt enforces a strict JSON response with confidence scores so we can
    threshold-filter weak/hallucinated mappings before accepting them.
    """
    if not unmatched_expected or not unmatched_actual:
        return []

    prompt = f"""You are a senior data engineer specialising in schema reconciliation.

TASK:
Map each column in "Actual Columns" to the best matching column in "Expected Columns".
Consider: abbreviations, typos, business synonyms, different naming conventions.

Expected Columns:
{json.dumps(unmatched_expected, indent=2)}

Actual Columns:
{json.dumps(unmatched_actual, indent=2)}

RULES:
- Only map an actual column if you are confident it matches an expected column.
- Each actual column maps to AT MOST one expected column.
- Each expected column can receive AT MOST one actual column.
- Include a confidence score between 0.0 and 1.0.
- If no good match exists, omit that actual column.

Respond with ONLY a valid JSON object in this exact format:
{{
  "mappings": [
    {{"actual": "actual_col_name", "expected": "expected_col_name", "confidence": 0.95}},
    ...
  ]
}}
"""

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "format": "json",
    }

    logger.info("Sending %d unmatched columns to LLM", len(unmatched_actual))
    raw = _call_ollama_with_retry(payload)
    if raw is None:
        raise RuntimeError("Ollama AI matching failed after retries.")

    response_text = raw.get("response", "{}")
    parsed = extract_json(response_text)

    if not parsed or "mappings" not in parsed:
        logger.warning("LLM returned unexpected structure: %s", response_text[:200])
        return []

    results: List[MatchResult] = []
    expected_set = set(unmatched_expected)
    actual_set   = set(unmatched_actual)

    for item in parsed["mappings"]:
        actual     = item.get("actual", "")
        expected   = item.get("expected", "")
        confidence = float(item.get("confidence", 0.0))

        if actual not in actual_set or expected not in expected_set:
            logger.debug("AI returned out-of-scope mapping %s→%s – skipped", actual, expected)
            continue
        if confidence < AI_CONFIDENCE_THRESHOLD:
            logger.debug(
                "AI mapping %s→%s confidence %.2f below threshold – skipped",
                actual, expected, confidence,
            )
            continue

        results.append(
            MatchResult(
                source_col=actual,
                target_col=expected,
                strategy="ai",
                confidence=confidence,
            )
        )
        # Remove from sets to enforce 1-to-1 constraint
        actual_set.discard(actual)
        expected_set.discard(expected)

    logger.info("AI returned %d accepted mappings", len(results))
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Healing result
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class HealingResult:
    healed_df:        pd.DataFrame
    match_report:     MatchReport
    validation_report: ValidationReport
    mapping:          Dict[str, str]          # actual → expected
    strategy_summary: Dict[str, int] = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def heal_schema(
    incoming_df: pd.DataFrame,
    expected_schema: List[str],
) -> HealingResult:
    """
    Full schema healing pipeline.

    Parameters
    ----------
    incoming_df : pd.DataFrame
        The raw uploaded DataFrame.
    expected_schema : List[str]
        Ordered list of target column names (as-is from expected CSV).

    Returns
    -------
    HealingResult
        Contains the healed DataFrame, match report, validation report, and mapping.
    """
    t0 = time.perf_counter()
    actual_cols = list(incoming_df.columns)

    logger.info(
        "=== Schema Healing Started | expected=%d actual=%d ===",
        len(expected_schema), len(actual_cols),
    )

    # ── Build engine with AI callable injected ───────────────────────────────
    engine = MatchEngine(ai_call=_ai_match_columns)

    # ── Run matching ─────────────────────────────────────────────────────────
    match_report = engine.match(expected_schema, actual_cols)

    mapping = match_report.mapping   # {actual_col: expected_col}

    # ── Validate ─────────────────────────────────────────────────────────────
    validator = SchemaValidator(expected_schema, mapping, actual_cols)
    val_report = validator.validate()

    # ── Reconstruct DataFrame ─────────────────────────────────────────────────
    healed_df = _reconstruct(incoming_df, expected_schema, mapping)

    strategy_summary = {
        "exact":      len(match_report.exact_matches),
        "normalized": len(match_report.normalized_matches),
        "fuzzy":      len(match_report.fuzzy_matches),
        "ai":         len(match_report.ai_matches),
        "unmatched":  len(match_report.unmatched_expected),
    }

    logger.info(
        "=== Healing Complete | %.2fs | %s ===",
        time.perf_counter() - t0,
        strategy_summary,
    )

    return HealingResult(
        healed_df=healed_df,
        match_report=match_report,
        validation_report=val_report,
        mapping=mapping,
        strategy_summary=strategy_summary,
    )


def _reconstruct(
    df: pd.DataFrame,
    expected_schema: List[str],
    mapping: Dict[str, str],
) -> pd.DataFrame:
    """
    Apply the mapping and reorder columns to match expected schema exactly.

    Columns in expected_schema that could not be mapped get an empty (NaN)
    column rather than crashing, so partial results are still useful.
    """
    renamed = df.rename(columns=mapping)

    # Add any missing expected columns as NaN columns
    for col in expected_schema:
        if col not in renamed.columns:
            renamed[col] = None

    # Select only expected columns in the correct order
    healed = renamed[expected_schema]

    logger.info(
        "Reconstructed DataFrame | shape=%s", healed.shape
    )
    return healed