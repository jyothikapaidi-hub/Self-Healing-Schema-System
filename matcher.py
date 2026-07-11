"""
matcher.py – Multi-stage column-matching engine.

Pipeline
--------
Stage 1 – Exact match on original names
Stage 2 – Exact match on normalised names
Stage 3 – Fuzzy match via rapidfuzz
Stage 4 – AI / LLM match for remaining unmatched columns

Only columns that survive all three deterministic stages reach the LLM,
keeping latency and token usage minimal.
"""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from rapidfuzz import fuzz, process as rf_process

from config import FUZZY_THRESHOLD
from logger import logger
from utils import normalize_column


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class MatchResult:
    """Represents a single column mapping with its provenance and confidence."""
    source_col:    str
    target_col:    str
    strategy:      str   # "exact" | "normalized" | "fuzzy" | "ai"
    confidence:    float  # 0.0 – 1.0
    fuzzy_score:   Optional[float] = None  # rapidfuzz score (0-100)


@dataclass
class MatchReport:
    """Aggregated result produced by the MatchEngine."""
    matched:   List[MatchResult] = field(default_factory=list)
    unmatched_expected: List[str] = field(default_factory=list)   # expected cols with no match
    unmatched_actual:   List[str] = field(default_factory=list)    # actual cols not mapped
    elapsed_seconds: float = 0.0

    # ── convenience helpers ──────────────────────────────────────────────────
    @property
    def mapping(self) -> Dict[str, str]:
        """actual_col → expected_col rename dict for pd.DataFrame.rename."""
        return {m.source_col: m.target_col for m in self.matched}

    @property
    def exact_matches(self) -> List[MatchResult]:
        return [m for m in self.matched if m.strategy == "exact"]

    @property
    def normalized_matches(self) -> List[MatchResult]:
        return [m for m in self.matched if m.strategy == "normalized"]

    @property
    def fuzzy_matches(self) -> List[MatchResult]:
        return [m for m in self.matched if m.strategy == "fuzzy"]

    @property
    def ai_matches(self) -> List[MatchResult]:
        return [m for m in self.matched if m.strategy == "ai"]


# ─────────────────────────────────────────────────────────────────────────────
# Engine
# ─────────────────────────────────────────────────────────────────────────────

class MatchEngine:
    """
    Four-stage hybrid column matcher.

    Parameters
    ----------
    fuzzy_threshold : int
        Minimum rapidfuzz score (0-100) to accept a fuzzy match.
    ai_call : callable, optional
        Function ``(unmatched_expected, unmatched_actual) → Dict[actual, expected]``
        with optional confidence scores.  Injected at runtime to keep this
        module free of I/O concerns.
    """

    def __init__(
        self,
        fuzzy_threshold: int = FUZZY_THRESHOLD,
        ai_call=None,
    ):
        self.fuzzy_threshold = fuzzy_threshold
        self.ai_call = ai_call

    # ── public API ────────────────────────────────────────────────────────────

    def match(
        self,
        expected_cols: List[str],
        actual_cols: List[str],
    ) -> MatchReport:
        """
        Run all four stages and return a consolidated MatchReport.
        """
        t0 = time.perf_counter()
        report = MatchReport()

        remaining_expected = list(expected_cols)   # expected cols still unmatched
        remaining_actual   = list(actual_cols)      # actual cols still unmatched

        # ── Stage 1: exact match ─────────────────────────────────────────────
        remaining_expected, remaining_actual = self._exact_match(
            remaining_expected, remaining_actual, report
        )

        # ── Stage 2: normalised exact match ──────────────────────────────────
        remaining_expected, remaining_actual = self._normalized_match(
            remaining_expected, remaining_actual, report
        )

        # ── Stage 3: fuzzy match ─────────────────────────────────────────────
        remaining_expected, remaining_actual = self._fuzzy_match(
            remaining_expected, remaining_actual, report
        )

        # ── Stage 4: AI / LLM match ───────────────────────────────────────────
        if remaining_expected and remaining_actual and self.ai_call:
            remaining_expected, remaining_actual = self._ai_match(
                remaining_expected, remaining_actual, report
            )

        report.unmatched_expected = remaining_expected
        report.unmatched_actual   = remaining_actual
        report.elapsed_seconds    = time.perf_counter() - t0

        logger.info(
            "Matching complete | exact=%d normalized=%d fuzzy=%d ai=%d "
            "unmatched_expected=%d unmatched_actual=%d elapsed=%.2fs",
            len(report.exact_matches),
            len(report.normalized_matches),
            len(report.fuzzy_matches),
            len(report.ai_matches),
            len(report.unmatched_expected),
            len(report.unmatched_actual),
            report.elapsed_seconds,
        )
        return report

    # ── Stage implementations ─────────────────────────────────────────────────

    def _exact_match(
        self,
        remaining_expected: List[str],
        remaining_actual: List[str],
        report: MatchReport,
    ) -> Tuple[List[str], List[str]]:
        """Exact string match (case-sensitive original names)."""
        expected_set = set(remaining_expected)
        matched_e, matched_a = [], []

        for actual in remaining_actual:
            if actual in expected_set:
                report.matched.append(
                    MatchResult(actual, actual, "exact", 1.0)
                )
                matched_e.append(actual)
                matched_a.append(actual)

        remaining_expected = [c for c in remaining_expected if c not in matched_e]
        remaining_actual   = [c for c in remaining_actual   if c not in matched_a]
        logger.debug("Stage 1 – exact: %d matches", len(matched_a))
        return remaining_expected, remaining_actual

    def _normalized_match(
        self,
        remaining_expected: List[str],
        remaining_actual: List[str],
        report: MatchReport,
    ) -> Tuple[List[str], List[str]]:
        """Exact match on normalised forms."""
        norm_expected: Dict[str, str] = {
            normalize_column(e): e for e in remaining_expected
        }
        matched_e, matched_a = [], []

        for actual in remaining_actual:
            norm_actual = normalize_column(actual)
            if norm_actual in norm_expected:
                target = norm_expected[norm_actual]
                report.matched.append(
                    MatchResult(actual, target, "normalized", 0.99)
                )
                matched_e.append(target)
                matched_a.append(actual)

        remaining_expected = [c for c in remaining_expected if c not in matched_e]
        remaining_actual   = [c for c in remaining_actual   if c not in matched_a]
        logger.debug("Stage 2 – normalized: %d matches", len(matched_a))
        return remaining_expected, remaining_actual

    def _fuzzy_match(
        self,
        remaining_expected: List[str],
        remaining_actual: List[str],
        report: MatchReport,
    ) -> Tuple[List[str], List[str]]:
        """
        Fuzzy matching using rapidfuzz token_sort_ratio on normalised names.
        Greedy best-match: each actual column is matched to the highest-scoring
        expected column that hasn't already been claimed.
        """
        norm_expected_map: Dict[str, str] = {
            normalize_column(e): e for e in remaining_expected
        }
        norm_expected_keys = list(norm_expected_map.keys())

        # score each actual col against all remaining expected cols
        scored: List[Tuple[str, str, float]] = []
        for actual in remaining_actual:
            norm_actual = normalize_column(actual)
            results = rf_process.extract(
                norm_actual,
                norm_expected_keys,
                scorer=fuzz.token_sort_ratio,
                limit=1,
            )
            if results:
                best_norm_expected, score, _ = results[0]
                if score >= self.fuzzy_threshold:
                    scored.append((actual, best_norm_expected, score))

        # Sort descending by score and greedily assign
        scored.sort(key=lambda x: x[2], reverse=True)
        used_expected: set = set()
        used_actual:   set = set()

        for actual, best_norm_expected, score in scored:
            if best_norm_expected in used_expected or actual in used_actual:
                continue
            target = norm_expected_map[best_norm_expected]
            report.matched.append(
                MatchResult(
                    actual, target, "fuzzy",
                    confidence=round(score / 100, 4),
                    fuzzy_score=score,
                )
            )
            used_expected.add(best_norm_expected)
            used_actual.add(actual)

        remaining_expected = [
            c for c in remaining_expected
            if normalize_column(c) not in used_expected
        ]
        remaining_actual = [c for c in remaining_actual if c not in used_actual]
        logger.debug("Stage 3 – fuzzy: %d matches", len(used_actual))
        return remaining_expected, remaining_actual

    def _ai_match(
        self,
        remaining_expected: List[str],
        remaining_actual: List[str],
        report: MatchReport,
    ) -> Tuple[List[str], List[str]]:
        """
        Delegate only truly unresolved columns to the AI/LLM.
        Expected return from ai_call: List[MatchResult]
        """
        logger.info(
            "Stage 4 – AI: sending %d expected / %d actual columns to LLM",
            len(remaining_expected),
            len(remaining_actual),
        )
        try:
            ai_results: List[MatchResult] = self.ai_call(
                remaining_expected, remaining_actual
            )
        except Exception as exc:
            logger.warning("AI matching failed: %s", exc)
            return remaining_expected, remaining_actual

        matched_e, matched_a = [], []
        for result in ai_results:
            report.matched.append(result)
            matched_e.append(result.target_col)
            matched_a.append(result.source_col)

        remaining_expected = [c for c in remaining_expected if c not in matched_e]
        remaining_actual   = [c for c in remaining_actual   if c not in matched_a]
        logger.debug("Stage 4 – AI: %d matches accepted", len(matched_a))
        return remaining_expected, remaining_actual
