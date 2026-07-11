"""
validator.py – Post-mapping validation layer.

Checks the quality of the healed schema and produces a structured report.
"""

from dataclasses import dataclass, field
from typing import Dict, List

from logger import logger


# ─────────────────────────────────────────────────────────────────────────────
# Validation report
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ValidationReport:
    is_valid:           bool = True
    missing_expected:   List[str] = field(default_factory=list)   # expected cols absent after healing
    duplicate_mappings: Dict[str, List[str]] = field(default_factory=dict)  # target → [src1, src2]
    unmapped_actual:    List[str] = field(default_factory=list)   # actual cols with no mapping
    extra_actual:       List[str] = field(default_factory=list)   # cols in actual not in expected
    warnings:           List[str] = field(default_factory=list)
    errors:             List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "is_valid":           self.is_valid,
            "missing_expected":   self.missing_expected,
            "duplicate_mappings": self.duplicate_mappings,
            "unmapped_actual":    self.unmapped_actual,
            "extra_actual":       self.extra_actual,
            "warnings":           self.warnings,
            "errors":             self.errors,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Validator
# ─────────────────────────────────────────────────────────────────────────────

class SchemaValidator:
    """
    Validates a proposed column mapping against the expected schema.

    Parameters
    ----------
    expected_cols : List[str]
        The canonical target column names.
    mapping : Dict[str, str]
        actual_column_name → expected_column_name
    actual_cols : List[str]
        Full list of columns present in the incoming DataFrame.
    """

    def __init__(
        self,
        expected_cols: List[str],
        mapping: Dict[str, str],
        actual_cols: List[str],
    ):
        self.expected_cols = expected_cols
        self.mapping       = mapping
        self.actual_cols   = actual_cols

    def validate(self) -> ValidationReport:
        report = ValidationReport()

        mapped_targets = list(self.mapping.values())
        mapped_sources = list(self.mapping.keys())

        # ── 1. Missing expected columns ─────────────────────────────────────
        report.missing_expected = [
            col for col in self.expected_cols if col not in mapped_targets
        ]
        if report.missing_expected:
            report.is_valid = False
            msg = f"Missing expected columns: {report.missing_expected}"
            report.errors.append(msg)
            logger.warning(msg)

        # ── 2. Duplicate mappings (two actuals → same expected) ──────────────
        from collections import defaultdict
        target_to_sources: Dict[str, List[str]] = defaultdict(list)
        for src, tgt in self.mapping.items():
            target_to_sources[tgt].append(src)

        report.duplicate_mappings = {
            tgt: srcs
            for tgt, srcs in target_to_sources.items()
            if len(srcs) > 1
        }
        if report.duplicate_mappings:
            report.is_valid = False
            msg = f"Duplicate mappings detected: {report.duplicate_mappings}"
            report.errors.append(msg)
            logger.warning(msg)

        # ── 3. Unmapped actual columns ───────────────────────────────────────
        report.unmapped_actual = [
            col for col in self.actual_cols if col not in mapped_sources
        ]
        if report.unmapped_actual:
            msg = f"Unmapped actual columns (will be dropped): {report.unmapped_actual}"
            report.warnings.append(msg)
            logger.info(msg)

        # ── 4. Extra actual columns (not in expected at all) ─────────────────
        report.extra_actual = [
            col for col in self.actual_cols if col not in self.expected_cols
            and col not in mapped_sources
        ]
        if report.extra_actual:
            msg = f"Extra actual columns not in expected schema: {report.extra_actual}"
            report.warnings.append(msg)

        logger.info(
            "Validation complete | valid=%s missing=%d duplicates=%d "
            "unmapped=%d extra=%d",
            report.is_valid,
            len(report.missing_expected),
            len(report.duplicate_mappings),
            len(report.unmapped_actual),
            len(report.extra_actual),
        )
        return report
