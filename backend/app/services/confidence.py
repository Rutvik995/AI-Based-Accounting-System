from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field, model_validator

from app.core.config import settings

if TYPE_CHECKING:
    from app.validators.types import ValidationResult


class ConfidenceWeights(BaseModel):
    """Configurable weights for computing deterministic overall_confidence."""

    classifier: float = Field(default=0.15, ge=0.0)
    validators: float = Field(default=0.45, ge=0.0)
    ocr_agreement: float = Field(default=0.25, ge=0.0)
    certainty: float = Field(default=0.15, ge=0.0)
    uncertain_penalty_per_field: float = Field(default=0.20, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _ensure_positive_total_weight(self) -> ConfidenceWeights:
        total = self.classifier + self.validators + self.ocr_agreement + self.certainty
        if total <= 0:
            raise ValueError("Sum of confidence weights must be positive")
        return self


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def compute_overall_confidence(
    *,
    classifier_confidence: float | Decimal | None,
    validation_results: Sequence[ValidationResult],
    ocr_agreement_score: float | None = None,
    uncertain_fields: Sequence[str] = (),
    weights: ConfidenceWeights | None = None,
) -> Decimal:
    """Compute overall_confidence in [0.000, 1.000] primarily from deterministic signals."""
    cfg = weights or ConfidenceWeights()

    cls_score = _clamp01(float(classifier_confidence)) if classifier_confidence is not None else 0.0

    if validation_results:
        passed_count = sum(1 for item in validation_results if item["passed"])
        val_score = passed_count / float(len(validation_results))
    else:
        val_score = 0.0

    if ocr_agreement_score is not None:
        ocr_score = _clamp01(float(ocr_agreement_score))
    else:
        ocr_checks = [item for item in validation_results if item["check"] == "ocr_agreement"]
        if ocr_checks:
            ocr_score = 1.0 if ocr_checks[0]["passed"] else 0.0
        else:
            ocr_score = 0.0

    certainty_score = _clamp01(
        1.0 - cfg.uncertain_penalty_per_field * float(len(uncertain_fields))
    )

    total_weight = cfg.classifier + cfg.validators + cfg.ocr_agreement + cfg.certainty
    weighted = (
        cfg.classifier * cls_score
        + cfg.validators * val_score
        + cfg.ocr_agreement * ocr_score
        + cfg.certainty * certainty_score
    ) / total_weight

    return Decimal(f"{_clamp01(weighted):.3f}")


def should_auto_post(
    overall_confidence: Decimal | float,
    validation_results: Sequence[ValidationResult],
    *,
    threshold: float | None = None,
) -> bool:
    """Return True only when all validators pass and confidence meets AUTO_POST_THRESHOLD."""
    if not validation_results or not all(item["passed"] for item in validation_results):
        return False
    cutoff = settings.AUTO_POST_THRESHOLD if threshold is None else threshold
    return float(overall_confidence) >= cutoff
