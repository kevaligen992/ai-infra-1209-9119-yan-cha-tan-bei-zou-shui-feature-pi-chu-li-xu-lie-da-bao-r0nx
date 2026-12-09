"""Contracts for batch-invariant roast basket packing and Helmholtz OOD detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


PACKED_FEATURE_ORDER: tuple[str, ...] = (
    "charcoal_bed_temp_c",
    "leaf_moisture_pct",
    "flue_humidity_pct",
    "moisture_loss_rate_pct_per_hr",
    "ash_blanket_cm",
    "roast_duration_min",
)

ROAST_RECOMMENDATION_CLASSES: tuple[str, ...] = (
    "UNDER_ROAST",
    "OPTIMAL_WATER_LOSS",
    "SCORCH_RISK",
)


@dataclass(frozen=True)
class PackOodConfig:
    """Temperature scaling and Helmholtz free-energy thresholds for OOD gating."""

    temperature: float = 1.25
    energy_threshold: float = -0.35
    norm_sq_threshold: float = 28.0
    norm_penalty_weight: float = 0.12

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PackOodConfig":
        temp = float(data.get("temperature", 1.25))
        if temp <= 0.0:
            raise ValueError("temperature must be positive")
        return cls(
            temperature=temp,
            energy_threshold=float(data.get("energy_threshold", -0.35)),
            norm_sq_threshold=float(data.get("norm_sq_threshold", 28.0)),
            norm_penalty_weight=float(data.get("norm_penalty_weight", 0.12)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "energy_threshold": self.energy_threshold,
            "norm_sq_threshold": self.norm_sq_threshold,
            "norm_penalty_weight": self.norm_penalty_weight,
        }


@dataclass(frozen=True)
class PackedBasketScore:
    """Per-basket packed vector, calibrated probabilities, and OOD status."""

    basket_id: str
    slot_index: int
    is_padding: bool
    attention_mask: int
    feature_vector: tuple[float, ...]
    raw_logits: tuple[float, ...]
    calibrated_probs: dict[str, float]
    recommended_action: str
    helmholtz_energy: float
    feature_norm_sq: float
    is_ood: bool
    reason_codes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "basket_id": self.basket_id,
            "slot_index": self.slot_index,
            "is_padding": self.is_padding,
            "attention_mask": self.attention_mask,
            "feature_vector": list(self.feature_vector),
            "raw_logits": list(self.raw_logits),
            "calibrated_probs": dict(self.calibrated_probs),
            "recommended_action": self.recommended_action,
            "helmholtz_energy": self.helmholtz_energy,
            "feature_norm_sq": self.feature_norm_sq,
            "is_ood": self.is_ood,
            "reason_codes": list(self.reason_codes),
        }


@dataclass(frozen=True)
class PackedBasketBatch:
    """Batch-invariant packed roast feature frame ready for recommendation serving."""

    batch_size: int
    active_count: int
    padding_count: int
    ood_rejected_count: int
    config_hash: str
    items: tuple[PackedBasketScore, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_size": self.batch_size,
            "active_count": self.active_count,
            "padding_count": self.padding_count,
            "ood_rejected_count": self.ood_rejected_count,
            "config_hash": self.config_hash,
            "items": [item.to_dict() for item in self.items],
        }
