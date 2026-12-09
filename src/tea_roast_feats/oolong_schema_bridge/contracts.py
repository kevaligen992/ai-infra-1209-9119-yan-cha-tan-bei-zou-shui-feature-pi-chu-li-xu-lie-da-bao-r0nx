"""Contracts for multi-generation charcoal roast schema bridging and DAG validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

SchemaGeneration = Literal["v1", "v2", "v3"]
SUPPORTED_GENERATIONS: tuple[str, ...] = ("v1", "v2", "v3")


class UnsupportedSchemaError(ValueError):
    """Raised when an input frame declares an unknown firmware schema generation."""


class SchemaCycleError(ValueError):
    """Raised when derived feature definitions form a dependency cycle."""

    def __init__(self, cycle_path: list[str]) -> None:
        self.cycle_path = list(cycle_path)
        super().__init__("DAG_CYCLE_DETECTED: " + " -> ".join(cycle_path))


@dataclass(frozen=True)
class DerivedFeatureRule:
    """Declarative derived feature node inside the schema transformation DAG."""

    target_field: str
    dependencies: tuple[str, ...]
    formula_kind: str
    scale: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_field": self.target_field,
            "dependencies": list(self.dependencies),
            "formula_kind": self.formula_kind,
            "scale": self.scale,
        }


@dataclass(frozen=True)
class BridgedRoastFrame:
    """Canonical v3 oolong charcoal-roast feature record."""

    basket_id: str
    kiln_pit_id: str
    cultivar: str
    roast_stage: str
    roast_ts_utc: str
    source_generation: str
    charcoal_bed_temp_c: float | None
    leaf_moisture_pct: float
    flue_humidity_pct: float
    moisture_loss_rate_pct_per_hr: float
    ash_blanket_cm: float
    roast_duration_min: float
    historical_scorched_score: float
    ash_thermal_insulation_index: float
    config_hash: str
    is_padding: bool = False
    migration_notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "basket_id": self.basket_id,
            "kiln_pit_id": self.kiln_pit_id,
            "cultivar": self.cultivar,
            "roast_stage": self.roast_stage,
            "roast_ts_utc": self.roast_ts_utc,
            "source_generation": self.source_generation,
            "charcoal_bed_temp_c": self.charcoal_bed_temp_c,
            "leaf_moisture_pct": self.leaf_moisture_pct,
            "flue_humidity_pct": self.flue_humidity_pct,
            "moisture_loss_rate_pct_per_hr": self.moisture_loss_rate_pct_per_hr,
            "ash_blanket_cm": self.ash_blanket_cm,
            "roast_duration_min": self.roast_duration_min,
            "historical_scorched_score": self.historical_scorched_score,
            "ash_thermal_insulation_index": self.ash_thermal_insulation_index,
            "config_hash": self.config_hash,
            "is_padding": self.is_padding,
            "migration_notes": list(self.migration_notes),
        }
