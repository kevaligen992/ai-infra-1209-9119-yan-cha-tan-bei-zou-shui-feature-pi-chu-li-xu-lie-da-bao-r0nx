"""Batch-invariant roast basket packer with Helmholtz free-energy OOD rejection."""

from __future__ import annotations

import math
from typing import Any

from .contracts import (
    PACKED_FEATURE_ORDER,
    ROAST_RECOMMENDATION_CLASSES,
    PackOodConfig,
    PackedBasketBatch,
    PackedBasketScore,
)


class BasketBatchPackService:
    """Packs dynamic roast-basket batches with strict batch invariance and OOD checks.

    Every active basket is scored exclusively from its own standardized vector and
    categorical embeddings with zero cross-sample pooling or batch-norm leakage,
    and padding slots are zero-masked (`attention_mask=0`).
    """

    # Deterministic per-class linear projection weights over 6 standardized features:
    # [charcoal_bed_temp_c, leaf_moisture_pct, flue_humidity_pct,
    #  moisture_loss_rate_pct_per_hr, ash_blanket_cm, roast_duration_min]
    CLASS_WEIGHTS: tuple[tuple[float, ...], ...] = (
        (-0.85, 1.05, 0.45, -0.90, 0.30, -0.75),   # UNDER_ROAST
        (0.25, -0.35, -0.15, 0.95, 0.40, 0.35),    # OPTIMAL_WATER_LOSS
        (1.30, -0.95, -0.60, 0.45, -0.75, 0.90),   # SCORCH_RISK
    )
    CLASS_BIASES: tuple[float, ...] = (-0.15, 0.55, -0.25)

    STAGE_OFFSETS: dict[str, tuple[float, float, float]] = {
        "wenhuo": (0.35, 0.15, -0.45),
        "zhonghuo": (0.0, 0.30, -0.10),
        "zuhuo": (-0.30, 0.10, 0.35),
        "dunhuo": (-0.25, 0.35, 0.05),
    }

    CULTIVAR_OFFSETS: dict[str, tuple[float, float, float]] = {
        "rougui": (0.05, 0.10, 0.12),
        "shuixian": (0.10, 0.12, -0.05),
        "dahongpao": (0.02, 0.14, 0.05),
        "laocong": (0.12, 0.08, -0.10),
        "qidan": (0.04, 0.11, 0.08),
    }

    def __init__(self, ood_config: PackOodConfig | None = None, config_hash: str = "seed-v3") -> None:
        self.ood_config = ood_config or PackOodConfig()
        self.active_config_hash = config_hash

    def update_config(self, ood_config: PackOodConfig, config_hash: str) -> None:
        self.ood_config = ood_config
        self.active_config_hash = config_hash

    @staticmethod
    def _stable_softmax(logits: tuple[float, ...], temperature: float) -> tuple[float, ...]:
        scaled = [z / temperature for z in logits]
        max_val = max(scaled)
        exps = [math.exp(v - max_val) for v in scaled]
        denom = sum(exps)
        return tuple(val / denom for val in exps)

    @staticmethod
    def _helmholtz_free_energy(
        logits: tuple[float, ...],
        temperature: float,
        norm_sq: float,
        norm_penalty_weight: float,
    ) -> float:
        scaled = [z / temperature for z in logits]
        max_val = max(scaled)
        lse = max_val + math.log(sum(math.exp(v - max_val) for v in scaled))
        base_energy = -temperature * lse
        return base_energy + norm_penalty_weight * norm_sq

    def _score_single_basket(
        self,
        item: dict[str, Any],
        slot_index: int,
    ) -> PackedBasketScore:
        basket_id = str(item.get("basket_id", f"SLOT-{slot_index}"))
        is_padding = bool(item.get("is_padding", False))
        if is_padding:
            zeros = tuple(0.0 for _ in PACKED_FEATURE_ORDER)
            zero_logits = (0.0, 0.0, 0.0)
            return PackedBasketScore(
                basket_id=basket_id,
                slot_index=slot_index,
                is_padding=True,
                attention_mask=0,
                feature_vector=zeros,
                raw_logits=zero_logits,
                calibrated_probs={cls: 0.0 for cls in ROAST_RECOMMENDATION_CLASSES},
                recommended_action="PADDING_IGNORED",
                helmholtz_energy=0.0,
                feature_norm_sq=0.0,
                is_ood=False,
                reason_codes=("PADDING_SLOT",),
            )

        z_map = item.get("z_features") or {}
        vec = tuple(float(z_map.get(name, 0.0)) for name in PACKED_FEATURE_ORDER)
        norm_sq = sum(v * v for v in vec)

        stage = str(item.get("roast_stage", "zhonghuo")).lower()
        cultivar = str(item.get("cultivar", "rougui")).lower()
        stage_bias = self.STAGE_OFFSETS.get(stage, (0.0, 0.0, 0.0))
        cultivar_bias = self.CULTIVAR_OFFSETS.get(cultivar, (0.0, 0.0, 0.0))
        hist_scorch = float(item.get("historical_scorched_score", 0.0))

        # Local bindings avoid repeated attribute lookups in the hot loop;
        # every arithmetic operation, summation order and rounding is unchanged.
        weights = self.CLASS_WEIGHTS
        biases = self.CLASS_BIASES
        logits_list: list[float] = []
        for cls_idx in range(3):
            dot = sum(w * x for w, x in zip(weights[cls_idx], vec))
            val = dot + biases[cls_idx] + stage_bias[cls_idx] + cultivar_bias[cls_idx]
            if cls_idx == 2:
                val += 0.45 * hist_scorch
            logits_list.append(round(val, 10))
        raw_logits = tuple(logits_list)

        probs = self._stable_softmax(raw_logits, self.ood_config.temperature)
        prob_map = {
            cls: round(prob, 8)
            for cls, prob in zip(ROAST_RECOMMENDATION_CLASSES, probs)
        }
        energy = self._helmholtz_free_energy(
            raw_logits,
            self.ood_config.temperature,
            norm_sq,
            self.ood_config.norm_penalty_weight,
        )

        # Out-of-distribution rejection if free energy or squared feature norm exceeds gate,
        # or if raw telemetry exceeded physical extremes (e.g., extreme scorched temp/moisture)
        raw_temp = float(item.get("charcoal_bed_temp_c", 120.0))
        raw_moisture = float(item.get("leaf_moisture_pct", 6.0))
        physical_ood = raw_temp >= 280.0 or raw_moisture <= 1.5
        is_ood = (
            energy > self.ood_config.energy_threshold
            or norm_sq > self.ood_config.norm_sq_threshold
            or physical_ood
        )

        reasons: list[str] = []
        if is_ood:
            reasons.append("OOD_ENERGY_REJECTED")
            recommended_action = "HOLD_MANUAL_INSPECTION"
        else:
            best_idx = max(range(3), key=lambda idx: probs[idx])
            recommended_action = ROAST_RECOMMENDATION_CLASSES[best_idx]

        if item.get("probe_tier") == "KILN_ROLLING_MEDIAN":
            reasons.append("PROBE_OUTAGE_MEDIAN_FALLBACK")
        elif item.get("probe_tier") == "CULTIVAR_BASELINE":
            reasons.append("PROBE_OUTAGE_BASELINE_FALLBACK")

        return PackedBasketScore(
            basket_id=basket_id,
            slot_index=slot_index,
            is_padding=False,
            attention_mask=1,
            feature_vector=tuple(round(v, 8) for v in vec),
            raw_logits=raw_logits,
            calibrated_probs=prob_map,
            recommended_action=recommended_action,
            helmholtz_energy=round(energy, 8),
            feature_norm_sq=round(norm_sq, 8),
            is_ood=is_ood,
            reason_codes=tuple(reasons),
        )

    def pack_and_score_batch(
        self,
        items: list[dict[str, Any]],
        pad_to_size: int | None = None,
        config_hash: str | None = None,
    ) -> PackedBasketBatch:
        """Pack baskets into fixed-stride slots without cross-sample interference."""
        effective_hash = config_hash or self.active_config_hash
        working = list(items)
        if pad_to_size is not None and len(working) < pad_to_size:
            for pad_idx in range(len(working), pad_to_size):
                working.append(
                    {
                        "basket_id": f"AUTO-PAD-{pad_idx}",
                        "is_padding": True,
                    }
                )

        scored: list[PackedBasketScore] = []
        active_count = 0
        padding_count = 0
        ood_count = 0

        for idx, item in enumerate(working):
            score = self._score_single_basket(item, slot_index=idx)
            scored.append(score)
            if score.is_padding:
                padding_count += 1
            else:
                active_count += 1
                if score.is_ood:
                    ood_count += 1

        return PackedBasketBatch(
            batch_size=len(scored),
            active_count=active_count,
            padding_count=padding_count,
            ood_rejected_count=ood_count,
            config_hash=effective_hash,
            items=tuple(scored),
        )

    def _score_single_basket_fused(
        self,
        item: dict[str, Any],
        slot_index: int,
    ) -> PackedBasketScore:
        """Fused streaming scorer: identical outputs to ``_score_single_basket``.

        The only change is that the softmax and Helmholtz energy share one set of
        scaled logits / exponentials instead of recomputing them separately. The
        softmax probabilities derive from ``exps/denom`` and the energy from
        ``-T*(max+log(denom)) + lambda*norm_sq`` — algebraically and numerically
        identical to the two separate helpers, with half the ``exp`` calls.
        """
        basket_id = str(item.get("basket_id", f"SLOT-{slot_index}"))
        if bool(item.get("is_padding", False)):
            return PackedBasketScore(
                basket_id=basket_id,
                slot_index=slot_index,
                is_padding=True,
                attention_mask=0,
                feature_vector=tuple(0.0 for _ in PACKED_FEATURE_ORDER),
                raw_logits=(0.0, 0.0, 0.0),
                calibrated_probs={cls: 0.0 for cls in ROAST_RECOMMENDATION_CLASSES},
                recommended_action="PADDING_IGNORED",
                helmholtz_energy=0.0,
                feature_norm_sq=0.0,
                is_ood=False,
                reason_codes=("PADDING_SLOT",),
            )

        z_map = item.get("z_features") or {}
        vec = tuple(float(z_map.get(name, 0.0)) for name in PACKED_FEATURE_ORDER)
        norm_sq = sum(v * v for v in vec)

        stage = str(item.get("roast_stage", "zhonghuo")).lower()
        cultivar = str(item.get("cultivar", "rougui")).lower()
        stage_bias = self.STAGE_OFFSETS.get(stage, (0.0, 0.0, 0.0))
        cultivar_bias = self.CULTIVAR_OFFSETS.get(cultivar, (0.0, 0.0, 0.0))
        hist_scorch = float(item.get("historical_scorched_score", 0.0))

        weights = self.CLASS_WEIGHTS
        biases = self.CLASS_BIASES
        logits_list: list[float] = []
        for cls_idx in range(3):
            dot = sum(w * x for w, x in zip(weights[cls_idx], vec))
            val = dot + biases[cls_idx] + stage_bias[cls_idx] + cultivar_bias[cls_idx]
            if cls_idx == 2:
                val += 0.45 * hist_scorch
            logits_list.append(round(val, 10))
        raw_logits = tuple(logits_list)

        # One shared scaled/exp computation for both softmax probs and energy.
        temperature = self.ood_config.temperature
        scaled = [z / temperature for z in raw_logits]
        max_val = max(scaled)
        exps = [math.exp(v - max_val) for v in scaled]
        denom = sum(exps)
        probs = tuple(val / denom for val in exps)
        prob_map = {
            cls: round(prob, 8)
            for cls, prob in zip(ROAST_RECOMMENDATION_CLASSES, probs)
        }
        lse = max_val + math.log(denom)
        energy = -temperature * lse + self.ood_config.norm_penalty_weight * norm_sq

        raw_temp = float(item.get("charcoal_bed_temp_c", 120.0))
        raw_moisture = float(item.get("leaf_moisture_pct", 6.0))
        physical_ood = raw_temp >= 280.0 or raw_moisture <= 1.5
        is_ood = (
            energy > self.ood_config.energy_threshold
            or norm_sq > self.ood_config.norm_sq_threshold
            or physical_ood
        )

        reasons: list[str] = []
        if is_ood:
            reasons.append("OOD_ENERGY_REJECTED")
            recommended_action = "HOLD_MANUAL_INSPECTION"
        else:
            best_idx = max(range(3), key=lambda idx: probs[idx])
            recommended_action = ROAST_RECOMMENDATION_CLASSES[best_idx]

        if item.get("probe_tier") == "KILN_ROLLING_MEDIAN":
            reasons.append("PROBE_OUTAGE_MEDIAN_FALLBACK")
        elif item.get("probe_tier") == "CULTIVAR_BASELINE":
            reasons.append("PROBE_OUTAGE_BASELINE_FALLBACK")

        return PackedBasketScore(
            basket_id=basket_id,
            slot_index=slot_index,
            is_padding=False,
            attention_mask=1,
            feature_vector=tuple(round(v, 8) for v in vec),
            raw_logits=raw_logits,
            calibrated_probs=prob_map,
            recommended_action=recommended_action,
            helmholtz_energy=round(energy, 8),
            feature_norm_sq=round(norm_sq, 8),
            is_ood=is_ood,
            reason_codes=tuple(reasons),
        )

    def score_items_lean(
        self,
        items: list[dict[str, Any]],
        config_hash: str | None = None,
        fused: bool = False,
    ) -> tuple[tuple[PackedBasketScore, ...], int, int, int]:
        """Score pre-built item dicts in one pass without defensive list copies.

        This is the streaming-frame fast path: it performs exactly the same
        per-basket arithmetic as :meth:`pack_and_score_batch` (which delegates
        each row to the same ``_score_single_basket``), but never clones the
        input list, never re-runs padding construction, and never materializes
        a second batch wrapper. Outputs are numerically identical to the legacy
        path and remain strictly batch-invariant.
        """
        effective_hash = config_hash or self.active_config_hash
        scorer = self._score_single_basket_fused if fused else self._score_single_basket
        scored: list[PackedBasketScore] = []
        active_count = 0
        padding_count = 0
        ood_count = 0
        for idx, item in enumerate(items):
            score = scorer(item, slot_index=idx)
            scored.append(score)
            if score.is_padding:
                padding_count += 1
            else:
                active_count += 1
                if score.is_ood:
                    ood_count += 1
        return tuple(scored), active_count, padding_count, ood_count

    def compare_single_vs_padded(
        self,
        target_item: dict[str, Any],
        padded_batch: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Measure max absolute divergence between batch=1 and mixed padded batch."""
        single_res = self.pack_and_score_batch([target_item]).items[0]
        batch_res = self.pack_and_score_batch(padded_batch)
        matched = next(
            (it for it in batch_res.items if not it.is_padding and it.basket_id == single_res.basket_id),
            None,
        )
        if matched is None:
            return {"batch_invariant": False, "max_abs_diff": float("inf")}

        diffs = [
            abs(a - b) for a, b in zip(single_res.raw_logits, matched.raw_logits)
        ] + [
            abs(single_res.calibrated_probs[k] - matched.calibrated_probs[k])
            for k in ROAST_RECOMMENDATION_CLASSES
        ] + [
            abs(single_res.helmholtz_energy - matched.helmholtz_energy)
        ]
        max_diff = max(diffs) if diffs else 0.0
        return {
            "batch_invariant": max_diff < 1e-6,
            "max_abs_diff": max_diff,
            "target_basket_id": single_res.basket_id,
        }
