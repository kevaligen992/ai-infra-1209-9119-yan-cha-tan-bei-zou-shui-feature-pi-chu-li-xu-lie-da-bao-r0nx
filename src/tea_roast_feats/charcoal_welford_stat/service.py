"""Welford online mean/variance standardization immune to large offsets and zero variance."""

from __future__ import annotations

import decimal
import math
from typing import Any

from .contracts import (
    MONITORED_STAT_FIELDS,
    RunningWelfordMoments,
    StandardizedRoastVector,
    WelfordConfig,
)


class CharcoalWelfordStatService:
    """Maintains numerically stable single-pass Welford statistics per roast feature.

    Keeps `eps` inside `sqrt(var + eps)` so constant streams and `1e5`-scale
    sensor offsets produce exact finite standardized outputs without catastrophic
    cancellation or division-by-zero.
    """

    def __init__(
        self,
        config: WelfordConfig | None = None,
        feature_fields: tuple[str, ...] = MONITORED_STAT_FIELDS,
    ) -> None:
        self.config = config or WelfordConfig()
        self.feature_fields = tuple(feature_fields)
        self._moments: dict[str, RunningWelfordMoments] = {
            name: RunningWelfordMoments() for name in self.feature_fields
        }

    def reset(self, config: WelfordConfig | None = None) -> None:
        if config is not None:
            self.config = config
        self._moments = {name: RunningWelfordMoments() for name in self.feature_fields}

    def update_feature(self, field_name: str, value: float) -> RunningWelfordMoments:
        if field_name not in self._moments:
            self._moments[field_name] = RunningWelfordMoments()
        if not math.isfinite(value):
            raise ValueError(f"Non-finite feature value for {field_name}: {value}")
        acc = self._moments[field_name]
        acc.count += 1
        delta = value - acc.mean
        acc.mean += delta / float(acc.count)
        delta2 = value - acc.mean
        # Clamp numerical roundoff at zero so m2 never turns negative
        acc.m2 = max(0.0, acc.m2 + delta * delta2)
        return acc

    def fit_stream(self, records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """Fit Welford moments over a sequence of non-padding roast frames."""
        for rec in records:
            if rec.get("is_padding"):
                continue
            for field_name in self.feature_fields:
                if field_name in rec and rec[field_name] is not None:
                    val = float(rec[field_name])
                    if math.isfinite(val):
                        self.update_feature(field_name, val)
        return self.snapshot_moments()

    def snapshot_moments(self) -> dict[str, dict[str, Any]]:
        return {
            name: acc.to_dict(self.config.eps)
            for name, acc in sorted(self._moments.items())
        }

    def standardize_value(self, field_name: str, value: float) -> tuple[float, bool]:
        """Standardize one scalar using current frozen moments and return (z, is_zero_var)."""
        if not math.isfinite(value):
            return 0.0, True
        acc = self._moments.get(field_name)
        if acc is None or acc.count == 0:
            return 0.0, True
        var = acc.variance()
        is_zero_var = var <= 1e-15
        denom = math.sqrt(var + self.config.eps)
        raw_z = (value - acc.mean) / denom
        clipped = max(-self.config.clip_z, min(self.config.clip_z, raw_z))
        return clipped, is_zero_var

    def transform_record(self, record: dict[str, Any]) -> StandardizedRoastVector:
        """Transform one roast record without mutating moments (preserving inference invariance)."""
        is_pad = bool(record.get("is_padding", False))
        basket_id = str(record.get("basket_id", ""))
        if is_pad:
            return StandardizedRoastVector(
                basket_id=basket_id,
                z_features={name: 0.0 for name in self.feature_fields},
                raw_features={name: 0.0 for name in self.feature_fields},
                zero_variance_fields=tuple(),
                is_padding=True,
            )

        z_map: dict[str, float] = {}
        raw_map: dict[str, float] = {}
        zero_var_fields: list[str] = []
        for name in self.feature_fields:
            raw_val = float(record.get(name, 0.0))
            raw_map[name] = raw_val
            z_val, is_zero = self.standardize_value(name, raw_val)
            z_map[name] = z_val
            if is_zero:
                zero_var_fields.append(name)

        return StandardizedRoastVector(
            basket_id=basket_id,
            z_features=z_map,
            raw_features=raw_map,
            zero_variance_fields=tuple(zero_var_fields),
            is_padding=False,
        )

    def fit_and_transform_batch(
        self,
        records: list[dict[str, Any]],
        fit_on_batch: bool = True,
    ) -> list[StandardizedRoastVector]:
        """Optionally update moments from non-padding rows, then transform each row independently."""
        if fit_on_batch:
            self.fit_stream(records)
        return [self.transform_record(rec) for rec in records]

    def fit_and_emit_z_maps(
        self,
        records: list[dict[str, Any]],
        fit_on_batch: bool = True,
    ) -> list[dict[str, float]]:
        """Two-pass lean streaming path returning only the z-feature maps.

        Numerically identical to :meth:`fit_and_transform_batch` — same Welford
        update order, same final moments, same ``sqrt(var + eps)`` and clipping
        evaluated against the fully-fitted accumulator — but skips the per-record
        :class:`StandardizedRoastVector` allocation and the redundant raw-feature
        copy the frame assembler never consumes.
        """
        fields = self.feature_fields
        moments = self._moments
        if fit_on_batch:
            # Inline the fit_stream accumulation to avoid a per-field method
            # call and a second dictionary lookup per record; update order and
            # Welford arithmetic are identical to update_feature.
            for rec in records:
                if rec.get("is_padding"):
                    continue
                for field_name in fields:
                    raw = rec.get(field_name)
                    if raw is None:
                        continue
                    val = float(raw)
                    if not math.isfinite(val):
                        continue
                    acc = moments[field_name]
                    acc.count += 1
                    delta = val - acc.mean
                    acc.mean += delta / float(acc.count)
                    delta2 = val - acc.mean
                    acc.m2 = max(0.0, acc.m2 + delta * delta2)
        eps = self.config.eps
        clip_z = self.config.clip_z
        # The fully-fitted per-field denominator is identical for every record,
        # so compute it once per field instead of recomputing sqrt on each row
        # (6 sqrt calls total rather than 6 per record). Same formula as
        # standardize_value -> RunningWelfordMoments.std(eps).
        field_denom: dict[str, float] = {}
        field_mean: dict[str, float] = {}
        field_count: dict[str, int] = {}
        for name in fields:
            acc = moments[name]
            field_denom[name] = math.sqrt(max(0.0, acc.m2 / float(acc.count)) + eps)
            field_mean[name] = acc.mean
            field_count[name] = acc.count
        z_maps: list[dict[str, float]] = []
        for record in records:
            if record.get("is_padding"):
                z_maps.append({name: 0.0 for name in fields})
                continue
            z_map: dict[str, float] = {}
            for name in fields:
                if field_count[name] == 0:
                    z_map[name] = 0.0
                    continue
                raw_z = (float(record.get(name, 0.0)) - field_mean[name]) / field_denom[name]
                z_map[name] = max(-clip_z, min(clip_z, raw_z))
            z_maps.append(z_map)
        return z_maps

    def sensitivity_check(self, field_name: str, value: float, delta: float = 1e-4) -> dict[str, float]:
        """Verify finite local derivative dz/dx even under constant-feature or 1e5 offset."""
        z_a, _ = self.standardize_value(field_name, value)
        z_b, _ = self.standardize_value(field_name, value + delta)
        grad = (z_b - z_a) / delta
        return {
            "z_base": z_a,
            "z_perturbed": z_b,
            "finite_grad": grad,
            "is_finite": 1.0 if math.isfinite(grad) else 0.0,
        }

    def merge_moments(self, other_moments: dict[str, RunningWelfordMoments]) -> None:
        """Merge parallel Chan-Golub-LeVeque Welford accumulators stably."""
        for name, other in other_moments.items():
            if other.count == 0:
                continue
            cur = self._moments.setdefault(name, RunningWelfordMoments())
            if cur.count == 0:
                cur.count = other.count
                cur.mean = other.mean
                cur.m2 = other.m2
                continue
            total = cur.count + other.count
            diff = other.mean - cur.mean
            cur.mean = cur.mean + diff * (float(other.count) / float(total))
            cur.m2 = max(
                0.0,
                cur.m2 + other.m2 + (diff * diff) * (float(cur.count * other.count) / float(total)),
            )
            cur.count = total

    def export_state(self) -> dict[str, Any]:
        """Serialize Welford accumulators for deterministic checkpointing."""
        return {
            "eps": self.config.eps,
            "clip_z": self.config.clip_z,
            "fields": {
                name: {
                    "count": acc.count,
                    "mean": acc.mean,
                    "m2": acc.m2,
                }
                for name, acc in sorted(self._moments.items())
            },
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        """Restore Welford accumulators from a serialized checkpoint."""
        self.config = WelfordConfig(
            eps=float(state.get("eps", self.config.eps)),
            clip_z=float(state.get("clip_z", self.config.clip_z)),
        )
        restored: dict[str, RunningWelfordMoments] = {}
        for name, raw_acc in (state.get("fields") or {}).items():
            restored[str(name)] = RunningWelfordMoments(
                count=int(raw_acc.get("count", 0)),
                mean=float(raw_acc.get("mean", 0.0)),
                m2=max(0.0, float(raw_acc.get("m2", 0.0))),
            )
        for name in self.feature_fields:
            restored.setdefault(name, RunningWelfordMoments())
        self._moments = restored

    def verify_against_decimal_oracle(self, field_name: str, values: list[float]) -> dict[str, float]:
        """Compare single-pass Welford mean/std against 50-digit Decimal two-pass oracle."""
        if not values:
            return {"max_mean_err": 0.0, "max_std_err": 0.0, "passed": 1.0}
        local_service = CharcoalWelfordStatService(config=self.config, feature_fields=(field_name,))
        for val in values:
            local_service.update_feature(field_name, val)
        w_acc = local_service._moments[field_name]
        w_std = w_acc.std(self.config.eps)

        with decimal.localcontext() as ctx:
            ctx.prec = 50
            dec_vals = [decimal.Decimal(str(v)) for v in values]
            n_dec = decimal.Decimal(len(dec_vals))
            d_mean = sum(dec_vals) / n_dec
            d_var = sum((dv - d_mean) * (dv - d_mean) for dv in dec_vals) / n_dec
            d_std = (d_var + decimal.Decimal(str(self.config.eps))).sqrt()
            mean_err = abs(decimal.Decimal(str(w_acc.mean)) - d_mean)
            std_err = abs(decimal.Decimal(str(w_std)) - d_std)

        return {
            "mean_err": float(mean_err),
            "std_err": float(std_err),
            "welford_mean": w_acc.mean,
            "welford_std": w_std,
            "passed": 1.0 if (mean_err < decimal.Decimal("1e-6") and std_err < decimal.Decimal("1e-6")) else 0.0,
        }

    def summarize_anomalies(self, vectors: list[StandardizedRoastVector], z_threshold: float = 3.0) -> dict[str, Any]:
        """Report baskets whose standardized telemetry exceeds the anomaly z-score gate."""
        flagged: list[dict[str, Any]] = []
        for vec in vectors:
            if vec.is_padding:
                continue
            breached = {
                k: round(v, 4)
                for k, v in vec.z_features.items()
                if abs(v) >= z_threshold
            }
            if breached:
                flagged.append({"basket_id": vec.basket_id, "breached_z": breached})
        return {
            "checked_baskets": sum(1 for v in vectors if not v.is_padding),
            "flagged_count": len(flagged),
            "flagged_baskets": flagged,
        }
