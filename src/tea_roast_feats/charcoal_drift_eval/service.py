"""Offline PSI drift, probe fallback rate, and OOD evaluation with empty-bucket isolation."""

from __future__ import annotations

import math
from typing import Any

from .contracts import (
    BucketDriftStat,
    DriftEvalConfig,
    DriftEvaluationReport,
    OodCalibrationSummary,
    ProbeTierDistribution,
)


class CharcoalDriftEvalService:
    """Evaluates distribution drift and probe outages safely across degenerate buckets."""

    def __init__(self, config: DriftEvalConfig | None = None) -> None:
        self.config = config or DriftEvalConfig()

    def update_config(self, config: DriftEvalConfig) -> None:
        self.config = config

    @staticmethod
    def _filter_finite(values: list[float | int | None]) -> list[float]:
        cleaned: list[float] = []
        for v in values:
            if v is None or isinstance(v, bool):
                continue
            num = float(v)
            if math.isfinite(num):
                cleaned.append(num)
        return cleaned

    @staticmethod
    def _assign_bin(value: float, edges: list[float]) -> int:
        # Half-open intervals [edges[i], edges[i+1]), last bin includes right endpoint
        num_bins = len(edges) - 1
        if value <= edges[0]:
            return 0
        if value >= edges[-1]:
            return num_bins - 1
        for idx in range(num_bins):
            if edges[idx] <= value < edges[idx + 1]:
                return idx
        return num_bins - 1

    def compute_psi_buckets(
        self,
        reference_values: list[float | int | None],
        current_values: list[float | int | None],
        bin_edges: list[float],
    ) -> tuple[float, list[BucketDriftStat], list[str]]:
        if len(bin_edges) < 2:
            raise ValueError("bin_edges must contain at least 2 boundary points")
        for i in range(len(bin_edges) - 1):
            if bin_edges[i] >= bin_edges[i + 1]:
                raise ValueError("bin_edges must be strictly increasing")

        ref_clean = self._filter_finite(reference_values)
        cur_clean = self._filter_finite(current_values)
        num_bins = len(bin_edges) - 1
        ref_counts = [0] * num_bins
        cur_counts = [0] * num_bins

        for val in ref_clean:
            ref_counts[self._assign_bin(val, bin_edges)] += 1
        for val in cur_clean:
            cur_counts[self._assign_bin(val, bin_edges)] += 1

        ref_total = len(ref_clean)
        cur_total = len(cur_clean)
        reasons: list[str] = []
        if ref_total == 0 or cur_total == 0:
            reasons.append("EMPTY_DISTRIBUTION_INPUT")

        buckets: list[BucketDriftStat] = []
        total_psi = 0.0
        eps = self.config.bucket_eps

        for idx in range(num_bins):
            rc = ref_counts[idx]
            cc = cur_counts[idx]
            raw_r = (rc / ref_total) if ref_total > 0 else 0.0
            raw_c = (cc / cur_total) if cur_total > 0 else 0.0

            if rc == 0 and cc == 0:
                status = "BOTH_EMPTY"
                psi_val = 0.0
            elif rc == 0:
                status = "REF_EMPTY"
                smooth_r = eps
                smooth_c = max(raw_c, eps)
                psi_val = (smooth_c - smooth_r) * math.log(smooth_c / smooth_r)
            elif cc == 0:
                status = "CUR_EMPTY"
                smooth_r = max(raw_r, eps)
                smooth_c = eps
                psi_val = (smooth_c - smooth_r) * math.log(smooth_c / smooth_r)
            else:
                status = "POPULATED"
                psi_val = (raw_c - raw_r) * math.log(raw_c / raw_r)

            total_psi += psi_val
            buckets.append(
                BucketDriftStat(
                    bin_index=idx,
                    lower_bound=float(bin_edges[idx]),
                    upper_bound=float(bin_edges[idx + 1]),
                    ref_count=rc,
                    cur_count=cc,
                    ref_ratio=round(raw_r, 8),
                    cur_ratio=round(raw_c, 8),
                    psi_contribution=round(psi_val, 8),
                    bucket_status=status,
                )
            )

        if any(b.bucket_status != "POPULATED" for b in buckets):
            reasons.append("EMPTY_BUCKET_ISOLATED")
        return round(total_psi, 8), buckets, reasons

    def summarize_probe_tiers(self, probe_tiers: list[str]) -> ProbeTierDistribution:
        total = len(probe_tiers)
        if total == 0:
            return ProbeTierDistribution(
                total_frames=0,
                live_count=0,
                rolling_median_count=0,
                cultivar_baseline_count=0,
                fallback_rate=0.0,
                missing_alert_triggered=False,
            )
        live = sum(1 for t in probe_tiers if t == "LIVE_PROBE")
        rolling = sum(1 for t in probe_tiers if t == "KILN_ROLLING_MEDIAN")
        baseline = sum(1 for t in probe_tiers if t == "CULTIVAR_BASELINE")
        fallback_rate = (rolling + baseline) / float(total)
        return ProbeTierDistribution(
            total_frames=total,
            live_count=live,
            rolling_median_count=rolling,
            cultivar_baseline_count=baseline,
            fallback_rate=round(fallback_rate, 6),
            missing_alert_triggered=fallback_rate > self.config.missing_rate_alert,
        )

    @staticmethod
    def evaluate_ood_predictions(
        ood_predictions: list[bool],
        ood_labels: list[bool],
    ) -> OodCalibrationSummary:
        if len(ood_predictions) != len(ood_labels):
            raise ValueError("ood_predictions and ood_labels must have equal length")
        if not ood_labels:
            return OodCalibrationSummary(
                support_positive=0,
                predicted_positive=0,
                true_positives=0,
                precision=0.0,
                recall=0.0,
                f1=0.0,
                status_code="EMPTY_OOD_EVAL_SET",
            )
        support_pos = sum(1 for y in ood_labels if y)
        pred_pos = sum(1 for p in ood_predictions if p)
        tp = sum(1 for p, y in zip(ood_predictions, ood_labels) if p and y)

        if support_pos == 0 and pred_pos == 0:
            return OodCalibrationSummary(
                support_positive=0,
                predicted_positive=0,
                true_positives=0,
                precision=1.0,
                recall=1.0,
                f1=1.0,
                status_code="ZERO_POSITIVE_SUPPORT_CLEAN",
            )
        if support_pos == 0:
            return OodCalibrationSummary(
                support_positive=0,
                predicted_positive=pred_pos,
                true_positives=0,
                precision=0.0,
                recall=0.0,
                f1=0.0,
                status_code="ZERO_POSITIVE_SUPPORT_FALSE_ALARM",
            )
        precision = (tp / float(pred_pos)) if pred_pos > 0 else 0.0
        recall = tp / float(support_pos)
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
        return OodCalibrationSummary(
            support_positive=support_pos,
            predicted_positive=pred_pos,
            true_positives=tp,
            precision=round(precision, 6),
            recall=round(recall, 6),
            f1=round(f1, 6),
            status_code="OK",
        )

    def evaluate_drift(self, payload: dict[str, Any]) -> DriftEvaluationReport:
        feature_name = str(payload.get("feature_name", "charcoal_bed_temp_c"))
        bin_edges = [float(x) for x in payload.get("bin_edges", [80.0, 100.0, 120.0, 140.0, 160.0])]
        ref_vals = list(payload.get("reference_values") or [])
        cur_vals = list(payload.get("current_values") or [])
        probe_tiers = [str(t) for t in (payload.get("probe_tiers") or [])]
        ood_preds = [bool(x) for x in (payload.get("ood_predictions") or [])]
        ood_labels = [bool(x) for x in (payload.get("ood_labels") or [])]

        total_psi, all_buckets, reasons = self.compute_psi_buckets(ref_vals, cur_vals, bin_edges)
        isolated = [b for b in all_buckets if b.bucket_status != "POPULATED"]

        if total_psi >= self.config.psi_alert_threshold:
            drift_status = "ALERT"
            reasons.append("PSI_ALERT_EXCEEDED")
        elif total_psi >= self.config.psi_warn_threshold:
            drift_status = "WARN"
            reasons.append("PSI_WARN_EXCEEDED")
        else:
            drift_status = "STABLE"

        probe_dist = self.summarize_probe_tiers(probe_tiers)
        if probe_dist.missing_alert_triggered:
            reasons.append("PROBE_MISSINGNESS_ALERT")

        ood_summary = self.evaluate_ood_predictions(ood_preds, ood_labels)
        if ood_summary.status_code != "OK":
            reasons.append(ood_summary.status_code)

        return DriftEvaluationReport(
            feature_name=feature_name,
            total_psi=total_psi,
            drift_status=drift_status,
            empty_bucket_count=len(isolated),
            isolated_buckets=tuple(isolated),
            all_buckets=tuple(all_buckets),
            probe_distribution=probe_dist,
            ood_summary=ood_summary,
            reason_codes=tuple(dict.fromkeys(reasons)),
        )
