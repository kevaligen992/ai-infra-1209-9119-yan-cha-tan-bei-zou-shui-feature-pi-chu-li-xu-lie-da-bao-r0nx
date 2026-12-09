"""Contracts for offline roast feature drift, PSI, and empty-bucket isolation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DriftEvalConfig:
    """Thresholds and smoothing epsilon for offline drift evaluation."""

    psi_warn_threshold: float = 0.1
    psi_alert_threshold: float = 0.25
    missing_rate_alert: float = 0.3
    bucket_eps: float = 1e-4

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DriftEvalConfig":
        eps = float(data.get("bucket_eps", 1e-4))
        if eps <= 0.0:
            raise ValueError("bucket_eps must be positive")
        return cls(
            psi_warn_threshold=float(data.get("psi_warn_threshold", 0.1)),
            psi_alert_threshold=float(data.get("psi_alert_threshold", 0.25)),
            missing_rate_alert=float(data.get("missing_rate_alert", 0.3)),
            bucket_eps=eps,
        )


@dataclass(frozen=True)
class BucketDriftStat:
    """PSI contribution and empty-bucket isolation status for one histogram bin."""

    bin_index: int
    lower_bound: float
    upper_bound: float
    ref_count: int
    cur_count: int
    ref_ratio: float
    cur_ratio: float
    psi_contribution: float
    bucket_status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "bin_index": self.bin_index,
            "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound,
            "ref_count": self.ref_count,
            "cur_count": self.cur_count,
            "ref_ratio": self.ref_ratio,
            "cur_ratio": self.cur_ratio,
            "psi_contribution": self.psi_contribution,
            "bucket_status": self.bucket_status,
        }


@dataclass(frozen=True)
class ProbeTierDistribution:
    """Summary of live vs fallback probe utilization and outage missingness rate."""

    total_frames: int
    live_count: int
    rolling_median_count: int
    cultivar_baseline_count: int
    fallback_rate: float
    missing_alert_triggered: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_frames": self.total_frames,
            "live_count": self.live_count,
            "rolling_median_count": self.rolling_median_count,
            "cultivar_baseline_count": self.cultivar_baseline_count,
            "fallback_rate": self.fallback_rate,
            "missing_alert_triggered": self.missing_alert_triggered,
        }


@dataclass(frozen=True)
class OodCalibrationSummary:
    """Precision/recall/F1 over OOD detection with explicit zero-support flags."""

    support_positive: int
    predicted_positive: int
    true_positives: int
    precision: float
    recall: float
    f1: float
    status_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "support_positive": self.support_positive,
            "predicted_positive": self.predicted_positive,
            "true_positives": self.true_positives,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "status_code": self.status_code,
        }


@dataclass(frozen=True)
class DriftEvaluationReport:
    """Comprehensive offline roast feature drift and outage evaluation output."""

    feature_name: str
    total_psi: float
    drift_status: str
    empty_bucket_count: int
    isolated_buckets: tuple[BucketDriftStat, ...]
    all_buckets: tuple[BucketDriftStat, ...]
    probe_distribution: ProbeTierDistribution
    ood_summary: OodCalibrationSummary
    reason_codes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "total_psi": self.total_psi,
            "drift_status": self.drift_status,
            "empty_bucket_count": self.empty_bucket_count,
            "isolated_buckets": [b.to_dict() for b in self.isolated_buckets],
            "all_buckets": [b.to_dict() for b in self.all_buckets],
            "probe_distribution": self.probe_distribution.to_dict(),
            "ood_summary": self.ood_summary.to_dict(),
            "reason_codes": list(self.reason_codes),
        }
