"""Speed-accuracy Pareto archive for Challenge 3.13 skills (EvoSkill pattern).

Tracks candidate skills across (dev_pass_rate, dev_mean_seconds) alongside the exact
MLM3 official scalar `pass_rate / (1 + mean_seconds / 300.0)` so the factory can keep
fast/accurate frontier candidates and trigger targeted speed-optimization rounds
without losing reliability.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class ParetoCandidate:
    attempt_id: str
    task: str
    code_path: str
    code_sha12: str
    dev_pass_rate: float
    dev_mean_seconds: float
    dev_score: float
    passed_all_dev: bool
    val_score: float | None = None
    val_pass_rate: float | None = None
    stage: str = ""
    timestamp_utc: str = ""


class ParetoArchive:
    """Persistent speed-accuracy Pareto frontier for a single task."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.candidates: list[ParetoCandidate] = []
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                for item in raw.get("candidates", []):
                    self.candidates.append(ParetoCandidate(**item))
            except Exception:
                self.candidates = []

    def record(
        self,
        *,
        attempt_id: str,
        task: str,
        code_path: str | Path,
        code_sha12: str,
        dev_pass_rate: float,
        dev_mean_seconds: float,
        dev_score: float,
        passed_all_dev: bool,
        stage: str = "",
        val_score: float | None = None,
        val_pass_rate: float | None = None,
    ) -> ParetoCandidate:
        cand = ParetoCandidate(
            attempt_id=attempt_id,
            task=task,
            code_path=str(code_path),
            code_sha12=code_sha12,
            dev_pass_rate=round(float(dev_pass_rate), 5),
            dev_mean_seconds=round(float(dev_mean_seconds), 3),
            dev_score=round(float(dev_score), 5),
            passed_all_dev=bool(passed_all_dev),
            val_score=round(float(val_score), 5) if val_score is not None else None,
            val_pass_rate=round(float(val_pass_rate), 5) if val_pass_rate is not None else None,
            stage=stage,
            timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        # Replace existing entry with same attempt_id or append
        self.candidates = [c for c in self.candidates if c.attempt_id != attempt_id]
        self.candidates.append(cand)
        self.save()
        return cand

    def frontier(self) -> list[ParetoCandidate]:
        """Return non-dominated candidates (higher pass_rate, lower mean_seconds)."""
        valid = [c for c in self.candidates if c.dev_pass_rate > 0.0]
        nd: list[ParetoCandidate] = []
        for c in valid:
            dominated = False
            for other in valid:
                if other.attempt_id == c.attempt_id:
                    continue
                better_or_eq_rate = other.dev_pass_rate >= c.dev_pass_rate - 1e-9
                faster_or_eq = other.dev_mean_seconds <= c.dev_mean_seconds + 1e-9
                strictly_better = (
                    other.dev_pass_rate > c.dev_pass_rate + 1e-9
                    or other.dev_mean_seconds < c.dev_mean_seconds - 1e-9
                )
                if better_or_eq_rate and faster_or_eq and strictly_better:
                    dominated = True
                    break
            if not dominated:
                nd.append(c)
        nd.sort(key=lambda c: (-c.dev_pass_rate, c.dev_mean_seconds))
        return nd

    def best_official(self) -> ParetoCandidate | None:
        valid = [c for c in self.candidates if c.dev_score > 0.0]
        if not valid:
            return None
        return max(valid, key=lambda c: (c.dev_score, c.dev_pass_rate, -c.dev_mean_seconds))

    def needs_speed_optimization(self, target_max_seconds: float = 30.0) -> bool:
        """True when a 100%-passing candidate exists on dev, yet still leaves large time penalty on the table."""
        best = self.best_official()
        return bool(best is not None and best.passed_all_dev and best.dev_mean_seconds > target_max_seconds)

    def to_dict(self) -> dict[str, Any]:
        best = self.best_official()
        return {
            "best_official": asdict(best) if best else None,
            "frontier": [asdict(c) for c in self.frontier()],
            "candidates": [asdict(c) for c in self.candidates],
        }

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
