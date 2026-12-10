"""Structured JSONL and console logging utilities for reproducible experiments."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class StructuredLogger:
    """Writes structured event records to JSONL while mirroring summaries to Python logging."""

    def __init__(
        self,
        name: str = "adaptive_reason",
        log_file: str | Path | None = None,
        level: int = logging.INFO,
    ) -> None:
        self._logger = logging.getLogger(name)
        self._logger.setLevel(level)
        if not self._logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] %(name)s: %(message)s")
            handler.setFormatter(formatter)
            self._logger.addHandler(handler)

        self._log_path: Path | None = Path(log_file) if log_file is not None else None
        if self._log_path is not None:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
        self.records: list[dict[str, Any]] = []

    def log_event(self, event_type: str, payload: dict[str, Any], console: bool = False) -> None:
        """Record a timestamped structured event."""
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            **payload,
        }
        self.records.append(record)
        if self._log_path is not None:
            with self._log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, default=str) + "\n")
        if console:
            self._logger.info("%s | %s", event_type, json.dumps(payload, default=str))

    def info(self, message: str) -> None:
        self._logger.info(message)

    def warning(self, message: str) -> None:
        self._logger.warning(message)
