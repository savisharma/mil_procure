"""Source configuration and inventory management for European military procurement."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class SourceConfig:
    """Configuration metadata for an official procurement data source."""

    source_id: str
    source_name: str
    country: str
    source_type: str  # "api", "html", "pdf"
    base_url: str
    endpoint_url: str
    enabled: bool = True
    rate_limit_seconds: float = 1.5
    description: str = ""
    robots_policy: str = "Respect robots.txt and rate limits"
    params: Dict[str, Any] = field(default_factory=dict)
    status: str = "configured"
    records_collected: int = 0
    notes: str = ""

    def to_inventory_dict(self) -> Dict[str, Any]:
        """Convert source metadata to a flat dictionary for CSV export."""
        data = asdict(self)
        data["params"] = json.dumps(self.params, ensure_ascii=False)
        return data


class SourceManager:
    """Loads, filters, tracks, and exports configured procurement sources."""

    def __init__(self, config_path: Path) -> None:
        self.config_path = Path(config_path)
        self.sources: List[SourceConfig] = []
        self._load_sources()

    def _load_sources(self) -> None:
        """Load source definitions from JSON configuration."""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Source configuration file not found: {self.config_path}")

        with self.config_path.open("r", encoding="utf-8") as f:
            raw_config = json.load(f)

        entries = raw_config.get("sources", [])
        self.sources = [
            SourceConfig(
                source_id=entry["source_id"],
                source_name=entry["source_name"],
                country=entry["country"],
                source_type=entry["source_type"],
                base_url=entry["base_url"],
                endpoint_url=entry["endpoint_url"],
                enabled=entry.get("enabled", True),
                rate_limit_seconds=float(entry.get("rate_limit_seconds", 1.5)),
                description=entry.get("description", ""),
                robots_policy=entry.get("robots_policy", "Respect robots.txt and rate limits"),
                params=entry.get("params", {}),
            )
            for entry in entries
        ]
        logger.info("Loaded %d source definitions from %s", len(self.sources), self.config_path)

    def get_enabled_sources(self, country: Optional[str] = None) -> List[SourceConfig]:
        """Return enabled sources, optionally filtered by country."""
        filtered = [s for s in self.sources if s.enabled]
        if country:
            filtered = [s for s in filtered if s.country.lower() == country.lower()]
        return filtered

    def update_source_status(
        self,
        source_id: str,
        status: str,
        records_collected: int = 0,
        notes: str = "",
    ) -> None:
        """Update runtime status and collected record count for a source."""
        for source in self.sources:
            if source.source_id == source_id:
                source.status = status
                source.records_collected = records_collected
                if notes:
                    source.notes = notes
                return
        logger.warning("Attempted to update unknown source_id: %s", source_id)

    def export_inventory(self, output_path: Path) -> Path:
        """Export the source inventory table to CSV."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        rows = [source.to_inventory_dict() for source in self.sources]
        df = pd.DataFrame(rows)
        df.to_csv(output_path, index=False, encoding="utf-8")
        logger.info("Exported source inventory (%d sources) to %s", len(df), output_path)
        return output_path
