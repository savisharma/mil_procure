"""End-to-end orchestration for the European Military Procurement Data Extraction Pipeline."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

# LLMAssistedExtractor removed
from src.data_processor import DataProcessor
from src.scraper import ProcurementScraper
from src.source_manager import SourceManager
from src.validator import ProcurementValidator

logger = logging.getLogger(__name__)

DEMO_SAMPLE_RECORDS: List[Dict[str, Any]] = [
    {
        "record_id": "DEMO-DE-001",
        "country": "DEU",
        "procurement_title": "[SAMPLE] Heavy Transport Helicopter CH-47F Chinook Procurement",
        "equipment_category": "Aircraft & Aerospace",
        "supplier": "Boeing",
        "contract_value": None,
        "currency": "EUR",
        "contract_date": None,
        "announcement_date": "2024-07-05",
        "procurement_stage": "planned_procurement",
        "procurement_description": "[ILLUSTRATIVE DEMO RECORD] Offline demonstration entry modelling a German heavy helicopter acquisition notice.",
        "source_name": "DEMO - BMVg Sample",
        "source_url": "https://www.bmvg.de/de/themen/ruestung",
        "source_document": "demo_sample_dataset",
        "extraction_method": "sample_demo",
        "verification_status": "sample_illustrative",
    },
    {
        "record_id": "DEMO-FR-002",
        "country": "France",
        "procurement_title": "[SAMPLE] 155mm Artillery Ammunition Replenishment Framework",
        "equipment_category": "Ammunition & Weapons",
        "supplier": "KNDS France",
        "contract_value": 180000000.0,
        "currency": "€",
        "contract_date": "2024-09-12",
        "announcement_date": "2024-09-12",
        "procurement_stage": "awarded_contract",
        "procurement_description": "[ILLUSTRATIVE DEMO RECORD] Offline demonstration entry modelling a French DGA/BOAMP ammunition award.",
        "source_name": "DEMO - BOAMP Sample",
        "source_url": "https://www.boamp.fr",
        "source_document": "demo_sample_dataset",
        "extraction_method": "sample_demo",
        "verification_status": "sample_illustrative",
    },
    {
        "record_id": "DEMO-PL-003",
        "country": "Polska",
        "procurement_title": "[SAMPLE] Coastal Naval Radar & C4ISR Modernization",
        "equipment_category": "Defense Electronics & C4ISR",
        "supplier": "PIT-RADWAR S.A.",
        "contract_value": 95000000.0,
        "currency": "zł",
        "contract_date": "2024-10-18",
        "announcement_date": "2024-10-18",
        "procurement_stage": "awarded_contract",
        "procurement_description": "[ILLUSTRATIVE DEMO RECORD] Offline demonstration entry modelling a Polish C4ISR contract notice.",
        "source_name": "DEMO - TED Poland Sample",
        "source_url": "https://ted.europa.eu",
        "source_document": "demo_sample_dataset",
        "extraction_method": "sample_demo",
        "verification_status": "sample_illustrative",
    },
    {
        "record_id": "DEMO-DE-004",
        "country": "Deutschland",
        "procurement_title": "[SAMPLE] F126 Frigate Combat System Integration",
        "equipment_category": "Naval Vessels & Maritime",
        "supplier": None,
        "contract_value": None,
        "currency": None,
        "contract_date": None,
        "announcement_date": "2024-11-04",
        "procurement_stage": "announced_procurement",
        "procurement_description": "[ILLUSTRATIVE DEMO RECORD] Offline demonstration entry with missing supplier and unconfirmed value.",
        "source_name": "DEMO - TED Germany Sample",
        "source_url": "https://ted.europa.eu",
        "source_document": "demo_sample_dataset",
        "extraction_method": "sample_demo",
        "verification_status": "sample_illustrative",
    },
]


class ProcurementPipeline:
    """Coordinates collection, extraction, cleaning, validation, and export."""

    def __init__(self, project_root: Path, use_llm: bool = False) -> None:
        self.project_root = Path(project_root)
        self.config_path = self.project_root / "config" / "sources.json"
        self.raw_dir = self.project_root / "data" / "raw"
        self.processed_dir = self.project_root / "data" / "processed"
        self.exports_dir = self.project_root / "data" / "exports"

        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)

        self.source_manager = SourceManager(self.config_path)
        self.extractor = LLMAssistedExtractor() if use_llm else None
        self.scraper = ProcurementScraper(raw_dir=self.raw_dir, extractor=self.extractor)
        self.processor = DataProcessor(processed_dir=self.processed_dir)
        self.validator = ProcurementValidator()

    def run(
        self,
        demo_mode: bool = False,
        country_filter: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Execute the full procurement extraction pipeline.

        In `demo_mode=True`, uses offline illustrative sample records and writes outputs
        under `data/exports/demo/` so genuine collected datasets are never mixed with
        sample data.
        """
        logger.info("Starting procurement pipeline (demo_mode=%s, country=%s)", demo_mode, country_filter)

        raw_records: List[Dict[str, Any]] = []
        if demo_mode:
            raw_records = [dict(r) for r in DEMO_SAMPLE_RECORDS]
            raw_out = self.raw_dir / "demo_sample_records.json"
            export_dir = self.exports_dir / "demo"
            processed_filename = "demo_processed_procurement.csv"
        else:
            enabled_sources = self.source_manager.get_enabled_sources(country=country_filter)
            for source in enabled_sources:
                try:
                    collected = self.scraper.collect_from_source(source)
                    raw_records.extend(collected)
                    status = "accessible" if collected else "no_records_returned"
                    self.source_manager.update_source_status(
                        source.source_id,
                        status=status,
                        records_collected=len(collected),
                    )
                except Exception as exc:
                    logger.exception("Source %s failed unexpectedly: %s", source.source_id, exc)
                    self.source_manager.update_source_status(
                        source.source_id,
                        status="failed",
                        records_collected=0,
                        notes=str(exc),
                    )

            # Mark disabled sources explicitly in inventory
            for src in self.source_manager.sources:
                if not src.enabled:
                    self.source_manager.update_source_status(
                        src.source_id,
                        status="disabled_restricted",
                        records_collected=0,
                        notes=src.robots_policy,
                    )

            raw_out = self.raw_dir / "raw_procurement_records.json"
            export_dir = self.exports_dir
            processed_filename = "processed_procurement.csv"

        export_dir.mkdir(parents=True, exist_ok=True)
        raw_out.write_text(json.dumps(raw_records, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Saved %d raw records to %s", len(raw_records), raw_out)

        # Stage 5: Clean & standardize
        processed_df = self.processor.process_records(raw_records)
        processed_csv = self.processor.save_processed_csv(processed_df, filename=processed_filename)

        # Stage 6: Validate
        validated_df, validation_report = self.validator.validate(
            processed_df,
            duplicates_removed_in_processing=self.processor.last_duplicates_removed,
        )

        # Stage 7 & 8: Export final datasets & reports
        csv_export_path = export_dir / "european_procurement_data.csv"
        json_export_path = export_dir / "european_procurement_data.json"
        report_path = export_dir / "validation_report.json"
        inventory_path = export_dir / "source_inventory.csv"

        validated_df.to_csv(csv_export_path, index=False, encoding="utf-8")
        records_for_json = json.loads(validated_df.to_json(orient="records", force_ascii=False))
        json_export_path.write_text(json.dumps(records_for_json, indent=2, ensure_ascii=False), encoding="utf-8")
        self.validator.save_report(validation_report, report_path)
        self.source_manager.export_inventory(inventory_path)

        summary = {
            "demo_mode": demo_mode,
            "raw_records_count": len(raw_records),
            "final_records_count": len(validated_df),
            "validation_report": validation_report,
            "outputs": {
                "raw_json": str(raw_out),
                "processed_csv": str(processed_csv),
                "export_csv": str(csv_export_path),
                "export_json": str(json_export_path),
                "validation_report": str(report_path),
                "source_inventory": str(inventory_path),
            },
        }
        logger.info("Pipeline finished successfully: %d final records exported to %s", len(validated_df), export_dir)
        return summary
