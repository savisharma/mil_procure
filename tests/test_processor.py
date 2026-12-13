"""Unit tests for data cleaning, standardization, deduplication, and exports."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.data_processor import (
    STANDARD_COLUMNS,
    DataProcessor,
    clean_text,
    normalize_currency,
    normalize_date,
    parse_numeric_value,
    standardize_country,
    standardize_equipment_category,
)


def test_clean_text_strips_html_and_missing_tokens() -> None:
    assert clean_text("  <p>Leopard <b>2A8</b>  upgrade</p> ") == "Leopard 2A8 upgrade"
    assert clean_text("&amp;lt;br/&amp;gt;Naval radar system") == "Naval radar system"
    assert clean_text("N/A") is None
    assert clean_text("   ") is None
    assert clean_text(None) is None


def test_standardize_country_aliases() -> None:
    assert standardize_country("DEU") == "Germany"
    assert standardize_country("Deutschland") == "Germany"
    assert standardize_country("fr") == "France"
    assert standardize_country("Polska") == "Poland"
    assert standardize_country("POL") == "Poland"
    assert standardize_country("") is None


def test_date_normalization_formats_and_invalid() -> None:
    assert normalize_date("2025-11-04T14:30:00Z") == "2025-11-04"
    assert normalize_date("2024-06-05+02:00") == "2024-06-05"
    assert normalize_date("04.11.2025") == "2025-11-04"
    assert normalize_date("04/11/2025") == "2025-11-04"
    assert normalize_date("20251104") == "2025-11-04"
    assert normalize_date("2025-02-30") is None  # Invalid calendar date
    assert normalize_date("not-a-date") is None
    assert normalize_date(None) is None


def test_currency_and_value_normalization_preserves_originals() -> None:
    assert normalize_currency("€") == "EUR"
    assert normalize_currency("zł") == "PLN"
    assert normalize_currency("eur") == "EUR"
    assert parse_numeric_value("12,500,000.50") == 12500000.5
    assert parse_numeric_value("12.500.000,50") == 12500000.5
    assert parse_numeric_value("unknown") is None


def test_duplicate_detection_and_missing_value_handling(tmp_path: Path) -> None:
    raw_records = [
        {
            "record_id": "DE-001",
            "country": "DEU",
            "procurement_title": "<b>155mm Artillery Ammunition</b>",
            "equipment_category": "ammunition",
            "supplier": "Rheinmetall",
            "contract_value": "250000000",
            "currency": "€",
            "contract_date": "15.05.2025",
            "announcement_date": "2025-05-15T08:00:00Z",
            "procurement_stage": "awarded_contract",
            "procurement_description": "Framework contract for 155mm shells",
            "source_name": "EU TED",
            "source_url": "https://ted.europa.eu/en/notice/-/detail/1",
            "source_document": None,
            "extraction_method": "api_json",
            "verification_status": "verified",
        },
        # Duplicate by record_id
        {
            "record_id": "DE-001",
            "country": "Germany",
            "procurement_title": "155mm Artillery Ammunition",
            "source_name": "EU TED",
            "source_url": "https://ted.europa.eu/en/notice/-/detail/1",
        },
        # Semantic duplicate (different record_id, identical country + title + source_url)
        {
            "record_id": "DE-001-DUP",
            "country": "Deutschland",
            "procurement_title": "155mm Artillery Ammunition",
            "source_name": "EU TED",
            "source_url": "https://ted.europa.eu/en/notice/-/detail/1",
        },
        # Distinct record with missing optional fields and estimated value flag
        {
            "record_id": "PL-002",
            "country": "POL",
            "procurement_title": "Armored Personnel Carrier Procurement",
            "supplier": "N/A",
            "contract_value": 50000000,
            "currency": "zł",
            "is_estimated_value": True,
            "announcement_date": "2025-06-01",
            "procurement_stage": "announced_procurement",
            "source_name": "EU TED",
            "source_url": "https://ted.europa.eu/en/notice/-/detail/2",
            "extraction_method": "api_json",
            "verification_status": "needs_manual_verification",
        },
    ]

    processor = DataProcessor(processed_dir=tmp_path)
    df = processor.process_records(raw_records)

    assert len(df) == 2
    assert processor.last_duplicates_removed == 2
    assert list(df.columns) == STANDARD_COLUMNS

    row_de = df[df["record_id"] == "DE-001"].iloc[0]
    assert row_de["country"] == "Germany"
    assert row_de["procurement_title"] == "155mm Artillery Ammunition"
    assert row_de["currency"] == "EUR"
    assert row_de["original_currency"] == "€"
    assert row_de["contract_date"] == "2025-05-15"
    assert row_de["equipment_category"] == "Ammunition & Weapons"

    row_pl = df[df["record_id"] == "PL-002"].iloc[0]
    assert row_pl["country"] == "Poland"
    assert row_pl["supplier"] is None
    # Estimated value must NOT be recorded as confirmed contract_value
    assert pd.isna(row_pl["contract_value"]) or row_pl["contract_value"] is None
    assert row_pl["currency"] == "PLN"

    csv_path = processor.save_processed_csv(df)
    assert csv_path.exists()
    reloaded = pd.read_csv(csv_path)
    assert len(reloaded) == 2

    json_path = tmp_path / "export.json"
    json_path.write_text(df.to_json(orient="records", indent=2), encoding="utf-8")
    loaded_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(loaded_json) == 2
    assert loaded_json[0]["source_url"].startswith("https://")


def test_standardize_equipment_category() -> None:
    assert standardize_equipment_category(title="F126 Frigate Naval Program") == "Naval Vessels & Maritime"
    assert standardize_equipment_category(title="IRIS-T SLM Air Defense Radar") == "Defense Electronics & C4ISR"
    assert standardize_equipment_category(cpv_codes="35411000") == "Armored Vehicles & Land Systems"
