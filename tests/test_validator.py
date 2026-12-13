"""Unit tests for data validation, URL/date checks, and quality reporting."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.validator import (
    ProcurementValidator,
    is_valid_currency,
    is_valid_iso_date,
    is_valid_url,
)


def test_url_and_date_and_currency_helpers() -> None:
    assert is_valid_url("https://ted.europa.eu/en/notice/-/detail/4151-2024") is True
    assert is_valid_url("http://www.boamp.fr/avis") is True
    assert is_valid_url("ftp://example.com/file") is False
    assert is_valid_url("not-a-url") is False
    assert is_valid_url(None) is False

    assert is_valid_iso_date("2025-10-01") is True
    assert is_valid_iso_date("2025-13-01") is False
    assert is_valid_iso_date("01.10.2025") is False
    assert is_valid_iso_date(None) is True

    assert is_valid_currency("EUR") is True
    assert is_valid_currency("PLN") is True
    assert is_valid_currency("EURO") is False


def test_validator_flags_issues_and_never_auto_verifies_uncertain_records(tmp_path: Path) -> None:
    df = pd.DataFrame(
        [
            # 1. Valid verified API record
            {
                "record_id": "TED-DE-001",
                "country": "Germany",
                "procurement_title": "Boxer Armored Vehicle Maintenance",
                "equipment_category": "Armored Vehicles & Land Systems",
                "supplier": "ARTEC GmbH",
                "contract_value": 12000000.0,
                "currency": "EUR",
                "contract_date": "2025-03-10",
                "announcement_date": "2025-03-10",
                "procurement_stage": "awarded_contract",
                "procurement_description": "Official award notice",
                "source_name": "EU TED",
                "source_url": "https://ted.europa.eu/en/notice/-/detail/1",
                "source_document": None,
                "extraction_method": "api_json",
                "verification_status": "verified",
            },
            # 2. Missing country, invalid URL, invalid date, invalid currency
            {
                "record_id": "BAD-002",
                "country": None,
                "procurement_title": "Unknown Tender",
                "equipment_category": "Other Defence Equipment",
                "supplier": None,
                "contract_value": 500000.0,
                "currency": "EURO_BAD",
                "contract_date": "31/02/2025",
                "announcement_date": None,
                "procurement_stage": "announced_procurement",
                "procurement_description": None,
                "source_name": "Unknown Portal",
                "source_url": "invalid_url",
                "source_document": None,
                "extraction_method": "html_scraping",
                "verification_status": "verified",  # Attempted premature verified status
            },
            # 3. LLM-extracted record with contract_value -> MUST remain needs_manual_verification
            {
                "record_id": "LLM-003",
                "country": "France",
                "procurement_title": "Naval Radar Upgrade",
                "equipment_category": "Defense Electronics & C4ISR",
                "supplier": "Thales",
                "contract_value": 45000000.0,
                "currency": "EUR",
                "contract_date": None,
                "announcement_date": "2025-04-01",
                "procurement_stage": "awarded_contract",
                "procurement_description": "Extracted from press release PDF",
                "source_name": "DGA France",
                "source_url": "https://www.defense.gouv.fr/dga/example",
                "source_document": "dga_release.pdf",
                "extraction_method": "llm_assisted",
                "verification_status": "verified",  # Must be downgraded!
            },
            # 4. Duplicate record_id in DataFrame + inconsistent country name
            {
                "record_id": "TED-DE-001",
                "country": "Austria",
                "procurement_title": "Duplicate ID Entry",
                "equipment_category": "Other Defence Equipment",
                "supplier": None,
                "contract_value": None,
                "currency": None,
                "contract_date": None,
                "announcement_date": "2025-01-10",
                "procurement_stage": "announced_procurement",
                "procurement_description": "Duplicate test",
                "source_name": "EU TED",
                "source_url": "https://ted.europa.eu/en/notice/-/detail/999",
                "source_document": None,
                "extraction_method": "api_json",
                "verification_status": "needs_manual_verification",
            },
        ]
    )

    validator = ProcurementValidator()
    validated_df, report = validator.validate(df, duplicates_removed_in_processing=1)

    assert report["total_records_collected"] == 4
    assert report["duplicate_records"] == 2  # 1 from processing + 1 in final df
    assert report["duplicates_in_final_dataset"] == 1
    assert report["records_with_missing_fields"] >= 1
    assert report["records_requiring_manual_verification"] == 3

    # Record 1 stays verified
    assert validated_df.iloc[0]["verification_status"] == "verified"
    # Record 2 fails validation (must NOT stay verified)
    assert validated_df.iloc[1]["verification_status"] == "validation_failed"
    # Record 3 (LLM-assisted) must require manual verification
    assert validated_df.iloc[2]["verification_status"] == "needs_manual_verification"

    report_path = validator.save_report(report, tmp_path / "validation_report.json")
    assert report_path.exists()
