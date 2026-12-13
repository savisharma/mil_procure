"""Data validation and quality assurance for European military procurement records."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

import pandas as pd

logger = logging.getLogger(__name__)

VALID_COUNTRIES: Set[str] = {"Germany", "France", "Poland"}
VALID_CURRENCIES: Set[str] = {"EUR", "PLN", "USD", "GBP", "CHF", "SEK", "NOK", "DKK", "CZK"}
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def is_valid_url(url: Any) -> bool:
    """Validate that a URL is HTTP/HTTPS with a non-empty network location."""
    if not isinstance(url, str) or not url.strip():
        return False
    parsed = urlparse(url.strip())
    return parsed.scheme in ("http", "https") and bool(parsed.netloc) and "." in parsed.netloc


def is_valid_iso_date(date_str: Any) -> bool:
    """Validate YYYY-MM-DD calendar date format."""
    if date_str is None or (isinstance(date_str, float) and pd.isna(date_str)):
        return True  # Missing dates are handled separately as missing fields, not invalid format
    if not isinstance(date_str, str) or not ISO_DATE_RE.match(date_str.strip()):
        return False
    try:
        datetime.strptime(date_str.strip(), "%Y-%m-%d")
        return True
    except ValueError:
        return False


def is_valid_currency(currency: Any) -> bool:
    """Check whether currency is a recognized 3-letter ISO-4217 code."""
    if currency is None or (isinstance(currency, float) and pd.isna(currency)):
        return True
    if not isinstance(currency, str):
        return False
    return currency.strip().upper() in VALID_CURRENCIES


class ProcurementValidator:
    """Runs schema, provenance, consistency, and quality checks on procurement DataFrames."""

    def validate(
        self,
        df: pd.DataFrame,
        duplicates_removed_in_processing: int = 0,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Validate all rows in a processed procurement DataFrame.

        Returns the DataFrame with updated `verification_status` (never promoting
        uncertain records to `verified`) and a structured validation report dict.
        """
        validated = df.copy()
        total_records = len(validated)

        if total_records == 0:
            report = {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "total_records_collected": 0,
                "valid_records": 0,
                "records_with_missing_fields": 0,
                "duplicate_records": duplicates_removed_in_processing,
                "duplicates_in_final_dataset": 0,
                "records_requiring_manual_verification": 0,
                "issue_breakdown": {},
                "record_level_issues": [],
            }
            return validated, report

        issue_counts: Dict[str, int] = {
            "missing_country": 0,
            "missing_procurement_title": 0,
            "inconsistent_country_name": 0,
            "invalid_contract_date": 0,
            "invalid_announcement_date": 0,
            "invalid_source_url": 0,
            "missing_source_reference": 0,
            "invalid_currency_format": 0,
            "unverified_contract_value": 0,
            "duplicate_record": 0,
        }

        seen_ids: Set[str] = set()
        seen_keys: Set[Tuple[str, str, str]] = set()
        record_issues: List[Dict[str, Any]] = []

        records_with_missing = 0
        valid_records_count = 0
        manual_verification_count = 0
        dup_in_df = 0

        updated_statuses: List[str] = []

        for idx, row in validated.iterrows():
            issues: List[str] = []
            missing_critical = False
            rec_id = str(row.get("record_id") or f"ROW-{idx}")

            # 1. Missing & inconsistent country
            country = row.get("country")
            if _is_missing(country):
                issues.append("missing_country")
                issue_counts["missing_country"] += 1
                missing_critical = True
            elif str(country).strip() not in VALID_COUNTRIES:
                issues.append(f"inconsistent_country_name:{country}")
                issue_counts["inconsistent_country_name"] += 1

            # 2. Missing procurement title
            title = row.get("procurement_title")
            if _is_missing(title):
                issues.append("missing_procurement_title")
                issue_counts["missing_procurement_title"] += 1
                missing_critical = True

            # 3. Invalid dates
            c_date = row.get("contract_date")
            if not _is_missing(c_date) and not is_valid_iso_date(c_date):
                issues.append(f"invalid_contract_date:{c_date}")
                issue_counts["invalid_contract_date"] += 1

            a_date = row.get("announcement_date")
            if not _is_missing(a_date) and not is_valid_iso_date(a_date):
                issues.append(f"invalid_announcement_date:{a_date}")
                issue_counts["invalid_announcement_date"] += 1

            # 4. Missing source references & invalid URLs
            source_name = row.get("source_name")
            source_url = row.get("source_url")
            if _is_missing(source_name) or _is_missing(source_url):
                issues.append("missing_source_reference")
                issue_counts["missing_source_reference"] += 1
                missing_critical = True
            elif not is_valid_url(source_url):
                issues.append(f"invalid_source_url:{source_url}")
                issue_counts["invalid_source_url"] += 1
                missing_critical = True

            # 5. Currency & unverified contract values
            val = row.get("contract_value")
            curr = row.get("currency")
            if not _is_missing(curr) and not is_valid_currency(curr):
                issues.append(f"invalid_currency_format:{curr}")
                issue_counts["invalid_currency_format"] += 1

            if not _is_missing(val):
                try:
                    num_val = float(val)
                    if num_val < 0:
                        issues.append("negative_contract_value")
                        issue_counts["unverified_contract_value"] += 1
                except (TypeError, ValueError):
                    issues.append("non_numeric_contract_value")
                    issue_counts["unverified_contract_value"] += 1

                if _is_missing(curr):
                    issues.append("contract_value_without_currency")
                    issue_counts["invalid_currency_format"] += 1

                method = str(row.get("extraction_method") or "")
                current_status = str(row.get("verification_status") or "")
                if method in ("llm_assisted", "rule_based_nlp", "pdf_text") or current_status != "verified":
                    issues.append("unverified_contract_value")
                    issue_counts["unverified_contract_value"] += 1

            # 6. Duplicate detection
            semantic_key = (
                str(country or "").strip().lower(),
                str(title or "").strip().lower(),
                str(source_url or "").strip().lower(),
            )
            if rec_id in seen_ids or (not _is_missing(title) and semantic_key in seen_keys):
                issues.append("duplicate_record")
                issue_counts["duplicate_record"] += 1
                dup_in_df += 1
            seen_ids.add(rec_id)
            if not _is_missing(title):
                seen_keys.add(semantic_key)

            # Determine missing fields summary (core schema completeness check)
            if missing_critical or _is_missing(a_date) and _is_missing(c_date):
                records_with_missing += 1

            # Determine final verification_status without auto-promoting uncertain rows
            current_status = str(row.get("verification_status") or "").strip()
            extraction_method = str(row.get("extraction_method") or "").strip()

            if current_status == "sample_illustrative" or extraction_method == "sample_demo":
                final_status = "sample_illustrative"
                if not missing_critical and "invalid_source_url" not in str(issues):
                    valid_records_count += 1
                manual_verification_count += 1
            elif missing_critical or any(
                i.startswith(("invalid_", "missing_", "duplicate_record")) for i in issues
            ):
                final_status = "validation_failed" if missing_critical else "needs_manual_verification"
                manual_verification_count += 1
            elif current_status == "verified" and extraction_method in ("api_json", "html_scraping"):
                # Only records directly parsed from structured official APIs/HTML with no issues remain verified
                final_status = "verified"
                valid_records_count += 1
            else:
                final_status = "needs_manual_verification"
                valid_records_count += 1
                manual_verification_count += 1

            updated_statuses.append(final_status)
            if issues:
                record_issues.append(
                    {
                        "record_id": rec_id,
                        "verification_status": final_status,
                        "issues": issues,
                    }
                )

        validated["verification_status"] = updated_statuses

        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "total_records_collected": total_records,
            "valid_records": valid_records_count,
            "records_with_missing_fields": records_with_missing,
            "duplicate_records": duplicates_removed_in_processing + dup_in_df,
            "duplicates_removed_during_processing": duplicates_removed_in_processing,
            "duplicates_in_final_dataset": dup_in_df,
            "records_requiring_manual_verification": manual_verification_count,
            "issue_breakdown": issue_counts,
            "record_level_issues": record_issues,
        }
        logger.info(
            "Validation complete: %d total, %d valid, %d needing manual verification, %d duplicates.",
            total_records,
            valid_records_count,
            manual_verification_count,
            report["duplicate_records"],
        )
        return validated, report

    @staticmethod
    def save_report(report: Dict[str, Any], output_path: Path) -> Path:
        """Write validation report JSON to disk."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Saved validation report to %s", output_path)
        return output_path


def _is_missing(value: Any) -> bool:
    """Return True if value is None, NaN, or empty string."""
    if value is None:
        return True
    if isinstance(value, float) and pd.isna(value):
        return True
    if isinstance(value, str) and not value.strip():
        return True
    return False
