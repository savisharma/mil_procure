"""Data cleaning, standardization, and transformation for procurement records."""

from __future__ import annotations

import html
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

STANDARD_COLUMNS: List[str] = [
    "record_id",
    "country",
    "procurement_title",
    "equipment_category",
    "supplier",
    "contract_value",
    "currency",
    "original_contract_value",
    "original_currency",
    "contract_date",
    "announcement_date",
    "procurement_stage",
    "procurement_description",
    "source_name",
    "source_url",
    "source_document",
    "extraction_method",
    "verification_status",
]

COUNTRY_ALIASES: Dict[str, str] = {
    "de": "Germany",
    "deu": "Germany",
    "germany": "Germany",
    "deutschland": "Germany",
    "allemagne": "Germany",
    "niemcy": "Germany",
    "federal republic of germany": "Germany",
    "fr": "France",
    "fra": "France",
    "france": "France",
    "frankreich": "France",
    "francja": "France",
    "french republic": "France",
    "pl": "Poland",
    "pol": "Poland",
    "poland": "Poland",
    "polen": "Poland",
    "pologne": "Poland",
    "polska": "Poland",
    "republic of poland": "Poland",
}

CURRENCY_ALIASES: Dict[str, str] = {
    "€": "EUR",
    "eur": "EUR",
    "euro": "EUR",
    "euros": "EUR",
    "zł": "PLN",
    "zl": "PLN",
    "pln": "PLN",
    "zloty": "PLN",
    "złoty": "PLN",
    "$": "USD",
    "usd": "USD",
    "us$": "USD",
    "£": "GBP",
    "gbp": "GBP",
    "chf": "CHF",
}

CATEGORY_KEYWORDS: List[Tuple[str, Tuple[str, ...]]] = [
    (
        "Ammunition & Weapons",
        (
            "353", "ammunition", "munition", "amunicja", "missile", "rakete", "pocisk",
            "weapon", "waffe", "broń", "rifle", "gewehr", "carabine", "torpedo",
            "155mm", "155 mm", "artillery shell", "shells", "explosive", "granat",
            "armement", "uzbrojenia", "sturmgewehr", "maschinenkanone", "patrone",
        ),
    ),
    (
        "Armored Vehicles & Land Systems",
        (
            "354", "armored", "armoured", "tank", "panzer", "ifv", "apc", "howitzer",
            "self-propelled artillery", "haubitze", "blindé", "véhicule", "vehicle", "fahrzeug",
            "pojazd", "leopard", "boxer", "puma", "griffon", "jaguar", "borsuk",
            "rosomak", "krab", "k2", "abrams", "radpanzer", "char",
        ),
    ),
    (
        "Naval Vessels & Maritime",
        (
            "355", "frigate", "fregatte", "frégate", "submarine", "u-boot", "sous-marin",
            "corvette", "korvette", "vessel", "warship", "naval", "maritime",
            "marine", "okręt", "marynarka", "ship", "schiff",
        ),
    ),
    (
        "Aircraft & Aerospace",
        (
            "356", "aircraft", "helicopter", "hubschrauber", "hélicoptère", "śmigłowiec",
            "samolot", "fighter", "drone", "uav", "unmanned", "eurofighter", "f-35",
            "rafale", "a400m", "nh90", "ch-47", "avion", "luftfahrzeug", "flugzeug",
            "aerospace",
        ),
    ),
    (
        "Defense Electronics & C4ISR",
        (
            "357", "radar", "sensor", "radio", "funkgerät", "satellit", "satellite",
            "cyber", "c4isr", "sonar", "optron", "air defense", "air defence",
            "flugabwehr", "patriot", "iris-t", "electronic", "communication",
            "łączność", "reconnaissance", "surveillance", "command",
        ),
    ),
    (
        "Protective Gear & Logistics",
        (
            "351", "358", "uniform", "helmet", "helm", "vest", "body armor", "truck",
            "lkw", "camion", "ciężarówka", "logistics", "logistik", "clothing",
            "bekleidung", "boot", "individual equipment", "schutzausrüstung", "mundur",
        ),
    ),
    (
        "Military Infrastructure & Services",
        (
            "7522", "maintenance", "wartung", "instandhaltung", "repair", "training",
            "construction", "barracks", "kaserne", "infrastructure", "support",
            "serwis", "modernizacja", "naprawa", "szkolenie", "defence services",
            "defense services",
        ),
    ),
]

MISSING_TOKENS = {"", "none", "null", "nan", "n/a", "na", "unknown", "-", "—"}


def clean_text(value: Any) -> Optional[str]:
    """Normalize whitespace, decode HTML entities, strip HTML tags, and map missing tokens to None."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = html.unescape(html.unescape(str(value)))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if text.lower() in MISSING_TOKENS:
        return None
    return text


def standardize_country(value: Any) -> Optional[str]:
    """Map country codes and multilingual names to standard English country names."""
    cleaned = clean_text(value)
    if not cleaned:
        return None
    key = cleaned.lower()
    if key in COUNTRY_ALIASES:
        return COUNTRY_ALIASES[key]
    return cleaned.title()


def normalize_date(value: Any) -> Optional[str]:
    """Normalize a date string to ISO-8601 (YYYY-MM-DD), returning None if invalid."""
    cleaned = clean_text(value)
    if not cleaned:
        return None

    # Handle ISO timestamp or YYYY-MM-DD with optional timezone offset (e.g. 2024-06-05+02:00)
    iso_match = re.match(r"^(\d{4}-\d{2}-\d{2})(?:[T\sZ+\-].*)?$", cleaned)
    if iso_match:
        candidate = iso_match.group(1)
        try:
            datetime.strptime(candidate, "%Y-%m-%d")
            return candidate
        except ValueError:
            return None

    # Compact YYYYMMDD
    if re.fullmatch(r"\d{8}", cleaned):
        try:
            return datetime.strptime(cleaned, "%Y%m%d").strftime("%Y-%m-%d")
        except ValueError:
            return None

    # Common European and text date formats
    formats = (
        "%d.%m.%Y",
        "%d/%m/%Y",
        "%Y/%m/%d",
        "%d-%m-%Y",
        "%B %d, %Y",
        "%b %d, %Y",
        "%d %B %Y",
        "%d %b %Y",
    )
    for fmt in formats:
        try:
            return datetime.strptime(cleaned, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue

    # Last resort: pandas parser for unambiguous strings with 4-digit year
    if re.search(r"\b(19|20)\d{2}\b", cleaned):
        try:
            parsed = pd.to_datetime(cleaned, errors="raise", dayfirst=True)
            return parsed.strftime("%Y-%m-%d")
        except Exception:
            return None

    return None


def normalize_currency(value: Any) -> Optional[str]:
    """Standardize currency symbols or names to uppercase ISO-4217 codes."""
    cleaned = clean_text(value)
    if not cleaned:
        return None
    lower = cleaned.lower()
    if lower in CURRENCY_ALIASES:
        return CURRENCY_ALIASES[lower]
    if re.fullmatch(r"[A-Za-z]{3}", cleaned):
        return cleaned.upper()
    return cleaned.upper()


def parse_numeric_value(value: Any) -> Optional[float]:
    """Parse numeric contract value safely without inventing or coercing missing values."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (int, float)):
        val = float(value)
        return round(val, 2) if val >= 0 else None

    cleaned = clean_text(value)
    if not cleaned:
        return None

    # Do not treat textual ranges or unparseable placeholders as numbers
    token = re.sub(r"[^\d.,]", "", cleaned)
    if not token:
        return None

    if "," in token and "." in token:
        if token.rfind(",") > token.rfind("."):
            token = token.replace(".", "").replace(",", ".")
        else:
            token = token.replace(",", "")
    elif "," in token:
        parts = token.split(",")
        token = token.replace(",", ".") if len(parts[-1]) <= 2 else token.replace(",", "")

    try:
        parsed = float(token)
        return round(parsed, 2) if parsed >= 0 else None
    except ValueError:
        return None


def standardize_equipment_category(
    category: Any = None,
    title: Any = None,
    description: Any = None,
    cpv_codes: Any = None,
) -> str:
    """Classify procurement into a standardized military equipment category."""
    combined = " ".join(
        part for part in (
            clean_text(category) or "",
            clean_text(cpv_codes) or "",
            clean_text(title) or "",
            clean_text(description) or "",
        )
        if part
    ).lower()

    for std_cat, keywords in CATEGORY_KEYWORDS:
        if any(kw in combined for kw in keywords):
            return std_cat

    return "Other Defence Equipment"


class DataProcessor:
    """Cleans, standardizes, deduplicates, and exports procurement datasets."""

    def __init__(self, processed_dir: Optional[Path] = None) -> None:
        self.processed_dir = Path(processed_dir) if processed_dir else None
        if self.processed_dir:
            self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.last_duplicates_removed: int = 0

    def process_records(self, records: List[Dict[str, Any]]) -> pd.DataFrame:
        """Transform raw extracted dictionaries into a standardized pandas DataFrame."""
        if not records:
            self.last_duplicates_removed = 0
            return pd.DataFrame(columns=STANDARD_COLUMNS)

        normalized_rows: List[Dict[str, Any]] = []
        for idx, rec in enumerate(records):
            row = self._normalize_single_record(rec, fallback_index=idx + 1)
            normalized_rows.append(row)

        df = pd.DataFrame(normalized_rows)
        df = self._deduplicate(df)

        # Ensure consistent column order
        for col in STANDARD_COLUMNS:
            if col not in df.columns:
                df[col] = None
        df = df[STANDARD_COLUMNS].copy()

        # Replace pandas NaN with None for clean JSON/export handling
        df = df.where(pd.notnull(df), None)
        logger.info(
            "Processed %d records (%d duplicates removed).",
            len(df),
            self.last_duplicates_removed,
        )
        return df

    def _normalize_single_record(self, rec: Dict[str, Any], fallback_index: int) -> Dict[str, Any]:
        title = clean_text(rec.get("procurement_title"))
        description = clean_text(rec.get("procurement_description"))
        country = standardize_country(rec.get("country"))

        orig_value = rec.get("original_contract_value", rec.get("contract_value"))
        orig_currency = clean_text(rec.get("original_currency", rec.get("currency")))

        contract_value = parse_numeric_value(rec.get("contract_value"))
        currency = normalize_currency(rec.get("currency"))
        if contract_value is None and not orig_value:
            currency = None

        stage = clean_text(rec.get("procurement_stage")) or "announced_procurement"
        # Enforce rule: estimated values must not be stored as confirmed contract_value
        if rec.get("is_estimated_value") is True:
            contract_value = None

        category = standardize_equipment_category(
            category=rec.get("equipment_category"),
            title=title,
            description=description,
            cpv_codes=rec.get("cpv_codes"),
        )

        record_id = clean_text(rec.get("record_id")) or f"REC-{fallback_index:04d}"

        return {
            "record_id": record_id,
            "country": country,
            "procurement_title": title,
            "equipment_category": category,
            "supplier": clean_text(rec.get("supplier")),
            "contract_value": contract_value,
            "currency": currency,
            "original_contract_value": orig_value if orig_value not in (None, "") else None,
            "original_currency": orig_currency,
            "contract_date": normalize_date(rec.get("contract_date")),
            "announcement_date": normalize_date(rec.get("announcement_date")),
            "procurement_stage": stage,
            "procurement_description": description,
            "source_name": clean_text(rec.get("source_name")),
            "source_url": clean_text(rec.get("source_url")),
            "source_document": clean_text(rec.get("source_document")),
            "extraction_method": clean_text(rec.get("extraction_method")) or "unknown",
            "verification_status": clean_text(rec.get("verification_status")) or "needs_manual_verification",
        }

    def _deduplicate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicate records by record_id and normalized title/country/URL."""
        initial_count = len(df)
        if initial_count == 0:
            self.last_duplicates_removed = 0
            return df

        df = df.drop_duplicates(subset=["record_id"], keep="first").copy()

        # Secondary semantic deduplication on lowercased title + country + source_url
        df["_dedup_key"] = (
            df["country"].fillna("").str.lower().str.strip()
            + "|"
            + df["procurement_title"].fillna("").str.lower().str.strip()
            + "|"
            + df["source_url"].fillna("").str.lower().str.strip()
        )
        # Only deduplicate rows where title is non-empty
        has_title = df["procurement_title"].notna()
        deduped_titled = df[has_title].drop_duplicates(subset=["_dedup_key"], keep="first")
        untitled = df[~has_title]
        combined = pd.concat([deduped_titled, untitled], ignore_index=True)
        combined = combined.drop(columns=["_dedup_key"])

        self.last_duplicates_removed = initial_count - len(combined)
        return combined

    def save_processed_csv(self, df: pd.DataFrame, filename: str = "processed_procurement.csv") -> Path:
        """Save the cleaned dataset to data/processed/ as CSV."""
        if not self.processed_dir:
            raise ValueError("processed_dir must be configured to save processed CSV.")
        out_path = self.processed_dir / filename
        df.to_csv(out_path, index=False, encoding="utf-8")
        logger.info("Saved processed dataset (%d rows) to %s", len(df), out_path)
        return out_path


_VALUE_PATTERN = re.compile(
    r"(?:contract\s+value|award\s+value|total\s+value|wert|auftragswert|montant|wartość(?:\s+umowy)?)"
    r"[:\s]*(?:approx\.?|ca\.?|rund|environ|ok\.?)?\s*"
    r"([0-9][0-9.,\s]{0,18})\s*(million|mio\.?|mrd\.?|billion|mld|bn|tys\.?)?\s*"
    r"(EUR|PLN|USD|GBP|€|zł)",
    re.IGNORECASE,
)
_ISO_DATE_PATTERN = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_SUPPLIER_PATTERN = re.compile(
    r"(?:supplier|contractor|awarded\s+to|auftragnehmer|lieferant|titulaire|attributaire|wykonawca)"
    r"[:\s]+([A-ZÄÖÜÉÈÊÀÂŁŚŻŹĆŃ][A-Za-zÄÖÜäöüßÉÈÊÀÂéèêàâŁłŚśŻżŹźĆćŃń0-9&.,\- ]{2,80})",
    re.IGNORECASE,
)


