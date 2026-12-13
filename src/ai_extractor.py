
"""
Information extraction module for European Military Procurement Pipeline.

Provides:
1. BaseInformationExtractor: Common extraction interface.
2. RuleBasedProcurementExtractor: Deterministic regex/keyword extraction.
3. LLMAssistedExtractor: Optional OpenAI-assisted extraction with
   deterministic fallback.

Contract values are extracted only when explicitly stated as confirmed.
All extracted records require manual verification.
"""

from __future__ import annotations

import json
import logging
import os
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class BaseInformationExtractor(ABC):
    """Common interface for procurement information extractors."""

    @abstractmethod
    def extract(
        self,
        text: str,
        country: str,
        source_name: str,
        source_url: str,
        source_document: Optional[str] = None,
        record_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Extract structured procurement information from text."""
        raise NotImplementedError


class RuleBasedProcurementExtractor(BaseInformationExtractor):
    """Extract procurement information using deterministic rules."""

    CATEGORY_KEYWORDS = {
        "Aircraft & Aerospace": (
            "aircraft", "helicopter", "fighter", "jet", "rafale",
            "eurofighter", "chinook", "drone", "uav", "aircraft"
        ),
        "Ammunition & Weapons": (
            "ammunition", "missile", "artillery", "munition",
            "weapon", "rifle", "gun", "155mm", "shell"
        ),
        "Armored Vehicles & Land Systems": (
            "tank", "armored vehicle", "armoured vehicle",
            "leopard", "panzer", "military truck", "land system"
        ),
        "Naval Vessels & Maritime": (
            "frigate", "fregatte", "submarine", "warship",
            "naval", "maritime", "corvette"
        ),
        "Defense Electronics & C4ISR": (
            "radar", "c4isr", "command and control",
            "air defense", "air defence", "electronic warfare",
            "communication system", "surveillance system",
            "iris-t", "sensor"
        ),
    }

    CURRENCY_CODES = {
        "€": "EUR",
        "eur": "EUR",
        "pln": "PLN",
        "zł": "PLN",
        "zl": "PLN",
        "£": "GBP",
        "gbp": "GBP",
        "$": "USD",
        "usd": "USD",
    }

    def _extract_category(self, text: str) -> str:
        lowered = text.lower()

        for category, keywords in self.CATEGORY_KEYWORDS.items():
            if any(keyword in lowered for keyword in keywords):
                return category

        return "Other / Unclassified"

    def _extract_supplier(self, text: str) -> Optional[str]:
        patterns = [
            r"Awarded\s+to\s*:\s*([^\n.;]+)",
            r"Contract\s+awarded\s+to\s*:\s*([^\n.;]+)",
            r"Winner\s*:\s*([^\n.;]+)",
            r"Supplier\s*:\s*([^\n.;]+)",
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1).strip()

        return None

    def _extract_value(self, text: str):
        """
        Extract explicitly confirmed monetary values.

        Estimated, approximate, and indicative values are excluded.
        """
        lines = text.splitlines()

        pattern = re.compile(
            r"(?:(EUR|PLN|GBP|USD|€|£|\$|zł)\s*)?"
            r"(\d[\d\s.,]*)\s*"
            r"(million|mio\.?|billion|bn)?\s*"
            r"(EUR|PLN|GBP|USD|€|£|\$|zł)?",
            re.IGNORECASE,
        )

        for line in lines:
            lowered = line.lower()

            if any(word in lowered for word in (
                "estimated", "estimate", "approximate",
                "approximately", "indicative", "up to"
            )):
                continue

            if not any(word in lowered for word in (
                "contract value", "contract amount",
                "awarded value", "value of the contract"
            )):
                continue

            match = pattern.search(line)
            if not match:
                continue

            number_text = match.group(2).replace(" ", "")
            suffix = (match.group(3) or "").lower()
            currency_text = match.group(1) or match.group(4)

            if not currency_text:
                continue

            # Normalize common European and English number formats.
            if "," in number_text and "." in number_text:
                if number_text.rfind(",") > number_text.rfind("."):
                    number_text = number_text.replace(".", "").replace(",", ".")
                else:
                    number_text = number_text.replace(",", "")
            elif "," in number_text:
                parts = number_text.split(",")
                number_text = (
                    "".join(parts)
                    if len(parts[-1]) == 3
                    else number_text.replace(",", ".")
                )
            elif "." in number_text:
                parts = number_text.split(".")
                if len(parts[-1]) == 3:
                    number_text = "".join(parts)

            try:
                value = float(number_text)
            except ValueError:
                continue

            if suffix in ("million", "mio."):
                value *= 1_000_000
            elif suffix in ("billion", "bn"):
                value *= 1_000_000_000

            currency = self.CURRENCY_CODES.get(currency_text.lower())

            if currency and value >= 0:
                return value, currency

        return None, None

    def _extract_date(self, text: str) -> Optional[str]:
        """Extract a date and normalize it to ISO YYYY-MM-DD."""

        patterns = [
            r"\b(20\d{2})-(\d{2})-(\d{2})\b",
            r"\b(\d{2})[./](\d{2})[./](20\d{2})\b",
        ]

        for index, pattern in enumerate(patterns):
            match = re.search(pattern, text)

            if not match:
                continue

            try:
                if index == 0:
                    year, month, day = map(int, match.groups())
                else:
                    day, month, year = map(int, match.groups())

                from datetime import date
                return date(year, month, day).isoformat()

            except ValueError:
                continue

        return None

    def extract(
        self,
        text: str,
        country: str,
        source_name: str,
        source_url: str,
        source_document: Optional[str] = None,
        record_id: Optional[str] = None,
    ) -> Dict[str, Any]:

        text = text or ""

        contract_value, currency = self._extract_value(text)

        return {
            "record_id": record_id,
            "country": country,
            "procurement_title": (
                text.strip().splitlines()[0][:300]
                if text.strip()
                else "Untitled procurement"
            ),
            "equipment_category": self._extract_category(text),
            "supplier": self._extract_supplier(text),
            "contract_value": contract_value,
            "currency": currency,
            "original_contract_value": contract_value,
            "original_currency": currency,
            "contract_date": None,
            "announcement_date": self._extract_date(text),
            "procurement_stage": "announced_procurement",
            "procurement_description": text[:3000] or None,
            "source_name": source_name,
            "source_url": source_url,
            "source_document": source_document,
            "extraction_method": "rule_based_nlp",
            "verification_status": "needs_manual_verification",
        }


class LLMAssistedExtractor(RuleBasedProcurementExtractor):
    """
    Optional OpenAI-assisted extractor.

    Falls back to rule-based extraction when the SDK, API key,
    or API request is unavailable.
    """

    def __init__(self, model: str = "gpt-4o-mini"):
        self.model = model
        self.api_key = os.getenv("OPENAI_API_KEY")
        self.client = None
        self.llm_available = False

        if self.api_key:
            try:
                from openai import OpenAI

                self.client = OpenAI(api_key=self.api_key)
                self.llm_available = True

            except ImportError:
                logger.warning(
                    "OpenAI package not installed. Using rule-based extraction."
                )

            except Exception as exc:
                logger.warning("OpenAI initialization failed: %s", exc)

    def extract(
        self,
        text: str,
        country: str,
        source_name: str,
        source_url: str,
        source_document: Optional[str] = None,
        record_id: Optional[str] = None,
    ) -> Dict[str, Any]:

        fallback = super().extract(
            text=text,
            country=country,
            source_name=source_name,
            source_url=source_url,
            source_document=source_document,
            record_id=record_id,
        )

        if not self.llm_available or not self.client:
            return fallback

        prompt = f"""
Extract European procurement information from the following text.

Return ONLY valid JSON with these fields:
procurement_title, equipment_category, supplier,
contract_value, currency, contract_date,
announcement_date, procurement_stage,
procurement_description.

Rules:
- Never invent missing information.
- Never treat estimated values as confirmed contract values.
- Use null for unavailable information.
- Dates must use YYYY-MM-DD.
- Contract values must be numeric.
- Preserve the original text's meaning.

Country: {country}

Text:
{text[:12000]}
"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a structured procurement data extraction assistant."
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
                response_format={"type": "json_object"},
            )

            result = json.loads(
                response.choices[0].message.content
            )

            # Only permit known output fields to be overwritten.
            allowed_fields = {
                "procurement_title",
                "equipment_category",
                "supplier",
                "contract_value",
                "currency",
                "contract_date",
                "announcement_date",
                "procurement_stage",
                "procurement_description",
            }

            for key in allowed_fields:
                if key in result:
                    fallback[key] = result[key]

            # Preserve source identity and provenance.
            fallback["record_id"] = record_id
            fallback["country"] = country
            fallback["source_name"] = source_name
            fallback["source_url"] = source_url
            fallback["source_document"] = source_document

            fallback["extraction_method"] = "llm_assisted"
            fallback["verification_status"] = "needs_manual_verification"

            return fallback

        except Exception as exc:
            logger.warning(
                "LLM extraction failed; using rule-based fallback: %s",
                exc,
            )
            return fallback
