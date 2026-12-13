"""Adaptable web scraper and API collector for European military procurement sources."""

from __future__ import annotations

import json
import logging
import re
import ssl
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import pandas as pd
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter

from src.ai_extractor import BaseInformationExtractor, RuleBasedProcurementExtractor
from src.pdf_extractor import PDFExtractor
from src.source_manager import SourceConfig

logger = logging.getLogger(__name__)

CIVILIAN_EXCLUSION_KEYWORDS = (
    "straży pożarnej",
    "feuerwehr",
    "sdis",
    "sapeurs-pompiers",
    "polizei",
    "policja",
    "police",
    "stadt ",
    "gemeinde ",
    "commune ",
    "gmina ",
    "rettungsdienst",
    "piscine",
    "leśnictwo",
    "tasers",
    "caméras mobiles",
    "arrêté préfectoral",
    "branżowego centrum",
    "angehoerige-einsatzkraefte",
    "familien von einsatzkräften",
)

MILITARY_KEYWORDS = (
    "bundeswehr",
    "baainbw",
    "bmvg",
    "rüstung",
    "beschaffung",
    "f-35",
    "eurofighter",
    "panzer",
    "fregatte",
    "flugabwehr",
    "munition",
    "patriot",
    "iris-t",
    "armées",
    "armement",
    "dga",
    "défense",
    "blindé",
    "frégate",
    "rafale",
    "missile",
    "wojsko",
    "uzbrojenia",
    "obrony",
    "zbrojeni",
    "ammunition",
    "defence",
    "defense",
    "military",
    "armored",
    "armoured",
    "contract",
    "zamówienie",
    "porozumienie",
    "dostawa",
    "modernizacj",
)


class _SystemSSLAdapter(HTTPAdapter):
    """HTTPAdapter configured with the OS trusted certificate store."""

    def init_poolmanager(self, *args: Any, **kwargs: Any) -> None:
        ctx = ssl.create_default_context()
        kwargs["ssl_context"] = ctx
        super().init_poolmanager(*args, **kwargs)


class ProcurementScraper:
    """Collects military procurement records from APIs, HTML pages, and PDF documents."""

    def __init__(
        self,
        raw_dir: Path,
        user_agent: str = "EuropeanMilitaryProcurementTracker/1.0 (+research-portfolio)",
        timeout: int = 20,
        extractor: Optional[BaseInformationExtractor] = None,
    ) -> None:
        self.raw_dir = Path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        (self.raw_dir / "html").mkdir(parents=True, exist_ok=True)
        (self.raw_dir / "api").mkdir(parents=True, exist_ok=True)

        self.user_agent = user_agent
        self.timeout = timeout
        self.extractor = extractor or RuleBasedProcurementExtractor()
        self.pdf_extractor = PDFExtractor(raw_dir=self.raw_dir, user_agent=user_agent, timeout=30)

        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": user_agent,
                "Accept-Language": "en-US,en;q=0.9,de;q=0.8,fr;q=0.8,pl;q=0.8",
            }
        )
        self.session.mount("https://", _SystemSSLAdapter())
        self._robots_cache: Dict[str, Optional[RobotFileParser]] = {}

    def is_allowed_by_robots(self, url: str) -> bool:
        """Check robots.txt politely before scraping HTML/PDF endpoints."""
        parsed = urlparse(url)
        base = f"{parsed.scheme}://{parsed.netloc}"
        if base not in self._robots_cache:
            robots_url = f"{base}/robots.txt"
            rp = RobotFileParser()
            try:
                resp = self.session.get(robots_url, timeout=10)
                if resp.status_code == 200:
                    rp.parse(resp.text.splitlines())
                    self._robots_cache[base] = rp
                else:
                    self._robots_cache[base] = None
            except requests.RequestException:
                self._robots_cache[base] = None

        cached = self._robots_cache[base]
        if cached is None:
            return True
        return cached.can_fetch(self.user_agent, url)

    def collect_from_source(self, source: SourceConfig) -> List[Dict[str, Any]]:
        """Dispatch collection to the appropriate handler for the given source."""
        if not source.enabled:
            logger.info("Skipping disabled source: %s", source.source_id)
            return []

        logger.info("Collecting from source: %s (%s)", source.source_name, source.source_type)
        if source.source_id.startswith("ted_eu"):
            return self._collect_ted_api(source)
        if source.source_id == "boamp_france":
            return self._collect_boamp_api(source)
        if source.source_type == "html":
            return self._collect_html_portal(source)
        if source.source_type == "pdf":
            return self._collect_pdf_portal(source)

        logger.warning("Unsupported source type %s for %s", source.source_type, source.source_id)
        return []

    def _collect_ted_api(self, source: SourceConfig) -> List[Dict[str, Any]]:
        """Query the official EU TED v3 Search API for military procurement notices."""
        buyer_country = source.params.get("buyer_country", "DEU")
        limit = int(source.params.get("limit", 5))
        # Request slightly more to allow filtering out civilian fire/police/municipal CPV 35* notices
        fetch_limit = min(limit * 6, 40)

        query = (
            "(classification-cpv = 353* OR classification-cpv = 354* OR "
            "classification-cpv = 355* OR classification-cpv = 356* OR "
            "classification-cpv = 357* OR classification-cpv = 7522*) "
            f"AND buyer-country = {buyer_country} AND publication-date >= 20240601"
        )
        payload = {
            "query": query,
            "fields": [
                "publication-number",
                "title-proc",
                "title-lot",
                "description-proc",
                "publication-date",
                "contract-conclusion-date",
                "buyer-country",
                "buyer-name",
                "classification-cpv",
                "notice-type",
                "total-value",
                "total-value-cur",
            ],
            "limit": fetch_limit,
        }

        try:
            time.sleep(source.rate_limit_seconds)
            resp = self.session.post(source.endpoint_url, json=payload, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as exc:
            logger.error("TED API error for %s: %s", source.source_id, exc)
            return []

        raw_file = self.raw_dir / "api" / f"{source.source_id}_raw.json"
        raw_file.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

        records: List[Dict[str, Any]] = []
        seen_nums: Set[str] = set()

        for notice in data.get("notices", []):
            pub_num = notice.get("publication-number")
            if not pub_num or pub_num in seen_nums:
                continue

            buyer_name = _first_multilingual_text(notice.get("buyer-name"))
            title = _first_multilingual_text(notice.get("title-proc")) or _first_multilingual_text(
                notice.get("title-lot")
            )
            desc = _first_multilingual_text(notice.get("description-proc"))

            combined_lower = f"{buyer_name or ''} {title or ''}".lower()
            if any(ex in combined_lower for ex in CIVILIAN_EXCLUSION_KEYWORDS):
                continue

            if not title:
                continue

            seen_nums.add(pub_num)
            notice_type = str(notice.get("notice-type") or "").lower()
            if notice_type.startswith("can"):
                stage = "awarded_contract"
            elif notice_type.startswith("pin"):
                stage = "planned_procurement"
            else:
                stage = "announced_procurement"

            # Only assign contract_value on awarded contract notices
            raw_val = notice.get("total-value") if stage == "awarded_contract" else None
            raw_cur = _first_list_item(notice.get("total-value-cur")) if raw_val is not None else None
            c_date = (
                _first_list_item(notice.get("contract-conclusion-date"))
                if stage == "awarded_contract"
                else None
            )

            cpvs = notice.get("classification-cpv") or []
            cpv_str = ", ".join(sorted(set(str(c) for c in cpvs)))

            records.append(
                {
                    "record_id": f"TED-{buyer_country}-{pub_num}",
                    "country": source.country,
                    "procurement_title": title,
                    "cpv_codes": cpv_str,
                    "equipment_category": None,
                    "supplier": None,
                    "contract_value": raw_val,
                    "currency": raw_cur,
                    "contract_date": c_date,
                    "announcement_date": notice.get("publication-date"),
                    "procurement_stage": stage,
                    "procurement_description": desc or (f"Buyer: {buyer_name}; CPV: {cpv_str}" if buyer_name else f"CPV: {cpv_str}"),
                    "source_name": source.source_name,
                    "source_url": f"https://ted.europa.eu/en/notice/-/detail/{pub_num}",
                    "source_document": raw_file.name,
                    "extraction_method": "api_json",
                    "verification_status": "verified" if stage != "awarded_contract" or raw_val is None else "needs_manual_verification",
                }
            )
            if len(records) >= limit:
                break

        logger.info("Collected %d records from %s", len(records), source.source_id)
        return records

    def _collect_boamp_api(self, source: SourceConfig) -> List[Dict[str, Any]]:
        """Query the official French BOAMP open data API for defence ministry notices."""
        limit = int(source.params.get("limit", 5))
        params = {
            "where": (
                '(search(nomacheteur, "direction générale de l\'armement") '
                'OR search(nomacheteur, "ministère des armées")) '
                'AND dateparution >= "2024-06-01"'
            ),
            "order_by": "dateparution DESC",
            "limit": min(limit * 3, 20),
        }

        try:
            time.sleep(source.rate_limit_seconds)
            resp = self.session.get(source.endpoint_url, params=params, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as exc:
            logger.error("BOAMP API error: %s", exc)
            return []

        raw_file = self.raw_dir / "api" / f"{source.source_id}_raw.json"
        raw_file.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

        records: List[Dict[str, Any]] = []
        for item in data.get("results", []):
            idweb = item.get("idweb")
            title = item.get("objet")
            if not idweb or not title:
                continue

            titulaire = item.get("titulaire")
            supplier = ", ".join(titulaire) if isinstance(titulaire, list) and titulaire else (
                titulaire if isinstance(titulaire, str) else None
            )

            # Determine stage from presence of award supplier or notice nature
            nature_lbl = str(item.get("nature_libelle") or "").lower()
            if supplier or "attribution" in nature_lbl:
                stage = "awarded_contract"
            else:
                stage = "announced_procurement"

            contract_val, currency = self._extract_boamp_award_value(item.get("donnees"), stage)
            buyer = item.get("nomacheteur") or "Ministère des Armées"
            descriptors = item.get("descripteur_libelle")
            desc_text = f"Buyer: {buyer}"
            if descriptors:
                desc_text += f"; Descriptors: {', '.join(descriptors) if isinstance(descriptors, list) else descriptors}"

            records.append(
                {
                    "record_id": f"BOAMP-FR-{idweb}",
                    "country": "France",
                    "procurement_title": title,
                    "equipment_category": None,
                    "supplier": supplier,
                    "contract_value": contract_val,
                    "currency": currency,
                    "contract_date": item.get("dateparution") if stage == "awarded_contract" else None,
                    "announcement_date": item.get("dateparution"),
                    "procurement_stage": stage,
                    "procurement_description": desc_text,
                    "source_name": source.source_name,
                    "source_url": item.get("url_avis") or f"https://www.boamp.fr/pages/avis/?q=idweb:{idweb}",
                    "source_document": raw_file.name,
                    "extraction_method": "api_json",
                    "verification_status": "verified",
                }
            )
            if len(records) >= limit:
                break

        logger.info("Collected %d records from %s", len(records), source.source_id)
        return records

    @staticmethod
    def _extract_boamp_award_value(donnees_raw: Any, stage: str) -> tuple[Optional[float], Optional[str]]:
        """Extract confirmed award value from BOAMP `donnees` JSON only for awarded contracts."""
        if stage != "awarded_contract" or not donnees_raw:
            return None, None
        try:
            donnees = json.loads(donnees_raw) if isinstance(donnees_raw, str) else donnees_raw
        except Exception:
            return None, None
        if not isinstance(donnees, dict):
            return None, None

        # Search recursively for confirmed award amount keys in BOAMP EFORMS/FNSimple payloads
        serialized = json.dumps(donnees, ensure_ascii=False)
        # Only parse explicit PayableAmount / AwardValue (never EstimatedOverallContractAmount)
        match = re.search(
            r'"(?:PayableAmount|VALEUR_ATTRIBUTION|MONTANT_HT)"\s*:\s*"?([0-9]+(?:\.[0-9]+)?)"?',
            serialized,
        )
        if match:
            try:
                return float(match.group(1)), "EUR"
            except ValueError:
                return None, None
        return None, None

    def _collect_html_portal(self, source: SourceConfig) -> List[Dict[str, Any]]:
        """Scrape procurement-related announcements from adaptable HTML portals."""
        if not self.is_allowed_by_robots(source.endpoint_url):
            logger.warning("robots.txt disallows %s; skipping.", source.endpoint_url)
            return []

        try:
            time.sleep(source.rate_limit_seconds)
            resp = self.session.get(source.endpoint_url, timeout=self.timeout)
            resp.raise_for_status()
        except requests.RequestException as exc:
            logger.error("HTML fetch failed for %s: %s", source.endpoint_url, exc)
            return []

        listing_path = self.raw_dir / "html" / f"{source.source_id}_listing.html"
        listing_path.write_text(resp.text, encoding="utf-8")

        soup = BeautifulSoup(resp.text, "html.parser")
        candidate_links: List[tuple[str, str]] = []
        seen_urls: Set[str] = set()

        for anchor in soup.select("a[href]"):
            href = anchor.get("href", "").strip()
            text = " ".join(anchor.get_text().split())
            if not href or len(text) < 20:
                continue
            full_url = urljoin(source.base_url, href)
            if urlparse(full_url).netloc != urlparse(source.base_url).netloc:
                continue
            if full_url == source.endpoint_url or full_url in seen_urls:
                continue
            if any(skip in full_url.lower() for skip in ("mailto:", "javascript:", "share", ".pdf", "#")):
                continue

            # Country/portal-specific article path heuristics
            if source.source_id == "bmvg_germany_html" and "/de/aktuelles/" not in full_url:
                continue
            if source.source_id == "mon_poland_html" and (
                "/web/obrona-narodowa/" not in full_url or "aktualnosci" in full_url
            ):
                continue

            combined = f"{text} {full_url}".lower()
            if any(ex in combined for ex in CIVILIAN_EXCLUSION_KEYWORDS):
                continue
            if any(kw in combined for kw in MILITARY_KEYWORDS):
                seen_urls.add(full_url)
                candidate_links.append((text, full_url))

        max_articles = int(source.params.get("max_articles", 3))
        records: List[Dict[str, Any]] = []

        for idx, (link_title, article_url) in enumerate(candidate_links[:max_articles], start=1):
            if not self.is_allowed_by_robots(article_url):
                continue
            try:
                time.sleep(source.rate_limit_seconds)
                art_resp = self.session.get(article_url, timeout=self.timeout)
                art_resp.raise_for_status()
            except requests.RequestException as exc:
                logger.warning("Failed to fetch article %s: %s", article_url, exc)
                continue

            art_file = self.raw_dir / "html" / f"{source.source_id}_article_{idx}.html"
            art_file.write_text(art_resp.text, encoding="utf-8")

            art_soup = BeautifulSoup(art_resp.text, "html.parser")
            heading = art_soup.select_one("article h1, article h2, main h1, main h2") or art_soup.find("h1")
            raw_h = " ".join(heading.get_text().split()) if heading else ""
            if not raw_h or raw_h.lower().startswith("gov.pl"):
                page_title = link_title
            else:
                page_title = raw_h

            paragraphs = []
            for p in art_soup.select("main p, article p, .article-area p, p"):
                ptxt = " ".join(p.get_text().split())
                if len(ptxt) <= 40:
                    continue
                if "javascript ist deaktiviert" in ptxt.lower() or "aktivieren sie javascript" in ptxt.lower():
                    continue
                paragraphs.append(ptxt)
            body_text = "\n".join(paragraphs[:8])
            pub_date = self._extract_html_date(art_soup)

            extracted = self.extractor.extract(
                text=f"{page_title}\n{body_text}",
                country=source.country,
                source_name=source.source_name,
                source_url=article_url,
                source_document=art_file.name,
                record_id=f"HTML-{source.country[:2].upper()}-{idx:03d}",
            )
            extracted["procurement_title"] = page_title
            if pub_date and not extracted.get("announcement_date"):
                extracted["announcement_date"] = pub_date
            extracted["extraction_method"] = "html_scraping"
            extracted["verification_status"] = "needs_manual_verification"
            records.append(extracted)

        logger.info("Collected %d HTML records from %s", len(records), source.source_id)
        return records

    @staticmethod
    def _extract_html_date(soup: BeautifulSoup) -> Optional[str]:
        """Extract publication date from standard HTML meta or time tags."""
        time_tag = soup.find("time")
        if time_tag:
            dt = time_tag.get("datetime") or time_tag.get_text(strip=True)
            if dt:
                return dt
        for meta_name in ("date", "DC.date", "article:published_time", "pubdate"):
            meta = soup.find("meta", attrs={"name": meta_name}) or soup.find(
                "meta", attrs={"property": meta_name}
            )
            if meta and meta.get("content"):
                return str(meta["content"])
        return None

    def _collect_pdf_portal(self, source: SourceConfig) -> List[Dict[str, Any]]:
        """Discover official procurement PDFs on a portal and extract structured records."""
        if not self.is_allowed_by_robots(source.endpoint_url):
            logger.warning("robots.txt disallows %s; skipping.", source.endpoint_url)
            return []

        try:
            time.sleep(source.rate_limit_seconds)
            resp = self.session.get(source.endpoint_url, timeout=self.timeout)
            resp.raise_for_status()
        except requests.RequestException as exc:
            logger.error("PDF portal fetch failed for %s: %s", source.endpoint_url, exc)
            return []

        soup = BeautifulSoup(resp.text, "html.parser")
        pdf_urls: List[str] = []
        for anchor in soup.select("a[href]"):
            href = anchor.get("href", "").strip()
            if ".pdf" in href.lower():
                full_url = urljoin(source.base_url, href)
                if full_url not in pdf_urls:
                    pdf_urls.append(full_url)

        max_pdfs = int(source.params.get("max_pdfs", 1))
        max_records = int(source.params.get("max_records_from_pdf", 3))
        max_pdf_bytes = int(source.params.get("max_pdf_bytes", 1_000_000))
        records: List[Dict[str, Any]] = []

        # Prefer cached PDFs or official PDFs within max_pdf_bytes to avoid throttled downloads
        selected_pdf_urls: List[str] = []
        for candidate in pdf_urls:
            fname = re.sub(r"[^A-Za-z0-9._-]", "_", Path(urlparse(candidate).path).name or "document.pdf")
            if (self.pdf_extractor.pdf_dir / fname).exists():
                selected_pdf_urls.append(candidate)
                if len(selected_pdf_urls) >= max_pdfs:
                    break
        if len(selected_pdf_urls) < max_pdfs:
            for candidate in pdf_urls:
                if candidate in selected_pdf_urls:
                    continue
                try:
                    head = self.session.head(candidate, timeout=8, allow_redirects=True)
                    cl = int(head.headers.get("Content-Length", "0") or 0)
                    if 0 < cl <= max_pdf_bytes:
                        selected_pdf_urls.append(candidate)
                except Exception:
                    continue
                if len(selected_pdf_urls) >= max_pdfs:
                    break
        if not selected_pdf_urls:
            selected_pdf_urls = pdf_urls[:max_pdfs]

        for pdf_url in selected_pdf_urls[:max_pdfs]:
            time.sleep(source.rate_limit_seconds)
            pdf_result = self.pdf_extractor.extract_from_url(pdf_url)
            if pdf_result.is_scanned_or_empty or not pdf_result.relevant_paragraphs:
                logger.warning("No extractable procurement paragraphs in PDF %s", pdf_url)
                continue

            # Select distinct substantive paragraphs describing specific weapon/procurement programs
            selected_paras: List[str] = []
            for para in pdf_result.relevant_paragraphs:
                if len(para) < 120:
                    continue
                if any(
                    kw in para.lower()
                    for kw in (
                        "eurofighter",
                        "f-35",
                        "fregatte",
                        "boxer",
                        "puma",
                        "iris-t",
                        "patriot",
                        "ch-47",
                        "a400m",
                        "panzerhaubitze",
                        "u-boot",
                        "u212",
                        "leopard",
                    )
                ):
                    selected_paras.append(para)
                if len(selected_paras) >= max_records:
                    break

            if not selected_paras:
                selected_paras = pdf_result.relevant_paragraphs[:max_records]

            for idx, para in enumerate(selected_paras, start=1):
                extracted = self.extractor.extract(
                    text=para,
                    country=source.country,
                    source_name=source.source_name,
                    source_url=pdf_url,
                    source_document=pdf_result.document_name,
                    record_id=f"PDF-{source.country[:2].upper()}-{idx:03d}",
                )
                extracted["extraction_method"] = "pdf_text"
                extracted["verification_status"] = "needs_manual_verification"
                records.append(extracted)

        logger.info("Collected %d PDF-extracted records from %s", len(records), source.source_id)
        return records


def _first_multilingual_text(field: Any) -> Optional[str]:
    """Extract the best available language string from TED multilingual dict/list structures."""
    if field is None:
        return None
    if isinstance(field, str):
        return field
    if isinstance(field, list):
        for item in field:
            if isinstance(item, str) and item.strip():
                return item.strip()
        return None
    if isinstance(field, dict):
        for lang in ("eng", "ENG", "deu", "DEU", "fra", "FRA", "pol", "POL"):
            if lang in field:
                val = _first_multilingual_text(field[lang])
                if val:
                    return val
        for val in field.values():
            extracted = _first_multilingual_text(val)
            if extracted:
                return extracted
    return None


def _first_list_item(field: Any) -> Optional[str]:
    """Return the first element if field is a non-empty list, else stringified scalar."""
    if isinstance(field, list) and field:
        return str(field[0])
    if field is not None and not isinstance(field, (dict, list)):
        return str(field)
    return None
