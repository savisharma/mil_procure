"""PDF document downloading and text extraction for procurement documents."""

from __future__ import annotations

import json
import logging
import re
import ssl
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter

logger = logging.getLogger(__name__)

# Optional PDF libraries — at least one is expected in production
try:
    import pdfplumber
except ImportError:  # pragma: no cover
    pdfplumber = None  # type: ignore

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    fitz = None  # type: ignore

PROCUREMENT_KEYWORDS = (
    # English
    "procurement", "contract", "award", "tender", "defence", "defense",
    "military", "ammunition", "armoured", "armored", "vehicle", "aircraft",
    "frigate", "missile", "radar", "equipment", "supplier", "million", "eur",
    # German
    "beschaffung", "rüstung", "verteidigung", "vergabe", "auftrag", "bundeswehr",
    "baainbw", "bmvg", "haushaltsausschuss", "lieferung", "munition", "panzer",
    "fregatte", "flugabwehr", "mio. euro", "mrd. euro",
    # French
    "marché", "armement", "défense", "ministère des armées", "dga", "attribution",
    "titulaire", "fourniture", "munition", "blindé", "frégate", "montant",
    # Polish
    "zamówienie", "uzbrojenia", "agencja uzbrojenia", "mon", "obrony",
    "dostawa", "kontrakt", "amunicja", "pojazd", "wykonawca", "pln", "wartość",
)


class _SystemSSLAdapter(HTTPAdapter):
    """HTTPAdapter using the OS trust store so HTTPS verification succeeds cleanly."""

    def init_poolmanager(self, *args: Any, **kwargs: Any) -> None:
        ctx = ssl.create_default_context()
        kwargs["ssl_context"] = ctx
        super().init_poolmanager(*args, **kwargs)


def create_http_session(user_agent: str) -> requests.Session:
    """Create a requests Session configured with the OS trusted certificate store."""
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": user_agent,
            "Accept-Language": "en-US,en;q=0.9,de;q=0.8,fr;q=0.8,pl;q=0.8",
        }
    )
    session.mount("https://", _SystemSSLAdapter())
    return session


@dataclass
class PDFExtractionResult:
    """Structured result of extracting text and relevant paragraphs from a PDF."""

    document_name: str
    source_url: Optional[str]
    local_path: str
    extractor_used: str
    page_count: int
    full_text: str
    relevant_paragraphs: List[str]
    is_scanned_or_empty: bool
    extraction_error: Optional[str] = None
    ocr_attempted: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Serialize extraction result to dictionary."""
        return asdict(self)


class PDFExtractor:
    """Downloads and extracts procurement-relevant text from PDF documents."""

    def __init__(
        self,
        raw_dir: Path,
        user_agent: str = "EuropeanMilitaryProcurementTracker/1.0",
        timeout: int = 30,
        ocr_callback: Optional[Callable[[Path], str]] = None,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.raw_dir = Path(raw_dir)
        self.pdf_dir = self.raw_dir / "pdfs"
        self.text_dir = self.raw_dir / "pdf_texts"
        self.pdf_dir.mkdir(parents=True, exist_ok=True)
        self.text_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.ocr_callback = ocr_callback
        self.session = session or create_http_session(user_agent)

    def download_pdf(self, url: str, filename: Optional[str] = None) -> Optional[Path]:
        """Download a PDF file to data/raw/pdfs/ with error handling."""
        if not filename:
            parsed = urlparse(url)
            candidate = Path(parsed.path).name or "document.pdf"
            filename = re.sub(r"[^A-Za-z0-9._-]", "_", candidate)
            if not filename.lower().endswith(".pdf"):
                filename += ".pdf"

        dest = self.pdf_dir / filename
        if dest.exists() and dest.stat().st_size > 1000:
            logger.info("Using cached PDF at %s (%d bytes)", dest, dest.stat().st_size)
            return dest
        try:
            response = self.session.get(url, timeout=(10, max(self.timeout, 90)), stream=False)
            response.raise_for_status()
            content_type = response.headers.get("Content-Type", "").lower()
            content = response.content
            if not content.startswith(b"%PDF") and "pdf" not in content_type:
                logger.warning("URL %s did not return a valid PDF payload (%s)", url, content_type)
                return None
            dest.write_bytes(content)
            logger.info("Downloaded PDF (%d bytes) to %s", len(content), dest)
            return dest
        except requests.RequestException as exc:
            logger.error("Failed to download PDF from %s: %s", url, exc)
            return None

    def extract_text_from_file(
        self,
        pdf_path: Path,
        source_url: Optional[str] = None,
        save_raw: bool = True,
    ) -> PDFExtractionResult:
        """Extract text from a local PDF using PyMuPDF or pdfplumber with fallback."""
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            msg = f"PDF file not found: {pdf_path}"
            logger.error(msg)
            return PDFExtractionResult(
                document_name=pdf_path.name,
                source_url=source_url,
                local_path=str(pdf_path),
                extractor_used="none",
                page_count=0,
                full_text="",
                relevant_paragraphs=[],
                is_scanned_or_empty=True,
                extraction_error=msg,
            )

        pages_text: List[str] = []
        page_count = 0
        extractor_used = "none"
        error_msg: Optional[str] = None

        # Primary: PyMuPDF (fast C-based extraction for multi-page reports); Secondary: pdfplumber
        if fitz is not None:
            try:
                with fitz.open(pdf_path) as doc:
                    page_count = len(doc)
                    for page in doc:
                        pages_text.append(page.get_text("text") or "")
                extractor_used = "pymupdf"
            except Exception as exc:
                logger.warning("PyMuPDF failed on %s: %s", pdf_path.name, exc)
                error_msg = str(exc)

        if (not any(t.strip() for t in pages_text)) and pdfplumber is not None:
            try:
                pages_text = []
                with pdfplumber.open(pdf_path) as pdf:
                    page_count = len(pdf.pages)
                    for page in pdf.pages:
                        text = page.extract_text() or ""
                        pages_text.append(text)
                extractor_used = "pdfplumber"
                error_msg = None
            except Exception as exc:
                logger.error("pdfplumber failed on %s: %s", pdf_path.name, exc)
                error_msg = f"{error_msg}; {exc}" if error_msg else str(exc)

        if pdfplumber is None and fitz is None:
            error_msg = "Neither pdfplumber nor PyMuPDF is installed."
            logger.error(error_msg)

        full_text = "\n\n".join(p.strip() for p in pages_text if p and p.strip())
        is_scanned = len(full_text.strip()) < 30
        ocr_attempted = False

        if is_scanned and self.ocr_callback is not None:
            ocr_attempted = True
            try:
                logger.info("Running optional OCR extension on %s", pdf_path.name)
                ocr_text = self.ocr_callback(pdf_path)
                if ocr_text and ocr_text.strip():
                    full_text = ocr_text.strip()
                    is_scanned = False
                    extractor_used = f"{extractor_used}+ocr"
            except Exception as exc:
                logger.error("Optional OCR failed on %s: %s", pdf_path.name, exc)
                error_msg = f"{error_msg}; OCR error: {exc}" if error_msg else f"OCR error: {exc}"
        elif is_scanned and error_msg is None:
            logger.warning(
                "PDF %s appears to be scanned or contains no extractable text (OCR not enabled).",
                pdf_path.name,
            )

        relevant_paragraphs = self.extract_relevant_paragraphs(full_text)
        result = PDFExtractionResult(
            document_name=pdf_path.name,
            source_url=source_url,
            local_path=str(pdf_path),
            extractor_used=extractor_used,
            page_count=page_count,
            full_text=full_text,
            relevant_paragraphs=relevant_paragraphs,
            is_scanned_or_empty=is_scanned,
            extraction_error=error_msg,
            ocr_attempted=ocr_attempted,
        )

        if save_raw:
            self._save_extracted_text(result)

        return result

    def extract_from_url(self, url: str, filename: Optional[str] = None) -> PDFExtractionResult:
        """Download a PDF from URL and extract its text."""
        pdf_path = self.download_pdf(url, filename=filename)
        if pdf_path is None:
            return PDFExtractionResult(
                document_name=filename or urlparse(url).path.rsplit("/", 1)[-1] or "unknown.pdf",
                source_url=url,
                local_path="",
                extractor_used="none",
                page_count=0,
                full_text="",
                relevant_paragraphs=[],
                is_scanned_or_empty=True,
                extraction_error=f"Download failed for URL: {url}",
            )
        return self.extract_text_from_file(pdf_path, source_url=url, save_raw=True)

    @staticmethod
    def extract_relevant_paragraphs(text: str, min_length: int = 40) -> List[str]:
        """Identify paragraphs likely containing military procurement details."""
        if not text:
            return []
        raw_paragraphs = re.split(r"\n\s*\n+", text)
        relevant: List[str] = []
        for para in raw_paragraphs:
            cleaned = re.sub(r"\s+", " ", para).strip()
            if len(cleaned) < min_length:
                continue
            lower = cleaned.lower()
            if any(kw in lower for kw in PROCUREMENT_KEYWORDS):
                relevant.append(cleaned)
        return relevant

    def _save_extracted_text(self, result: PDFExtractionResult) -> None:
        """Persist extracted PDF text and metadata into data/raw/pdf_texts/."""
        stem = Path(result.document_name).stem
        out_json = self.text_dir / f"{stem}.json"
        out_txt = self.text_dir / f"{stem}.txt"
        out_json.write_text(json.dumps(result.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        out_txt.write_text(result.full_text, encoding="utf-8")
        logger.debug("Saved extracted PDF text to %s", out_json)
