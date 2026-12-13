"""Integration and unit tests for PDF extraction, AI fallback, and demo pipeline."""

from __future__ import annotations

from pathlib import Path

from src.ai_extractor import LLMAssistedExtractor, RuleBasedProcurementExtractor
from src.pdf_extractor import PDFExtractor
from src.pipeline import ProcurementPipeline


def test_rule_based_and_llm_fallback_extractor(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    extractor = LLMAssistedExtractor()
    assert extractor.llm_available is False

    sample_text = (
        "Procurement of IRIS-T SLM Air Defense Radar Systems\n"
        "Awarded to: Diehl Defence GmbH. Contract value: 145 million EUR. "
        "Published on 2025-02-14."
    )
    record = extractor.extract(
        text=sample_text,
        country="Germany",
        source_name="BMVg",
        source_url="https://www.bmvg.de/example",
        source_document="report.pdf",
        record_id="TEST-001",
    )

    assert record["record_id"] == "TEST-001"
    assert record["country"] == "Germany"
    assert record["equipment_category"] == "Defense Electronics & C4ISR"
    assert record["contract_value"] == 145000000.0
    assert record["currency"] == "EUR"
    assert record["announcement_date"] == "2025-02-14"
    assert record["verification_status"] == "needs_manual_verification"
    assert record["source_url"] == "https://www.bmvg.de/example"


def test_rule_based_ignores_estimated_values() -> None:
    extractor = RuleBasedProcurementExtractor()
    record = extractor.extract(
        text="Estimated contract value: 50 million EUR for military trucks.",
        country="Poland",
        source_name="EU TED",
        source_url="https://ted.europa.eu/en/notice/-/detail/1",
    )
    assert record["contract_value"] is None


def test_pdf_extractor_handles_missing_and_valid_pdf(tmp_path: Path) -> None:
    pdf_extractor = PDFExtractor(raw_dir=tmp_path)

    # 1. Missing PDF handled gracefully
    missing_res = pdf_extractor.extract_text_from_file(tmp_path / "does_not_exist.pdf")
    assert missing_res.is_scanned_or_empty is True
    assert missing_res.extraction_error is not None

    # 2. Generate a tiny valid PDF using PyMuPDF and verify extraction
    import pymupdf as fitz

    sample_pdf = tmp_path / "sample_procurement.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "Bundeswehr Defence Procurement Report\n\n"
        "The acquisition of 155mm artillery ammunition and Leopard 2A8 armored vehicles "
        "was approved for delivery to the German Armed Forces in 2025.",
    )
    doc.save(sample_pdf)
    doc.close()

    res = pdf_extractor.extract_text_from_file(sample_pdf, source_url="https://www.bmvg.de/sample.pdf")
    assert res.is_scanned_or_empty is False
    assert res.page_count == 1
    assert "Bundeswehr" in res.full_text
    assert len(res.relevant_paragraphs) >= 1
    assert (tmp_path / "pdf_texts" / "sample_procurement.json").exists()


def test_demo_pipeline_end_to_end() -> None:
    project_root = Path(__file__).resolve().parent.parent
    pipeline = ProcurementPipeline(project_root=project_root)
    summary = pipeline.run(demo_mode=True)

    assert summary["demo_mode"] is True
    assert summary["final_records_count"] == 4
    for path_str in summary["outputs"].values():
        assert Path(path_str).exists()
