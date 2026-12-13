"""Main CLI entry point for the European Military Procurement Data Extraction Pipeline."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from dotenv import load_dotenv

from src.pipeline import ProcurementPipeline


def configure_logging(log_dir: Path, verbose: bool = False) -> None:
    """Configure structured file and console logging."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "pipeline.log"
    level = logging.DEBUG if verbose else logging.INFO

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="European Military Procurement Data Extraction Pipeline"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run offline in demo mode using clearly labelled illustrative sample records.",
    )
    parser.add_argument(
        "--country",
        type=str,
        default=None,
        help="Optional country filter (e.g., Germany, France, Poland).",
    )
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="Enable optional LLM-assisted extraction (requires OPENAI_API_KEY env var).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the procurement extraction pipeline."""
    load_dotenv()
    project_root = Path(__file__).resolve().parent
    args = parse_args()
    configure_logging(project_root / "logs", verbose=args.verbose)

    logger = logging.getLogger(__name__)
    pipeline = ProcurementPipeline(project_root=project_root, use_llm=args.use_llm)
    summary = pipeline.run(demo_mode=args.demo, country_filter=args.country)

    logger.info("Execution summary:\n%s", json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
