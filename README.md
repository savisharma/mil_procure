# European Military Procurement Data Extraction Pipeline

An automated pipeline designed to collect, parse, validate, and standardize European defense and military procurement records from heterogeneous sources (APIs, webpage HTML, and PDFs).

## Project Architecture

The pipeline is organized into modular components that process data sequentially:

1. **Configuration (`config/sources.json`)**: Configures details (URLs, country mappings, extraction types) for each raw collection target.
2. **Scraper Orchestrator (`src/scraper.py`)**: Fetches data dynamically from Web APIs and raw HTML directories.
3. **PDF Document Extractor (`src/pdf_extractor.py`)**: Directs rule-based text parsing and processing on PDF reports (e.g., German MoD Armaments Reports).
4. **Source Manager (`src/source_manager.py`)**: Validates active sources and compiles the metadata inventory catalog.
5. **Data Processor (`src/data_processor.py`)**: Normalizes key metadata columns, processes date representations, cleans HTML tags, and formats financial parameters.
6. **Validator (`src/validator.py`)**: Checks records against schema rules, flags entries needing manual verification (e.g. unverified contract values), and handles duplicate resolution.
7. **Pipeline Orchestrator (`src/pipeline.py`)**: Oversees the end-to-end flow from initial ingestion to final standardized exports.

## Setup and Installation

To install the necessary dependencies, execute:
```bash
pip install -r requirements.txt
```

## Manual Source Configuration

All ingestion sources are configured dynamically in the `config/sources.json` file. You can manually adjust sources by modifying the attributes of individual items in the configuration array:

* `enabled` (boolean): Set to `true` to query the source, or `false` to ignore it.
* `url` (string): The resource path or API endpoint utilized during collection.
* `type` (string): Specifies the driver to use (`api`, `html`, or `pdf`).

## Running the Pipeline

Execute the main entry script to run the full pipeline:
```bash
python main.py
```

Outputs (including processed CSV datasets, validation reports, and inventory summaries) are exported to the `data/exports/` and `data/processed/` directories.
