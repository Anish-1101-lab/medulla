# Medulla

**Medulla** is an automated HPC I/O performance diagnosis system that uses Large Language Models (LLMs) and Darshan logs to generate structured diagnostic reports. It is designed to identify common I/O inefficiencies in parallel applications — such as small transfers, misaligned access, lack of collective I/O, and load imbalance — by combining LLM reasoning with validated SQL queries over ingested log data.

Medulla is being prepared for submission to **ICPP 2026**.

## Key Features

- **LLM-driven analysis** with a query-output-conclusion validation loop (the core contribution). The system re-runs every SQL query the LLM claims to have executed and compares the actual output against the LLM's claimed output, forcing corrections when they diverge.
- **Multi-model support**: works with Google Gemini and OpenAI GPT models (`gpt-4o`, `gpt-4o-mini`, etc.).
- **Outline-driven reports**: report structure is specified via Markdown outline files (see `outlines/`), which are parsed into a tree and traversed to generate section-by-section analysis.
- **TraceBench evaluation**: a full evaluation harness for running Medulla across the 35-trace TraceBench benchmark dataset and computing precision/recall/F1.

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment variables

Copy `example.env` to `.env` and fill in the values:

```bash
cp example.env .env
```

The `.env` file should contain:

| Variable | Description |
|---|---|
| `GOOGLE_API_KEY` | Your Google AI API key (for Gemini models) |
| `GEMINI_MODEL` | Gemini model name, e.g. `gemini-2.5-flash` |
| `OPENAI_API_KEY` | Your OpenAI API key (for GPT models) |
| `MODEL_BACKEND` | `gemini` (default) or `openai` |
| `MODEL_NAME` | OpenAI model name, e.g. `gpt-4o`, `gpt-4o-mini` |
| `DB_PATH` | SQLAlchemy database URL. For SQLite: `sqlite:///real_app_dbs/trace_7.db`. For PostgreSQL: `postgresql://user:pass@host/db` |
| `MD_FILE` | Path to the Markdown outline file, e.g. `outlines/outline.md` |

### 3. Run a report

```bash
python parse.py
```

This will:
1. Parse the outline specified in `MD_FILE` into a tree structure.
2. For each leaf section, spin up an LLM chat session that queries the database and produces validated observations.
3. Aggregate conclusions up the tree into a full report.
4. Save the report as a timestamped pickle file (`dump_<timestamp>.pkl`).

## Directory Structure

```
medulla/
├── chat.py                  # Core Chat class: LLM loop, JSON validation, fact checking
├── nerves.py                # Agent tools: sql_query() and get_schema()
├── parse.py                 # Main entry point: tree traversal and report generation
├── prompts.py               # System prompt templates (do not modify)
├── descriptions.py          # get_schema() tool implementation and table descriptions
├── markdown_to_tree.py      # Parses Markdown outlines into anytree structures
├── postparse.py             # Post-processing of the outline tree (section numbering, etc.)
├── report_runner.py         # Programmatic report generation for evaluation
├── real_app_dbs/            # Pre-ingested SQLite databases (one per TraceBench real-app trace)
├── outlines/                # Markdown outline files used as report specifications
├── datasource-descriptions/ # Column-level descriptions for Darshan log tables
├── eval/                    # TraceBench evaluation: runner, scorer, ground truth
├── experiments/             # ICPP experiment scripts (multi-LLM, ablation, issue breakdown)
├── ingestion/               # Darshan log ingestion for PostgreSQL
├── example.env              # Template for the .env configuration file
└── requirements.txt         # Python dependencies
```

## `real_app_dbs/`

This directory contains pre-ingested SQLite databases for the real application traces from the TraceBench benchmark dataset. Each file (`trace_1.db`, `trace_2.db`, ...) contains Darshan log data parsed into relational tables (`header`, `posix`, `mpiio`, `stdio`, `lustre`) that Medulla queries during analysis. These databases are ready to use — no ingestion step is needed for SQLite.

## Evaluation

See `eval/tracebench_runner.py` for running Medulla on the full TraceBench benchmark, and `eval/scorer.py` for computing metrics against ground truth labels.

## Citation

If you use Medulla in your research, please cite the ICPP 2026 paper (forthcoming).
