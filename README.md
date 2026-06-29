# Medulla

Medulla is an automated HPC I/O performance diagnosis framework that analyzes Darshan logs and generates structured diagnostic reports using large language models (LLMs). It combines LLM-based reasoning with SQL-based verification to identify common I/O performance issues in parallel applications, including:

- Small I/O operations
- Misaligned accesses
- Missing collective I/O
- Load imbalance
- Other application-level I/O inefficiencies

Unlike conventional LLM-based analysis pipelines, Medulla verifies every database query produced by the model. SQL queries are executed against the underlying database, and the returned results are compared with the values claimed by the model. Any inconsistencies trigger an automatic correction cycle, ensuring that the generated report is grounded in the underlying data.

---

# Features

- LLM-assisted I/O diagnosis for Darshan traces
- Automatic verification of all model-generated SQL queries and outputs
- Support for multiple LLM providers
  - Google Gemini
  - OpenAI GPT models
- Outline-driven report generation using Markdown specifications
- Hierarchical report synthesis
- Support for both SQLite and PostgreSQL databases
- Built-in TraceBench evaluation framework
- Batch evaluation and issue-level performance metrics

---

# Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

# Configuration

Copy the example environment file:

```bash
cp example.env .env
```

Configure the following environment variables.

| Variable | Description |
|----------|-------------|
| `GOOGLE_API_KEY` | Google AI API key |
| `GEMINI_MODEL` | Gemini model name (e.g. `gemini-2.5-flash`) |
| `OPENAI_API_KEY` | OpenAI API key |
| `MODEL_BACKEND` | `gemini` or `openai` |
| `MODEL_NAME` | OpenAI model name (e.g. `gpt-4o`, `gpt-4o-mini`) |
| `DB_PATH` | SQLAlchemy database URL |
| `MD_FILE` | Path to the Markdown outline used to generate the report |

Example SQLite database:

```text
sqlite:///real_app_dbs/trace_7.db
```

Example PostgreSQL database:

```text
postgresql://user:password@host/database
```

---

# Running Medulla

Generate a report using:

```bash
python parse.py
```

The workflow consists of the following steps:

1. Parse the Markdown outline into a hierarchical report tree.
2. Traverse each leaf section.
3. Query the database using an LLM.
4. Validate every SQL query and its returned results.
5. Automatically regenerate sections when inconsistencies are detected.
6. Aggregate findings into a complete report.
7. Save the report as a timestamped pickle file.

Example output:

```text
dump_2026_06_29_14_32.pkl
```

---

# Repository Structure

```text
medulla/
├── chat.py                  # LLM interaction loop and SQL validation
├── nerves.py                # SQL execution and schema retrieval tools
├── parse.py                 # Main entry point
├── prompts.py               # Prompt templates
├── descriptions.py          # Database schema descriptions
├── markdown_to_tree.py      # Markdown outline parser
├── postparse.py             # Outline post-processing
├── report_runner.py         # Programmatic report generation
│
├── outlines/                # Report outline specifications
├── real_app_dbs/            # Pre-ingested SQLite databases
├── datasource-descriptions/ # Darshan table descriptions
├── ingestion/               # Database ingestion pipeline
├── eval/                    # Evaluation framework
├── experiments/             # Experimental scripts
│
├── example.env
├── requirements.txt
└── README.md
```

---

# Report Generation

Report structures are defined using Markdown outline files located in the `outlines/` directory.

Each heading represents a report section. Medulla recursively traverses the outline, generates analyses for leaf nodes, and aggregates them into higher-level summaries to produce the final report.

This design allows report layouts to be customized without modifying the underlying implementation.

---

# Databases

The `real_app_dbs/` directory contains pre-ingested SQLite databases corresponding to traces from the TraceBench benchmark.

Each database stores Darshan log data in relational tables, including:

- `header`
- `posix`
- `mpiio`
- `stdio`
- `lustre`

These databases are ready to use without requiring any ingestion step.

For custom traces, the ingestion pipeline in `ingestion/` can be used to populate a PostgreSQL database.

---

# Evaluation

The evaluation framework is located in the `eval/` directory.

It supports:

- Running Medulla across the TraceBench benchmark
- Computing Precision, Recall, and F1 scores
- Comparing predictions against ground-truth annotations
- Issue-wise performance analysis

Key scripts include:

```text
eval/
├── tracebench_runner.py
└── scorer.py
```

---

# Experiments

The `experiments/` directory contains scripts for evaluating different configurations of Medulla, including:

- Multiple LLM backends
- Ablation studies
- Issue-wise analysis
- Performance comparisons
