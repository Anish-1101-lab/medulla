#!/usr/bin/env python3
"""
ingestion/ingest.py — Parse Darshan .darshan log files and ingest into PostgreSQL.

Uses PyDarshan to parse logs and inserts into the schema defined in schema.sql.
Supports multiprocessing for parallel parsing.

Usage:
    python ingestion/ingest.py \\
        --log-dir /path/to/darshan/logs \\
        --db-url postgresql://user:pass@host/dbname \\
        [--workers 4]
"""
import argparse
import json
import logging
import os
import sys
from multiprocessing import Pool, cpu_count

from sqlalchemy import create_engine, text

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_existing_log_paths(engine):
    """Get set of log paths already ingested."""
    with engine.connect() as conn:
        result = conn.execute(text("SELECT log_path FROM header;"))
        return {row[0] for row in result}


def parse_darshan_log(log_path):
    """
    Parse a single Darshan log file using PyDarshan.

    Returns: dict with header info and record lists, or None on failure.
    """
    try:
        import darshan
        report = darshan.DarshanReport(log_path)
    except Exception as e:
        logger.error(f"Failed to parse {log_path}: {e}")
        return None

    # Extract header
    header_data = {
        "log_path": log_path,
        "job_id": report.metadata.get("jobid"),
        "uid": report.metadata.get("uid"),
        "start_time": report.metadata.get("start_time"),
        "end_time": report.metadata.get("end_time"),
        "runtime": (report.metadata.get("end_time", 0) or 0) - (report.metadata.get("start_time", 0) or 0),
        "nprocs": report.metadata.get("nprocs"),
        "jobname": report.metadata.get("jobname", ""),
        "exe": report.metadata.get("exe", ""),
        "metadata": json.dumps(dict(report.metadata)),
    }

    result = {"header": header_data, "posix": [], "mpiio": [], "stdio": [], "lustre": [], "heatmap": []}

    # Extract records for each module
    for module_name in report.modules:
        try:
            records = report.records[module_name]
        except (KeyError, AttributeError):
            continue

        if module_name == "POSIX":
            if hasattr(records, 'to_df'):
                df = records.to_df()
            else:
                df = records
            for _, row in df.iterrows():
                rec = {col.lower(): _safe_val(row.get(col)) for col in df.columns}
                result["posix"].append(rec)

        elif module_name == "MPI-IO":
            if hasattr(records, 'to_df'):
                df = records.to_df()
            else:
                df = records
            for _, row in df.iterrows():
                rec = {col.lower(): _safe_val(row.get(col)) for col in df.columns}
                result["mpiio"].append(rec)

        elif module_name == "STDIO":
            if hasattr(records, 'to_df'):
                df = records.to_df()
            else:
                df = records
            for _, row in df.iterrows():
                rec = {col.lower(): _safe_val(row.get(col)) for col in df.columns}
                result["stdio"].append(rec)

        elif module_name == "LUSTRE":
            if hasattr(records, 'to_df'):
                df = records.to_df()
            else:
                df = records
            for _, row in df.iterrows():
                rec = {col.lower(): _safe_val(row.get(col)) for col in df.columns}
                result["lustre"].append(rec)

    return result


def _safe_val(v):
    """Convert numpy/pandas types to Python-native types."""
    if v is None:
        return None
    try:
        import numpy as np
        if isinstance(v, (np.integer,)):
            return int(v)
        elif isinstance(v, (np.floating,)):
            return float(v)
        elif isinstance(v, np.ndarray):
            return v.tolist()
    except ImportError:
        pass
    return v


def ingest_parsed_log(engine, parsed):
    """Insert a parsed log's data into PostgreSQL."""
    if parsed is None:
        return 0

    header = parsed["header"]
    counts = {"posix": 0, "mpiio": 0, "stdio": 0, "lustre": 0, "heatmap": 0}

    with engine.begin() as conn:
        # Insert header
        result = conn.execute(
            text("""
                INSERT INTO header (log_path, job_id, uid, start_time, end_time, runtime, nprocs, jobname, exe, metadata)
                VALUES (:log_path, :job_id, :uid, :start_time, :end_time, :runtime, :nprocs, :jobname, :exe, :metadata::jsonb)
                RETURNING id;
            """),
            header
        )
        header_id = result.fetchone()[0]

        # Insert POSIX records
        for rec in parsed.get("posix", []):
            rec["header_id"] = header_id
            cols = ", ".join(rec.keys())
            vals = ", ".join(f":{k}" for k in rec.keys())
            conn.execute(text(f"INSERT INTO posix_records ({cols}) VALUES ({vals});"), rec)
            counts["posix"] += 1

        # Insert MPIIO records
        for rec in parsed.get("mpiio", []):
            rec["header_id"] = header_id
            cols = ", ".join(rec.keys())
            vals = ", ".join(f":{k}" for k in rec.keys())
            conn.execute(text(f"INSERT INTO mpiio_records ({cols}) VALUES ({vals});"), rec)
            counts["mpiio"] += 1

        # Insert STDIO records
        for rec in parsed.get("stdio", []):
            rec["header_id"] = header_id
            cols = ", ".join(rec.keys())
            vals = ", ".join(f":{k}" for k in rec.keys())
            conn.execute(text(f"INSERT INTO stdio_records ({cols}) VALUES ({vals});"), rec)
            counts["stdio"] += 1

        # Insert Lustre records
        for rec in parsed.get("lustre", []):
            rec["header_id"] = header_id
            cols = ", ".join(rec.keys())
            vals = ", ".join(f":{k}" for k in rec.keys())
            conn.execute(text(f"INSERT INTO lustre_records ({cols}) VALUES ({vals});"), rec)
            counts["lustre"] += 1

    return counts


def main():
    parser = argparse.ArgumentParser(
        description="Ingest Darshan log files into PostgreSQL."
    )
    parser.add_argument(
        "--log-dir", required=True,
        help="Directory containing .darshan log files."
    )
    parser.add_argument(
        "--db-url", required=True,
        help="PostgreSQL connection URL (e.g. postgresql://user:pass@host/dbname)."
    )
    parser.add_argument(
        "--workers", type=int, default=min(4, cpu_count()),
        help="Number of parallel workers for parsing (default: min(4, cpus))."
    )
    parser.add_argument(
        "--schema-file", default=os.path.join(os.path.dirname(__file__), "schema.sql"),
        help="Path to schema.sql for initial table creation."
    )
    parser.add_argument(
        "--init-schema", action="store_true",
        help="Drop and recreate tables from schema.sql before ingestion."
    )
    args = parser.parse_args()

    engine = create_engine(args.db_url, future=True,
                           connect_args={"options": "-c statement_timeout=30000"})

    # Optionally initialize schema
    if args.init_schema:
        logger.info("Initializing schema from schema.sql...")
        with open(args.schema_file) as f:
            schema_sql = f.read()
        with engine.begin() as conn:
            conn.execute(text(schema_sql))
        logger.info("Schema initialized.")

    # Find all .darshan files
    log_files = []
    for root, dirs, files in os.walk(args.log_dir):
        for f in files:
            if f.endswith(".darshan"):
                log_files.append(os.path.join(root, f))

    if not log_files:
        logger.error(f"No .darshan files found in {args.log_dir}")
        sys.exit(1)

    logger.info(f"Found {len(log_files)} .darshan files.")

    # Skip already-ingested logs
    try:
        existing = get_existing_log_paths(engine)
        log_files = [f for f in log_files if f not in existing]
        logger.info(f"Skipping {len(existing)} already-ingested logs. {len(log_files)} remaining.")
    except Exception:
        logger.info("No existing header table found — will ingest all logs.")

    if not log_files:
        logger.info("All logs already ingested. Nothing to do.")
        return

    # Parse in parallel
    logger.info(f"Parsing {len(log_files)} logs with {args.workers} workers...")
    with Pool(args.workers) as pool:
        parsed_results = pool.map(parse_darshan_log, log_files)

    # Ingest sequentially (DB writes)
    total_counts = {"posix": 0, "mpiio": 0, "stdio": 0, "lustre": 0, "heatmap": 0}
    ingested = 0

    for parsed in parsed_results:
        if parsed is None:
            continue
        try:
            counts = ingest_parsed_log(engine, parsed)
            for k in total_counts:
                total_counts[k] += counts.get(k, 0) if isinstance(counts, dict) else 0
            ingested += 1
        except Exception as e:
            logger.error(f"Failed to ingest {parsed['header']['log_path']}: {e}")

    # Summary
    print("\n" + "=" * 60)
    print("Ingestion Summary")
    print(f"  Logs ingested: {ingested}")
    print(f"  Records inserted per table:")
    for table, count in total_counts.items():
        print(f"    {table}: {count}")
    print("=" * 60)


if __name__ == "__main__":
    main()
