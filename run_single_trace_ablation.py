#!/usr/bin/env python3
"""
run_single_trace_ablation.py — Run ablation for a single target trace.
"""
import json
import os
from report_runner import generate_report

TRACE_NAME = "trace_8"  # IOR benchmark
DB_PATH = f"sqlite:///real_app_dbs/{TRACE_NAME}.db"
OUTLINE = "outlines/outline.md"

def run():
    for validate in [True, False]:
        condition = "with_validation" if validate else "without_validation"
        output_dir = f"experiments/ablation/results/{condition}"
        os.makedirs(output_dir, exist_ok=True)
        output_path = f"{output_dir}/{TRACE_NAME}.json"
        
        print(f"\n--- Running {TRACE_NAME} (validate={validate}) ---")
        
        # Pull model info from .env/env vars
        model_backend = os.getenv("MODEL_BACKEND", "gemini")
        if model_backend == "gemini":
            model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash-lite-preview-02-05")
        else:
            model_name = os.getenv("MODEL_NAME", "gpt-4o")
        
        result = generate_report(
            outline_path=OUTLINE,
            db_path=DB_PATH,
            model_backend=model_backend,
            model_name=model_name,
            validate=validate
        )
        
        with open(output_path, "w") as f:
            json.dump(result, f, indent=2, default=str)
        
        print(f"Completed {TRACE_NAME} ({condition}). Saved to {output_path}")

if __name__ == "__main__":
    run()
