#!/usr/bin/env python3
"""
run_ollama_ablation.py — Run ablation across all traces using local Ollama (llama3.2).
"""
import json
import os
from report_runner import generate_report
from dotenv import load_dotenv

load_dotenv()

OUTLINE = "outlines/outline.md"
MODEL_NAME = "gemma4:31b-cloud"

def run():
    # Find all .db files in both directories
    trace_dirs = ["real_app_dbs", "temp_dbs"]
    db_configs = []
    for d in trace_dirs:
        if os.path.exists(d):
            for f in os.listdir(d):
                if f.endswith(".db"):
                    trace_name = f.replace(".db", "")
                    db_path = f"sqlite:///{os.path.join(d, f)}"
                    db_configs.append((trace_name, db_path))
    
    db_configs.sort()

    for trace_name, db_path in db_configs:
        for validate in [True, False]:
            condition = "with_validation" if validate else "without_validation"
            output_dir = f"experiments/ablation/results/ollama_{MODEL_NAME}/{condition}"
            os.makedirs(output_dir, exist_ok=True)
            output_path = f"{output_dir}/{trace_name}.json"
        
            if os.path.exists(output_path):
                print(f"Skipping {MODEL_NAME} on {trace_name} ({condition}) - already exists.")
                continue

            print(f"\n--- Running Ollama:{MODEL_NAME} on {trace_name} ({condition}) ---")
            
            try:
                result = generate_report(
                    outline_path=OUTLINE,
                    db_path=db_path,
                    model_backend="ollama",
                    model_name=MODEL_NAME,
                    validate=validate
                )
                
                with open(output_path, "w") as f:
                    json.dump(result, f, indent=2, default=str)
                
                print(f"Completed {MODEL_NAME} on {trace_name} ({condition}). Saved to {output_path}")
            except Exception as e:
                print(f"Failed to run {MODEL_NAME} on {trace_name} ({condition}): {e}")

if __name__ == "__main__":
    run()
