#!/usr/bin/env python3
"""
run_hf_ablation.py — Run ablation across several Hugging Face models using all available traces.
"""
import json
import os
from report_runner import generate_report
from dotenv import load_dotenv

load_dotenv()

OUTLINE = "outlines/outline.md"

HF_MODELS = [
    "meta-llama/Meta-Llama-3-8B-Instruct",
    "meta-llama/Meta-Llama-3-70B-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.3",
    "google/gemma-2-2b-it",
    "google/gemma-3-12b-it"
]

def run():
    if not os.getenv("HF_TOKEN"):
        print("Error: HF_TOKEN not found in environment. Please add it to your .env file.")
        return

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

    for model in HF_MODELS:
        model_slug = model.split("/")[-1].lower().replace("-", "_")
        
        for trace_name, db_path in db_configs:
            for validate in [True, False]:
                condition = "with_validation" if validate else "without_validation"
                output_dir = f"experiments/ablation/results/{model_slug}/{condition}"
                os.makedirs(output_dir, exist_ok=True)
                output_path = f"{output_dir}/{trace_name}.json"
            
                if os.path.exists(output_path):
                    print(f"Skipping {model} on {trace_name} ({condition}) - already exists.")
                    continue

                print(f"\n--- Running {model} on {trace_name} ({condition}) ---")
                
                try:
                    result = generate_report(
                        outline_path=OUTLINE,
                        db_path=db_path,
                        model_backend="huggingface",
                        model_name=model,
                        validate=validate
                    )
                    
                    with open(output_path, "w") as f:
                        json.dump(result, f, indent=2, default=str)
                    
                    print(f"Completed {model} on {trace_name} ({condition}). Saved to {output_path}")
                except Exception as e:
                    print(f"Failed to run {model} on {trace_name} ({condition}): {e}")

if __name__ == "__main__":
    run()
