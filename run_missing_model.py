import yaml
import subprocess
import os
import time
import re
from datetime import datetime

# Fixed model for gte-small
MODELS = [
    {"name": "gte-small-fixed", "id": "thenlper/gte-small", "dim": 384},
]

CONFIG_PATH = os.path.join("config", "params.yaml")
BACKUP_PATH = os.path.join("config", "params.yaml.bak")
LOG_PATH = os.path.join("logs", "pipeline.log")

def backup_config():
    if not os.path.exists(BACKUP_PATH):
        with open(CONFIG_PATH, 'r') as f:
            config = f.read()
        with open(BACKUP_PATH, 'w') as f:
            f.write(config)

def restore_config():
    if os.path.exists(BACKUP_PATH):
        with open(BACKUP_PATH, 'r') as f:
            config = f.read()
        with open(CONFIG_PATH, 'w') as f:
            f.write(config)
        os.remove(BACKUP_PATH)

def update_config(model):
    with open(BACKUP_PATH, 'r') as f:
        config = yaml.safe_load(f)
    
    config['base']['project'] = "CHECK_EMBEDDING"
    config['embedding']['model_name'] = model['id']
    config['vector_store']['collection_name'] = f"physics_{model['name'].replace('-', '_')}"
    config['vector_store']['vector_size'] = model['dim']
    config['vector_store']['path'] = f"qdrant_benchmark_{model['name'].replace('-', '_')}"
    
    with open(CONFIG_PATH, 'w') as f:
        yaml.dump(config, f)
    
    print(f"Updated config for {model['name']}")

def get_last_score():
    if not os.path.exists(LOG_PATH): return 0.0
    try:
        with open(LOG_PATH, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        matches = re.findall(r"Pipeline Evaluation Score: ([\d\.]+)", content)
        return float(matches[-1]) if matches else 0.0
    except Exception:
        return 0.0

def main():
    print("Running Fix for GTE-Small...")
    backup_config()
    
    try:
        for model in MODELS:
            update_config(model)
            start_time = time.time()
            
            env = os.environ.copy()
            env["PIPELINE_RUN_NAME"] = f"Run_{model['name']}"
            
            subprocess.run([".\\.venv\\Scripts\\python.exe", "main_pipeline.py"], check=True, env=env)
            
            duration = time.time() - start_time
            score = get_last_score()
            print(f"\nRESULT: {model['name']} | Score: {score:.4f} | Time: {duration:.2f}s")
            
    except Exception as e:
        print(f"Error: {e}")
    finally:
        restore_config()

if __name__ == "__main__":
    main()
