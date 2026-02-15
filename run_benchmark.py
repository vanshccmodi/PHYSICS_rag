import yaml
import subprocess
import os
import time
import re
from datetime import datetime

# Define the models to benchmark
MODELS = [
    {"name": "gte-large", "id": "Alibaba-NLP/gte-large-en-v1.5", "dim": 1024},
    {"name": "gte-small", "id": "Alibaba-NLP/gte-small-en-v1.5", "dim": 384},
    {"name": "gte-base", "id": "Alibaba-NLP/gte-base-en-v1.5", "dim": 768},
    {"name": "e5-small-v2", "id": "intfloat/e5-small-v2", "dim": 384},
    {"name": "e5-base-v2", "id": "intfloat/e5-base-v2", "dim": 768},
    {"name": "e5-large-v2", "id": "intfloat/e5-large-v2", "dim": 1024},
    {"name": "nomic-embed-v1.5", "id": "nomic-ai/nomic-embed-text-v1.5", "dim": 768},
    {"name": "bge-small-en-v1.5", "id": "BAAI/bge-small-en-v1.5", "dim": 384},
    {"name": "bge-base-en-v1.5", "id": "BAAI/bge-base-en-v1.5", "dim": 768},
    {"name": "bge-large-en-v1.5", "id": "BAAI/bge-large-en-v1.5", "dim": 1024},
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
        print("Restored original config.")

def update_config(model):
    with open(BACKUP_PATH, 'r') as f:
        config = yaml.safe_load(f)
    
    # Update Fields
    config['base']['project'] = "CHECK_EMBEDDING"
    config['embedding']['model_name'] = model['id']
    config['vector_store']['collection_name'] = f"physics_{model['name'].replace('-', '_')}"
    config['vector_store']['vector_size'] = model['dim']
    # Use distinctive project paths to avoid locking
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
    except Exception as e:
        print(f"Error reading log: {e}")
        return 0.0

def main():
    print("Starting Benchmark...")
    
    # Clear log file to ensure clean reading
    if os.path.exists(LOG_PATH):
        try:
            os.remove(LOG_PATH)
        except Exception as e:
            print(f"Warning: Could not remove log file: {e}")

    backup_config()
    results = []
    
    try:
        print(f"{'Model':<20} | {'Score':<10} | {'Time (s)':<10}")
        print("-" * 50)
        
        for model in MODELS:
            update_config(model)
            
            start_time = time.time()
            
            # Set specific run name via environment variable
            env = os.environ.copy()
            env["PIPELINE_RUN_NAME"] = f"Run_{model['name']}"
            
            # Run pipeline
            try:
                subprocess.run([".\\.venv\\Scripts\\python.exe", "main_pipeline.py"], 
                             check=True, 
                             capture_output=False, # Let it stream to console
                             env=env)
                
                duration = time.time() - start_time
                score = get_last_score()
                
                print(f"{model['name']:<20} | {score:<10.4f} | {duration:<10.2f}")
                results.append({"model": model['name'], "score": score, "time": duration})
                
            except subprocess.CalledProcessError as e:
                print(f"{model['name']:<20} | {'FAILED':<10} | {'-':<10}")
            
            time.sleep(2) # Cooldown
            
        print("\nBenchmark Complete!")
        print("\nFinal Results Table:")
        print(f"{'Model':<20} | {'Score':<10} | {'Time (s)':<10}")
        print("-" * 50)
        for r in results:
            print(f"{r['model']:<20} | {r['score']:<10.4f} | {r['time']:<10.2f}")
            
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        restore_config()

if __name__ == "__main__":
    main()
