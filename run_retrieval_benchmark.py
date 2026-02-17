import yaml
import os
import time
import logging
from src.evaluate import evaluate_pipeline
from src.common import get_logger

# Define 10+ Combinations
COMBOS = [
    # Baselines
    {"name": "Dense (Baseline)", "retrieval": {"strategy": "dense"}},
    {"name": "BM25 (Sparse)", "retrieval": {"strategy": "bm25"}},
    {"name": "Hybrid (RRF)", "retrieval": {"strategy": "hybrid"}},
    
    # Dense + MS-MARCO (Fast Reranker)
    {"name": "Dense + MS-MARCO (k=10)", "retrieval": {"strategy": "dense", "reranker": "cross-encoder/ms-marco-MiniLM-L-6-v2", "initial_k": 10}},
    {"name": "Dense + MS-MARCO (k=20)", "retrieval": {"strategy": "dense", "reranker": "cross-encoder/ms-marco-MiniLM-L-6-v2", "initial_k": 20}},
    {"name": "Dense + MS-MARCO (k=50)", "retrieval": {"strategy": "dense", "reranker": "cross-encoder/ms-marco-MiniLM-L-6-v2", "initial_k": 50}},
    
    # Dense + BGE-Base (Quality Reranker)
    {"name": "Dense + BGE-Base (k=10)", "retrieval": {"strategy": "dense", "reranker": "BAAI/bge-reranker-base", "initial_k": 10}},
    {"name": "Dense + BGE-Base (k=20)", "retrieval": {"strategy": "dense", "reranker": "BAAI/bge-reranker-base", "initial_k": 20}},
    {"name": "Dense + BGE-Base (k=50)", "retrieval": {"strategy": "dense", "reranker": "BAAI/bge-reranker-base", "initial_k": 50}},

    # Hybrid + MS-MARCO
    {"name": "Hybrid + MS-MARCO (k=20)", "retrieval": {"strategy": "hybrid", "reranker": "cross-encoder/ms-marco-MiniLM-L-6-v2", "initial_k": 20}},
    
    # Hybrid + BGE-Base
    {"name": "Hybrid + BGE-Base (k=20)", "retrieval": {"strategy": "hybrid", "reranker": "BAAI/bge-reranker-base", "initial_k": 20}},
]

CONFIG_PATH = os.path.join("config", "params.yaml")
BACKUP_PATH = os.path.join("config", "params.yaml.bak")
logger = get_logger("BENCHMARK")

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

import mlflow

def run_combo(combo):
    # 1. Update Config
    with open(CONFIG_PATH, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set Experiment Name
    config['base']['project'] = "CHECK_RETRIEVAL_STRATEGY"
    mlflow.set_experiment("CHECK_RETRIEVAL_STRATEGY")
    
    # Inject Retrieval Settings
    config['retrieval'] = combo['retrieval']
    
    # 2. Run Evaluation in separate MLflow Run
    run_name = combo['name'].replace(" ", "_")
    logger.info(f"--- Running Combo: {combo['name']} ---")
    
    with mlflow.start_run(run_name=run_name):
        # Log Params
        mlflow.log_params(combo['retrieval'])
        
        try:
            score = evaluate_pipeline(config)
            return score
        except Exception as e:
            logger.error(f"Failed to run combo {combo['name']}: {e}")
            return 0.0

def main():
    # Setup MLflow/DAGsHub URI
    try:
        from src.common import setup_mlflow
        setup_mlflow()
    except Exception as e:
        print(f"Failed to setup remote MLflow logging: {e}")
        print("Falling back to local logging.")
    
    print("Starting Retrieval Strategy Benchmark (11 Combinations)...")
    backup_config()
    results = []
    
    try:
        for combo in COMBOS:
            start_t = time.time()
            score = run_combo(combo)
            duration = time.time() - start_t
            
            results.append({
                "name": combo["name"],
                "score": score,
                "time": duration
            })
            print(f"Result: {combo['name']} | Score: {score:.4f} | Time: {duration:.2f}s")
            
        print("\n\n🏆 RETRIEVAL STRATEGY CHAMPIONSHIP 🏆")
        print(f"{'Strategy':<30} | {'Score':<10} | {'Time (s)':<10}")
        print("-" * 60)
        for r in sorted(results, key=lambda x: x['score'], reverse=True):
             print(f"{r['name']:<30} | {r['score']:<10.4f} | {r['time']:<10.2f}")

    except Exception as e:
        print(f"Error: {e}")
    finally:
        restore_config()

if __name__ == "__main__":
    main()
