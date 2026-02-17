import time
import mlflow
import json
import numpy as np
from typing import Dict, Any, List
from qdrant_client import QdrantClient
from qdrant_client.http import models
from langchain_huggingface import HuggingFaceEmbeddings
from src.common import get_logger
from src.retrieve import PhysicsRetriever

logger = get_logger("PHYSICS")

def evaluate_pipeline(config: Dict[str, Any]):
    """
    Step 4: Evaluate the RAG pipeline using test queries.
    """
    logger.info("Starting Evaluation Phase...")
    
    # Load test queries
    test_queries = config["evaluation"]["test_queries"]
    top_k = config["evaluation"]["top_k"]
    
    # client = QdrantClient(path=config["vector_store"]["path"])  <-- Removed to avoid lock
    # collection_name = config["vector_store"]["collection_name"] <-- Moved/Removed
    
    embeddings = HuggingFaceEmbeddings(
        model_name=config["embedding"]["model_name"],
        model_kwargs={'device': config["embedding"]["device"], 'trust_remote_code': True}
    )
    
    total_latency = 0
    total_score = 0
    # Initialize Retriever (which handles strategy logic: dense, hybrid, rerank)
    retriever = PhysicsRetriever(config)
    
    # Load Ground Truth
    gt_path = config["ingestion"]["processed_dir"] + "/ground_truth.json"
    ground_truth = []
    try:
        with open(gt_path, 'r') as f:
            ground_truth = json.load(f)
    except FileNotFoundError:
        logger.warning(f"Ground truth file not found at {gt_path}. Skipping detailed metrics.")
    
    # Map Check:
    # We will search for the query in ground_truth list.
    
    total_latency = 0
    total_score = 0
    total_hit_rate = 0
    total_mrr = 0
    results_count = 0
    latencies = []
    
    for query in test_queries:
        if not query.strip(): continue
        
        # Find GT for this query
        gt_item = next((item for item in ground_truth if item["query"] == query), None)
        
        try:
            start_t = time.time()
            results = retriever.retrieve(query, top_k=top_k)
            latency = time.time() - start_t
            
            total_latency += latency
            
            # --- Relevance Assessment ---
            is_hit = False
            reciprocal_rank = 0
            
            if results and gt_item:
                expected_keywords = [k.lower() for k in gt_item.get("expected_keywords", [])]
                
                for rank, res in enumerate(results):
                    # Extract text
                    if isinstance(res, tuple):
                        text = res[0].page_content.lower()
                    else: # ScoredPoint
                        text = res.payload.get('text', '').lower()
                    
                    # Check overlap
                    if any(kw in text for kw in expected_keywords):
                        if not is_hit:
                            reciprocal_rank = 1 / (rank + 1)
                        is_hit = True
                        break # Stop at first hit for Hit Rate? Or check all?
                              # Usually Hit@k is 1 if ANY relevant doc found.
            
            if is_hit:
                total_hit_rate += 1
            total_mrr += reciprocal_rank
            
            
            if results:
                # Log top result only
                first_res = results[0]
                if isinstance(first_res, tuple):
                     top_score = first_res[1]
                     top_text = first_res[0].page_content[:150].replace('\n', ' ')
                else:
                     top_score = first_res.score
                     top_text = first_res.payload.get('text', '')[:150].replace('\n', ' ')

                logger.info(f"Query: '{query}' | Top Score: {top_score:.4f} | Latency: {latency:.4f}s | Hit: {is_hit}")
                # logger.info(f"   Snippet: {top_text}...")
                
                results_count += 1
                total_score += top_score
                latencies.append(latency)
            else:
                logger.info(f"Query: '{query}' | No results found.")

        except Exception as e:
            logger.error(f"Error querying '{query}': {e}")
            
    avg_latency = total_latency / len(test_queries) if test_queries else 0
    avg_retrieval_score = total_score / results_count if results_count else 0
    avg_hit_rate = total_hit_rate / len(test_queries) if test_queries else 0
    avg_mrr = total_mrr / len(test_queries) if test_queries else 0
    
    logger.info(f"Average Retrieval Latency: {avg_latency:.4f}s")
    logger.info(f"Average Retrieval Score (Confidence): {avg_retrieval_score:.4f}")
    logger.info(f"Hit Rate @ {top_k}: {avg_hit_rate:.2f}")
    logger.info(f"MRR @ {top_k}: {avg_mrr:.4f}")
    
    mlflow.log_metric("avg_retrieval_latency", avg_latency)
    mlflow.log_metric("avg_retrieval_score", avg_retrieval_score)
    mlflow.log_metric("hit_rate", avg_hit_rate)
    mlflow.log_metric("mrr", avg_mrr)
    
    # Return Hit Rate as the primary metric for optimization? Or Score?
    # Usually we want to optimize Hit Rate.
    return avg_hit_rate # Return Hit Rate instead of Raw Score
