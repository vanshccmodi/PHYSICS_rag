import time
import mlflow
import yaml
from typing import List, Dict, Any
from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import QdrantClient

from src.common import logger

def evaluate_pipeline(config: Dict[str, Any]):
    """
    Step 4: Evaluate the RAG pipeline using test queries.
    """
    logger.info("Starting Evaluation Phase...")
    
    # Load test queries
    test_queries = config["evaluation"]["test_queries"]
    top_k = config["evaluation"]["top_k"]
    
    client = QdrantClient(path=config["vector_store"]["path"])
    collection_name = config["vector_store"]["collection_name"]
    
    embeddings = HuggingFaceEmbeddings(
        model_name=config["embedding"]["model_name"],
        model_kwargs={'device': config["embedding"]["device"], 'trust_remote_code': True}
    )
    
    total_latency = 0
    total_score = 0
    results_count = 0
    
    for query in test_queries:
        start_t = time.time()
        
        query_vector = embeddings.embed_query(query)
        hits = client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=top_k
        ).points
        
        latency = time.time() - start_t
        total_latency += latency
        
        if hits:
            avg_score = sum([h.score for h in hits]) / len(hits)
            total_score += avg_score
            results_count += 1
            
            logger.info(f"Query: '{query}' | Top Score: {hits[0].score:.4f} | Latency: {latency:.4f}s")
            top_text = hits[0].payload.get('text', '')[:150].replace('\n', ' ')
            logger.info(f"   Snippet: {top_text}...")
            
            # Log individual query metrics as artifacts? Or just summary metrics
            mlflow.log_metric(f"query_{results_count}_score", hits[0].score)
            
    avg_latency = total_latency / len(test_queries) if test_queries else 0
    avg_retrieval_score = total_score / results_count if results_count else 0
    
    logger.info(f"Average Retrieval Latency: {avg_latency:.4f}s")
    logger.info(f"Average Retrieval Score (Confidence): {avg_retrieval_score:.4f}")
    
    mlflow.log_metric("avg_retrieval_latency", avg_latency)
    mlflow.log_metric("avg_retrieval_score", avg_retrieval_score)
    
    return avg_retrieval_score
