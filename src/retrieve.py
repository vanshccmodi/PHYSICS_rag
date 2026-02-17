import time
from typing import List, Dict, Any, Optional
from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import QdrantClient
from src.common import get_logger
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
import numpy as np

logger = get_logger("RETRIEVE")

class PhysicsRetriever:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.collection_name = config["vector_store"]["collection_name"]
        self.client = QdrantClient(path=config["vector_store"]["path"])
        
        # Load Embedding Model
        model_name = config["embedding"]["model_name"]
        device = config["embedding"]["device"]
        self.embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": device, "trust_remote_code": True},
            encode_kwargs={"normalize_embeddings": True}
        )
        
        # Configurable Parameters
        retrieval_config = config.get("retrieval", {})
        self.strategy = retrieval_config.get("strategy", "dense") # dense, hybrid, bm25
        self.reranker_name = retrieval_config.get("reranker", None)
        self.initial_k = retrieval_config.get("initial_k", 20) # Candidates to fetch
        self.rrf_alpha = retrieval_config.get("rrf_alpha", 0.5)

        # Lazy loaded components
        self.bm25 = None
        self.reranker = None
        self.doc_map = {}
        self.all_docs = []

    def _ensure_bm25(self):
        if self.bm25 is None:
            logger.info("Building BM25 Index...")
            points, _ = self.client.scroll(
                collection_name=self.collection_name,
                limit=10000,
                with_payload=True,
                with_vectors=False
            )
            self.all_docs = [p.payload.get("text", "") for p in points]
            tokenized_corpus = [doc.split(" ") for doc in self.all_docs]
            self.bm25 = BM25Okapi(tokenized_corpus)
            self.doc_map = {i: p for i, p in enumerate(points)}
            logger.info(f"BM25 built with {len(self.all_docs)} docs.")

    def _ensure_reranker(self):
        if self.reranker_name and self.reranker is None:
            logger.info(f"Loading Reranker: {self.reranker_name}")
            self.reranker = CrossEncoder(self.reranker_name, trust_remote_code=True)

    def retrieve(self, query: str, top_k: int = 5) -> List[Any]:
        start_t = time.time()
        
        # Determine candidates count
        # If reranking, we need more candidates
        fetch_k = self.initial_k if self.reranker_name else top_k
        
        # 1. Verification of candidates
        if self.strategy == "dense":
            results = self._dense_search(query, fetch_k)
        elif self.strategy == "bm25":
            results = self._bm25_search(query, fetch_k)
        elif self.strategy == "hybrid":
            results = self._hybrid_search(query, fetch_k)
        else:
            logger.warning(f"Unknown strategy {self.strategy}, using Dense.")
            results = self._dense_search(query, fetch_k)

        # 2. Reranking
        if self.reranker_name:
            results = self._rerank(query, results, top_k)
        else:
            results = results[:top_k]
            
        duration = time.time() - start_t
        logger.info(f"Retrieve ({self.strategy}+{self.reranker_name}) k={top_k}: {duration:.4f}s")
        return results

    def _dense_search(self, query: str, k: int) -> List[Any]:
        query_vector = self.embeddings.embed_query(query)
        # Use query_points instead of search for compatibility
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=k,
            with_payload=True,
            with_vectors=False
        ).points
        return results # Returns ScoredPoint list

    def _bm25_search(self, query: str, k: int) -> List[Any]:
        self._ensure_bm25()
        tokenized_query = query.split(" ")
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = np.argsort(scores)[::-1][:k]
        
        results = []
        for idx in top_indices:
            point = self.doc_map[idx]
            # Mock ScoredPoint structure for compatibility
            # ScoredPoint(id, version, score, payload, vector)
            from qdrant_client.http.models import ScoredPoint
            results.append(ScoredPoint(
                id=point.id, 
                version=0, 
                score=float(scores[idx]), 
                payload=point.payload, 
                vector=None
            ))
        return results

    def _hybrid_search(self, query: str, k: int) -> List[Any]:
        self._ensure_bm25()
        # Fetch dense and sparse
        dense_hits = self._dense_search(query, k * 2)
        sparse_hits = self._bm25_search(query, k * 2)
        
        # RRF
        scores = {}
        for rank, hit in enumerate(dense_hits):
            if hit.id not in scores: scores[hit.id] = {"hit": hit, "score": 0}
            scores[hit.id]["score"] += 1 / (rank + 60)
            
        for rank, hit in enumerate(sparse_hits):
            if hit.id not in scores: scores[hit.id] = {"hit": hit, "score": 0}
            scores[hit.id]["score"] += 1 / (rank + 60)
        
        sorted_hits = sorted(scores.values(), key=lambda x: x["score"], reverse=True)
        return [item["hit"] for item in sorted_hits][:k]

    def _rerank(self, query: str, results: List[Any], k: int) -> List[Any]:
        self._ensure_reranker()
        if not results: return []
        
        docs = [r.payload.get("text", "") for r in results]
        pairs = [[query, doc] for doc in docs]
        scores = self.reranker.predict(pairs)
        
        # Pair result with new score
        reranked = []
        for i, score in enumerate(scores):
            r = results[i]
            # Update score
            from qdrant_client.http.models import ScoredPoint
            new_hit = ScoredPoint(
                id=r.id, version=r.version, score=float(score), 
                payload=r.payload, vector=r.vector
            )
            reranked.append(new_hit)
            
        reranked.sort(key=lambda x: x.score, reverse=True)
        return reranked[:k]
