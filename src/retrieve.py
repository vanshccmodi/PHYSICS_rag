from typing import List, Dict, Any, Optional
from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from src.common import logger, parse_config

class PhysicsRetriever:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.client = QdrantClient(path=config["vector_store"]["path"])
        self.collection_name = config["vector_store"]["collection_name"]
        
        logger.info(f"Initializing Retriever for collection: {self.collection_name}")
        
        self.embeddings = HuggingFaceEmbeddings(
            model_name=config["embedding"]["model_name"],
            model_kwargs={'device': config["embedding"]["device"], 'trust_remote_code': True}
        )

    def check_connection(self) -> bool:
        try:
            self.client.get_collection(self.collection_name)
            return True
        except Exception:
            return False

    def get_collection_stats(self) -> Dict[str, Any]:
        try:
            info = self.client.get_collection(self.collection_name)
            return {'vectors_count': info.points_count, 'status': info.status}
        except Exception as e:
            logger.error(f"Error fetching stats: {e}")
            return {'vectors_count': 0, 'status': 'error'}

    def retrieve(self, query: str, top_k: int = 5, chapter_filter: Optional[List[str]] = None) -> List[Any]:
        query_vector = self.embeddings.embed_query(query)
        
        query_filter = None
        if chapter_filter and len(chapter_filter) > 0:
            query_filter = Filter(
                should=[
                    FieldCondition(
                        key="metadata.section_id", # Note: section_id is what we used in index.py
                        match=MatchValue(value=cid)
                    ) for cid in chapter_filter
                ]
            )
            
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k
        ).points
        return results

    def rerank(self, query: str, initial_results: List[Any], top_k: int = 3) -> List[Any]:
        # Placeholder for reranking logic
        return initial_results[:top_k]
