import json
import re
import uuid
import os
import time
import mlflow
import torch
from typing import List, Dict, Any
from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

from src.common import logger, parse_config

def load_and_process_data(json_path: str) -> List[Dict[str, Any]]:
    # Loads the structured JSON
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    processed_items = []
    
    # Flatten the hierarchy
    for section in data.get("sections", []):
        sec_id = section.get("id")
        sec_title = section.get("title")
        
        # Content
        content = "\n\n".join(section.get("content", []))
        if content.strip():
            processed_items.append({
                "text": f"Section {sec_id}: {sec_title}\n\n{content}",
                "metadata": {
                    "section_id": sec_id,
                    "section_title": sec_title,
                    "type": "section"
                }
            })
            
        # Subsections
        for sub in section.get("subsections", []):
            sub_id = sub.get("id")
            sub_title = sub.get("title")
            sub_content = "\n\n".join(sub.get("content", []))
            
            if sub_content.strip():
                processed_items.append({
                    "text": f"Section {sec_id} -> {sub_title} ({sub_id})\n\n{sub_content}",
                    "metadata": {
                        "section_id": sec_id,
                        "section_title": sec_title,
                        "subsection_id": sub_id,
                        "subsection_title": sub_title,
                        "type": "subsection"
                    }
                })
                
    return processed_items

def index_data(config: Dict[str, Any]):
    """
    Step 3: Chunking, Embedding, and Indexing in Qdrant.
    """
    logger.info("Starting Ingestion Phase...")
    
    # MLflow Params Logging
    mlflow.log_param("embedding_model", config["embedding"]["model_name"])
    mlflow.log_param("chunk_size", config["processing"]["chunk_size"]) # Though semantic chunker uses percentile
    mlflow.log_param("breakpoint_threshold", config["processing"]["breakpoint_threshold_amount"])

    embeddings = HuggingFaceEmbeddings(
        model_name=config["embedding"]["model_name"],
        model_kwargs={'device': config["embedding"]["device"], 'trust_remote_code': True}
    )
    
    chunker = SemanticChunker(
        embeddings=embeddings,
        breakpoint_threshold_type=config["processing"]["breakpoint_threshold_type"],
        breakpoint_threshold_amount=config["processing"]["breakpoint_threshold_amount"],
        min_chunk_size=config["processing"]["min_chunk_size"]
    )
    
    json_path = config["ingestion"]["structure_file"]
    raw_items = load_and_process_data(json_path)
    logger.info(f"Loaded {len(raw_items)} source sections.")
    
    documents = []
    image_pattern = re.compile(r"\[IMAGE: (.*?)\]")
    
    total_tokens = 0
    start_time = time.time()
    
    for item in raw_items:
        chunks = chunker.create_documents([item["text"]])
        for i, chunk in enumerate(chunks):
            # Extract Image Metadata
            image_paths = []
            matches = image_pattern.findall(chunk.page_content)
            for m in matches:
                image_paths.append(m.replace("\\", "/"))
            
            clean_content = image_pattern.sub("[Figure]", chunk.page_content)
            
            meta = item["metadata"].copy()
            meta["chunk_index"] = i
            meta["image_paths"] = list(set(image_paths))
            meta["char_count"] = len(clean_content)
            
            documents.append(Document(page_content=clean_content, metadata=meta))
            total_tokens += len(clean_content) / 4 # Rough approx
            
    logger.info(f"Generated {len(documents)} semantic chunks.")
    mlflow.log_metric("total_chunks", len(documents))
    mlflow.log_metric("total_estimated_tokens", total_tokens)
    
    # Log chunks for inspection
    chunks_debug_path = os.path.join(config["ingestion"]["processed_dir"], "chunks_debug.json")
    with open(chunks_debug_path, "w", encoding="utf-8") as f:
        # Convert documents to dict for serialization
        json.dump([d.dict() for d in documents], f, indent=2, default=str)
    mlflow.log_artifact(chunks_debug_path, artifact_path="debug_info")
    
    # Qdrant Ingestion
    client = QdrantClient(path=config["vector_store"]["path"])
    collection_name = config["vector_store"]["collection_name"]
    
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=config["vector_store"]["vector_size"], 
                distance=Distance.COSINE
            )
        )
    
    # Batch Upload
    batch_size = 32
    total_docs = len(documents)
    
    for i in range(0, total_docs, batch_size):
        batch = documents[i:i+batch_size]
        texts = [d.page_content for d in batch]
        vectors = embeddings.embed_documents(texts)
        
        points = [
            PointStruct(
                id=str(uuid.uuid4()), 
                vector=v, 
                payload={"text": d.page_content, "metadata": d.metadata}
            ) for d, v in zip(batch, vectors)
        ]
        
        client.upsert(collection_name=collection_name, points=points)
        
    duration = time.time() - start_time
    logger.info(f"Ingestion complete in {duration:.2f}s")
    mlflow.log_metric("ingestion_duration_seconds", duration)
    
    return len(documents)
