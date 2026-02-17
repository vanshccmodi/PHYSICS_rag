"""
Prompt Engineering Benchmark for Multimodal RAG
Tests different prompt templates and tracks:
- Answer quality (text)
- Image retrieval accuracy
- Faithfulness to context
- Latency and token usage

Logs all results to MLflow experiment: PROMPT_ENGINEERING
"""

import yaml
import time
import re
import os
from typing import List, Dict, Any, Tuple
import mlflow
from src.retrieve import PhysicsRetriever
from src.common import get_logger, setup_mlflow

logger = get_logger("PROMPT_BENCHMARK")

# ============================================================================
# PROMPT TEMPLATES TO TEST
# ============================================================================

PROMPT_TEMPLATES = {
    "simple_rag": """You are a helpful physics tutor. Answer the student's question based on the provided context.

Context:
{context}

Question: {question}

Answer:""",

    "structured": """You are a physics expert. Provide a well-structured answer with:
1. Definition/Concept
2. Formula (if applicable)
3. Brief explanation

Context:
{context}

Question: {question}

Structured Answer:""",

    "student_friendly": """You are a friendly physics teacher explaining to a high school student.
Use simple language and provide examples where helpful.

Context from textbook:
{context}

Student's Question: {question}

Your explanation:""",

    "exam_focused": """You are preparing a student for their physics exam. Provide a concise, exam-style answer.
Focus on key points, formulas, and important concepts.

Textbook Context:
{context}

Exam Question: {question}

Exam Answer:""",

    "chain_of_thought": """You are a physics tutor. Think step-by-step and explain your reasoning.

Context:
{context}

Question: {question}

Let me think through this step-by-step:
1.""",

    "multimodal_aware": """You are a physics tutor providing comprehensive answers.
If the context mentions figures or diagrams, reference them in your answer.

Context:
{context}

Question: {question}

Answer (reference any relevant figures):"""
}


# ============================================================================
# IMAGE EXTRACTION FROM CONTEXT
# ============================================================================

def extract_images_from_context(context: str, images_dir: str = "data/processed/images") -> List[str]:
    """
    Extract image paths from retrieved context.
    Looks for patterns like: [IMAGE: data/processed/images/fig_6_1.png]
    
    Returns:
        List of absolute image paths that exist
    """
    image_pattern = r'\[IMAGE:\s*([^\]]+)\]'
    matches = re.findall(image_pattern, context)
    
    valid_images = []
    for img_path in matches:
        img_path = img_path.strip()
        # Convert to absolute path
        if not os.path.isabs(img_path):
            abs_path = os.path.abspath(img_path)
        else:
            abs_path = img_path
            
        if os.path.exists(abs_path):
            valid_images.append(abs_path)
            logger.info(f"Found image: {os.path.basename(abs_path)}")
    
    return valid_images


# ============================================================================
# LLM INTEGRATION
# ============================================================================

from src.llm import generate_answer as llm_generate_answer


def generate_answer(prompt_template: str, context: str, question: str, config: Dict[str, Any]) -> Tuple[str, int, float]:
    """
    Generate answer using configured LLM.
    
    Args:
        prompt_template: Template string with {context} and {question} placeholders
        context: Retrieved context text
        question: User's question
        config: Configuration dict
        
    Returns:
        (answer_text, token_count, latency)
    """
    # Format the prompt
    formatted_prompt = prompt_template.format(context=context, question=question)
    
    # Call LLM
    return llm_generate_answer(formatted_prompt, config)


# ============================================================================
# EVALUATION METRICS
# ============================================================================

def calculate_faithfulness(answer: str, context: str) -> float:
    """
    Simple faithfulness check: % of answer words that appear in context.
    (In production, use LLM-as-judge or RAGAS framework)
    """
    answer_words = set(answer.lower().split())
    context_words = set(context.lower().split())
    
    if not answer_words:
        return 0.0
    
    overlap = answer_words.intersection(context_words)
    return len(overlap) / len(answer_words)


def calculate_image_relevance(question: str, images: List[str]) -> float:
    """
    Check if retrieved images are relevant to the question.
    Simple heuristic: check if question keywords match figure numbers.
    """
    if not images:
        return 0.0
    
    # Extract keywords from question
    keywords = ["torque", "rotation", "vector", "equilibrium", "inertia", 
                "center of mass", "angular momentum", "parallel axes"]
    
    # For now, just return 1.0 if any images found
    # In production, use image captioning or multimodal embedding
    return 1.0 if images else 0.0


# ============================================================================
# BENCHMARK RUNNER
# ============================================================================

def run_prompt_benchmark(config: Dict[str, Any]):
    """Run prompt engineering benchmark on all templates."""
    
    logger.info("=" * 70)
    logger.info("PROMPT ENGINEERING BENCHMARK - Multimodal RAG")
    logger.info("=" * 70)
    
    # Initialize retriever
    retriever = PhysicsRetriever(config)
    
    # Test queries
    test_queries = config["evaluation"]["test_queries"]
    top_k = config["retrieval"]["top_k"]
    
    # MLflow experiment
    mlflow.set_experiment("PROMPT_ENGINEERING")
    
    results = []
    
    for template_name, prompt_template in PROMPT_TEMPLATES.items():
        logger.info(f"\n{'='*70}")
        logger.info(f"Testing Prompt: {template_name}")
        logger.info(f"{'='*70}")
        
        with mlflow.start_run(run_name=f"Prompt_{template_name}"):
            # Log prompt template
            mlflow.log_param("prompt_template", template_name)
            mlflow.log_text(prompt_template, f"prompt_{template_name}.txt")
            
            total_latency = 0
            total_tokens = 0
            total_faithfulness = 0
            total_images_found = 0
            query_count = 0
            
            for query in test_queries:
                if not query.strip():
                    continue
                
                logger.info(f"\nQuery: '{query}'")
                
                try:
                    # 1. Retrieve context
                    retrieve_start = time.time()
                    results_docs = retriever.retrieve(query, top_k=top_k)
                    retrieve_latency = time.time() - retrieve_start
                    
                    # Extract context text
                    if isinstance(results_docs[0], tuple):
                        context = "\n\n".join([doc.page_content for doc, _ in results_docs])
                    else:
                        context = "\n\n".join([doc.payload.get('text', '') for doc in results_docs])
                    
                    # 2. Extract images from context
                    images = extract_images_from_context(context)
                    total_images_found += len(images)
                    
                    logger.info(f"  📄 Retrieved {len(results_docs)} chunks")
                    logger.info(f"  🖼️  Found {len(images)} relevant images")
                    
                    # 3. Generate answer
                    answer, tokens, llm_latency = generate_answer(
                        prompt_template, context, query, config
                    )
                    
                    # 4. Calculate metrics
                    faithfulness = calculate_faithfulness(answer, context)
                    total_latency += (retrieve_latency + llm_latency)
                    total_tokens += tokens
                    total_faithfulness += faithfulness
                    query_count += 1
                    
                    logger.info(f"  ⏱️  Latency: {retrieve_latency + llm_latency:.3f}s")
                    logger.info(f"  🎯 Faithfulness: {faithfulness:.2f}")
                    logger.info(f"  📊 Tokens: {tokens}")
                    
                except Exception as e:
                    logger.error(f"Error processing '{query}': {e}")
            
            # Aggregate metrics
            avg_latency = total_latency / query_count if query_count else 0
            avg_tokens = total_tokens / query_count if query_count else 0
            avg_faithfulness = total_faithfulness / query_count if query_count else 0
            avg_images = total_images_found / query_count if query_count else 0
            
            # Log to MLflow
            mlflow.log_metric("avg_latency", avg_latency)
            mlflow.log_metric("avg_tokens", avg_tokens)
            mlflow.log_metric("avg_faithfulness", avg_faithfulness)
            mlflow.log_metric("avg_images_per_query", avg_images)
            mlflow.log_metric("total_images_found", total_images_found)
            
            logger.info(f"\n{'='*70}")
            logger.info(f"Results for '{template_name}':")
            logger.info(f"  Avg Latency: {avg_latency:.3f}s")
            logger.info(f"  Avg Tokens: {avg_tokens:.0f}")
            logger.info(f"  Avg Faithfulness: {avg_faithfulness:.2f}")
            logger.info(f"  Avg Images/Query: {avg_images:.1f}")
            logger.info(f"{'='*70}")
            
            results.append({
                "template": template_name,
                "latency": avg_latency,
                "tokens": avg_tokens,
                "faithfulness": avg_faithfulness,
                "images_per_query": avg_images
            })
    
    # Print championship table
    print("\n" + "="*70)
    print("🏆 PROMPT ENGINEERING CHAMPIONSHIP 🏆")
    print("="*70)
    print(f"{'Template':<25} | {'Latency':<10} | {'Tokens':<8} | {'Faith':<6} | {'Images':<6}")
    print("-"*70)
    
    for r in sorted(results, key=lambda x: x['faithfulness'], reverse=True):
        print(f"{r['template']:<25} | {r['latency']:<10.3f} | {r['tokens']:<8.0f} | "
              f"{r['faithfulness']:<6.2f} | {r['images_per_query']:<6.1f}")
    
    print("="*70)
    print("\n✅ Benchmark complete! Check MLflow for detailed results:")
    print("   https://dagshub.com/vanshccmodi/PHYSICS_rag.mlflow/#/experiments/")


# ============================================================================
# MAIN
# ============================================================================

def main():
    # Load config
    with open("config/params.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    # Setup MLflow
    try:
        setup_mlflow()
    except Exception as e:
        logger.warning(f"MLflow setup failed: {e}. Using local tracking.")
    
    # Run benchmark
    run_prompt_benchmark(config)


if __name__ == "__main__":
    main()
