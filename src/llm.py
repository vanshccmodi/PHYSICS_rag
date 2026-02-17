"""
LLM Integration for Prompt Benchmark
Supports multiple LLM backends: OpenAI, Ollama, Groq, etc.

Configure your LLM in params.yaml under 'llm' section.
"""

import os
import time
from typing import Tuple
from src.common import get_logger

logger = get_logger("LLM")


def generate_answer_openai(prompt: str, model: str = "gpt-4", temperature: float = 0.7, max_tokens: int = 500) -> Tuple[str, int, float]:
    """Generate answer using OpenAI API."""
    try:
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
        start = time.time()
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens
        )
        latency = time.time() - start
        
        answer = response.choices[0].message.content
        tokens = response.usage.total_tokens
        
        return answer, tokens, latency
        
    except Exception as e:
        logger.error(f"OpenAI API error: {e}")
        raise


def generate_answer_ollama(prompt: str, model: str = "llama3.1", temperature: float = 0.7, max_tokens: int = 500) -> Tuple[str, int, float]:
    """Generate answer using Ollama (local)."""
    try:
        import requests
        
        start = time.time()
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens
                }
            }
        )
        latency = time.time() - start
        
        result = response.json()
        answer = result.get("response", "")
        tokens = result.get("eval_count", 0) + result.get("prompt_eval_count", 0)
        
        return answer, tokens, latency
        
    except Exception as e:
        logger.error(f"Ollama error: {e}")
        raise


def generate_answer_groq(prompt: str, model: str = "llama-3.1-70b-versatile", temperature: float = 0.7, max_tokens: int = 500) -> Tuple[str, int, float]:
    """Generate answer using Groq API (fast inference)."""
    try:
        from groq import Groq
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        
        start = time.time()
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens
        )
        latency = time.time() - start
        
        answer = response.choices[0].message.content
        tokens = response.usage.total_tokens
        
        return answer, tokens, latency
        
    except Exception as e:
        logger.error(f"Groq API error: {e}")
        raise


def generate_answer(prompt: str, config: dict = None) -> Tuple[str, int, float]:
    """
    Generate answer using LLM backend configured in .env file.
    
    Args:
        prompt: Formatted prompt string
        config: Optional config dict (not used, kept for compatibility)
        
    Returns:
        (answer_text, token_count, latency)
        
    Environment Variables (from .env):
        LLM_BACKEND: groq, openai, ollama, or mock
        LLM_MODEL: Model name for the backend
        LLM_TEMPERATURE: Temperature (default: 0.7)
        LLM_MAX_TOKENS: Max tokens (default: 500)
    """
    # Read from .env
    backend = os.getenv("LLM_BACKEND", "mock").lower()
    model = os.getenv("LLM_MODEL", "llama-3.1-70b-versatile")
    temperature = float(os.getenv("LLM_TEMPERATURE", "0.7"))
    max_tokens = int(os.getenv("LLM_MAX_TOKENS", "500"))
    
    logger.info(f"Using LLM: {backend}/{model}")
    
    if backend == "openai":
        return generate_answer_openai(prompt, model, temperature, max_tokens)
    elif backend == "ollama":
        return generate_answer_ollama(prompt, model, temperature, max_tokens)
    elif backend == "groq":
        return generate_answer_groq(prompt, model, temperature, max_tokens)
    elif backend == "mock":
        # Mock response for testing
        start = time.time()
        time.sleep(0.1)
        answer = "[MOCK] This is a test answer. Set LLM_BACKEND in .env to use real LLM!"
        tokens = len(prompt.split()) + 50
        latency = time.time() - start
        return answer, tokens, latency
    else:
        raise ValueError(f"Unknown LLM backend: {backend}. Set LLM_BACKEND in .env to: groq, openai, ollama, or mock")
