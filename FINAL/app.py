import streamlit as st
import os
import time
import base64
from pathlib import Path
from groq import Groq
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
import numpy as np

# Load environment variables
load_dotenv()

# Page config
st.set_page_config(
    page_title="BookBrain AI - Physics Tutor",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Dynamic Modern UI
st.markdown("""
<style>
    /* Import Modern Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700;800&family=Space+Grotesk:wght@400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');
    
    /* Global Styles */
    html, body, [class*="css"] {
        font-family: 'Poppins', -apple-system, sans-serif;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Animated gradient background */
    .stApp {
        background: linear-gradient(-45deg, #1a1a2e, #16213e, #0f3460, #533483);
        background-size: 400% 400%;
        animation: gradientShift 15s ease infinite;
        background-attachment: fixed;
    }
    
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    /* Main container */
    .main .block-container {
        padding: 2rem 3rem;
        max-width: 1400px;
        background: transparent;
    }
    
    /* Sidebar - Glassmorphism */
    [data-testid="stSidebar"] {
        background: rgba(15, 23, 42, 0.85);
        backdrop-filter: blur(20px);
        border-right: 2px solid rgba(139, 92, 246, 0.3);
        box-shadow: 4px 0 24px rgba(0, 0, 0, 0.3);
    }
    
    [data-testid="stSidebar"] > div:first-child {
        padding: 2rem 1.5rem;
    }
    
    /* Sidebar text */
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] div {
        color: #e2e8f0 !important;
    }
    
    /* Sidebar headers with gradient */
    [data-testid="stSidebar"] h2 {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.8rem;
        font-weight: 700;
        margin-bottom: 1.5rem;
        background: linear-gradient(135deg, #8b5cf6 0%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-shadow: 0 0 30px rgba(139, 92, 246, 0.5);
        letter-spacing: -0.5px;
    }
    
    [data-testid="stSidebar"] h3 {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.2rem;
        font-weight: 600;
        margin-top: 2rem;
        margin-bottom: 1rem;
        color: #a78bfa !important;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Metric containers - Neon glow */
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(139, 92, 246, 0.15) 0%, rgba(236, 72, 153, 0.15) 100%);
        padding: 1.2rem;
        border-radius: 16px;
        border: 2px solid rgba(139, 92, 246, 0.3);
        backdrop-filter: blur(10px);
        box-shadow: 0 8px 32px rgba(139, 92, 246, 0.2);
        transition: all 0.3s ease;
    }
    
    [data-testid="stMetric"]:hover {
        transform: translateY(-4px);
        box-shadow: 0 12px 40px rgba(139, 92, 246, 0.4);
        border-color: rgba(139, 92, 246, 0.6);
    }
    
    [data-testid="stMetricLabel"] {
        font-size: 0.95rem;
        color: #cbd5e1 !important;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    [data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #8b5cf6 0%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    /* Main title - Bold & Dynamic */
    .main h1 {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 4rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0.5rem;
        background: linear-gradient(135deg, #8b5cf6 0%, #ec4899 50%, #f59e0b 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-shadow: 0 0 80px rgba(139, 92, 246, 0.5);
        letter-spacing: -2px;
        animation: titleGlow 3s ease-in-out infinite;
    }
    
    @keyframes titleGlow {
        0%, 100% { filter: drop-shadow(0 0 20px rgba(139, 92, 246, 0.6)); }
        50% { filter: drop-shadow(0 0 40px rgba(236, 72, 153, 0.8)); }
    }
    
    .main h3 {
        font-family: 'Poppins', sans-serif;
        text-align: center;
        color: #e2e8f0;
        font-weight: 400;
        font-size: 1.3rem;
        margin-bottom: 2.5rem;
        text-shadow: 0 2px 10px rgba(0, 0, 0, 0.5);
        letter-spacing: 0.5px;
    }
    
    /* Chat messages - Glassmorphism cards */
    .stChatMessage {
        padding: 1.8rem !important;
        margin: 1.2rem 0 !important;
        border-radius: 20px !important;
        backdrop-filter: blur(20px) !important;
        animation: slideIn 0.4s cubic-bezier(0.4, 0, 0.2, 1);
        transition: all 0.3s ease;
    }
    
    @keyframes slideIn {
        from {
            opacity: 0;
            transform: translateY(30px) scale(0.95);
        }
        to {
            opacity: 1;
            transform: translateY(0) scale(1);
        }
    }
    
    .stChatMessage:hover {
        transform: translateY(-4px);
    }
    
    /* User message - Purple gradient */
    [data-testid="stChatMessageContent"] {
        padding: 0 !important;
    }
    
    .stChatMessage[data-testid*="user"] {
        background: linear-gradient(135deg, rgba(139, 92, 246, 0.25) 0%, rgba(124, 58, 237, 0.25) 100%) !important;
        border: 2px solid rgba(139, 92, 246, 0.5) !important;
        box-shadow: 0 8px 32px rgba(139, 92, 246, 0.3), inset 0 0 60px rgba(139, 92, 246, 0.1) !important;
    }
    
    .stChatMessage[data-testid*="user"] p,
    .stChatMessage[data-testid*="user"] div {
        color: #f1f5f9 !important;
        font-size: 1.1rem;
        line-height: 1.7;
        font-weight: 500;
    }
    
    /* Assistant message - Pink gradient */
    .stChatMessage[data-testid*="assistant"] {
        background: linear-gradient(135deg, rgba(236, 72, 153, 0.15) 0%, rgba(219, 39, 119, 0.15) 100%) !important;
        border: 2px solid rgba(236, 72, 153, 0.4) !important;
        box-shadow: 0 8px 32px rgba(236, 72, 153, 0.25), inset 0 0 60px rgba(236, 72, 153, 0.08) !important;
    }
    
    .stChatMessage[data-testid*="assistant"] p {
        color: #f8fafc !important;
        font-size: 1.1rem;
        line-height: 1.8;
        font-weight: 400;
    }
    
    /* Chat input - Neon border */
    .stChatInput {
        border-radius: 16px !important;
        border: 2px solid rgba(139, 92, 246, 0.5) !important;
        background: rgba(15, 23, 42, 0.6) !important;
        backdrop-filter: blur(10px) !important;
        box-shadow: 0 8px 32px rgba(139, 92, 246, 0.2), inset 0 0 20px rgba(139, 92, 246, 0.1) !important;
        padding: 0.8rem 1.5rem !important;
        transition: all 0.3s ease;
    }
    
    .stChatInput:focus-within {
        border-color: rgba(236, 72, 153, 0.8) !important;
        box-shadow: 0 8px 40px rgba(236, 72, 153, 0.4) !important;
    }
    
    .stChatInput input {
        font-size: 1.1rem !important;
        color: #f1f5f9 !important;
        font-weight: 500;
    }
    
    .stChatInput input::placeholder {
        color: #94a3b8 !important;
    }
    
    /* Buttons - Gradient with glow */
    .stButton > button {
        background: linear-gradient(135deg, #8b5cf6 0%, #ec4899 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.9rem 2.5rem;
        font-weight: 700;
        font-size: 1.05rem;
        font-family: 'Space Grotesk', sans-serif;
        text-transform: uppercase;
        letter-spacing: 1px;
        box-shadow: 0 8px 24px rgba(139, 92, 246, 0.4);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        cursor: pointer;
        position: relative;
        overflow: hidden;
    }
    
    .stButton > button::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.3), transparent);
        transition: left 0.5s;
    }
    
    .stButton > button:hover::before {
        left: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-4px) scale(1.05);
        box-shadow: 0 12px 40px rgba(236, 72, 153, 0.6);
    }
    
    /* Selectbox - Glassmorphism */
    .stSelectbox > div > div {
        background: rgba(139, 92, 246, 0.15) !important;
        border: 2px solid rgba(139, 92, 246, 0.3) !important;
        border-radius: 12px !important;
        color: #e2e8f0 !important;
        backdrop-filter: blur(10px);
    }
    
    /* Slider - Gradient track */
    .stSlider > div > div > div {
        background: linear-gradient(90deg, #8b5cf6 0%, #ec4899 100%) !important;
    }
    
    /* Expander - Neon style */
    .streamlit-expanderHeader {
        background: linear-gradient(135deg, rgba(139, 92, 246, 0.2) 0%, rgba(236, 72, 153, 0.2) 100%) !important;
        border: 2px solid rgba(139, 92, 246, 0.4) !important;
        border-radius: 12px !important;
        padding: 1.2rem 1.8rem !important;
        font-weight: 700 !important;
        font-family: 'Space Grotesk', sans-serif !important;
        color: #f1f5f9 !important;
        backdrop-filter: blur(10px);
        transition: all 0.3s ease;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .streamlit-expanderHeader:hover {
        background: linear-gradient(135deg, rgba(139, 92, 246, 0.3) 0%, rgba(236, 72, 153, 0.3) 100%) !important;
        border-color: rgba(236, 72, 153, 0.6) !important;
        transform: translateX(8px);
        box-shadow: 0 4px 20px rgba(139, 92, 246, 0.3);
    }
    
    .streamlit-expanderContent {
        background: rgba(15, 23, 42, 0.6) !important;
        border: 2px solid rgba(139, 92, 246, 0.2) !important;
        border-top: none !important;
        border-radius: 0 0 12px 12px !important;
        padding: 1.8rem !important;
        backdrop-filter: blur(10px);
    }
    
    /* Images - Neon glow */
    .stImage {
        border-radius: 16px;
        overflow: hidden;
        box-shadow: 0 8px 32px rgba(139, 92, 246, 0.3);
        border: 3px solid rgba(139, 92, 246, 0.4);
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
        background: rgba(15, 23, 42, 0.8);
        padding: 0.8rem;
    }
    
    .stImage:hover {
        transform: scale(1.05) rotate(1deg);
        box-shadow: 0 16px 48px rgba(236, 72, 153, 0.5);
        border-color: rgba(236, 72, 153, 0.8);
    }
    
    /* Source cards - Gradient borders */
    .source-card {
        background: linear-gradient(135deg, rgba(139, 92, 246, 0.1) 0%, rgba(236, 72, 153, 0.1) 100%);
        border-left: 4px solid #8b5cf6;
        padding: 1.4rem;
        margin: 1rem 0;
        border-radius: 12px;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.2);
        transition: all 0.3s ease;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(139, 92, 246, 0.2);
    }
    
    .source-card:hover {
        transform: translateX(10px);
        box-shadow: 0 8px 32px rgba(139, 92, 246, 0.4);
        border-left-color: #ec4899;
        background: linear-gradient(135deg, rgba(139, 92, 246, 0.15) 0%, rgba(236, 72, 153, 0.15) 100%);
    }
    
    /* Info boxes */
    .stAlert {
        background: rgba(139, 92, 246, 0.2) !important;
        border: 2px solid rgba(139, 92, 246, 0.4) !important;
        border-radius: 12px !important;
        color: #f1f5f9 !important;
        backdrop-filter: blur(10px);
    }
    
    /* Spinner - Gradient */
    .stSpinner > div {
        border-top-color: #8b5cf6 !important;
        border-right-color: #ec4899 !important;
    }
    
    /* Divider - Gradient line */
    hr {
        border: none;
        height: 2px;
        background: linear-gradient(90deg, transparent, #8b5cf6, #ec4899, transparent);
        margin: 2.5rem 0;
        box-shadow: 0 0 10px rgba(139, 92, 246, 0.5);
    }
    
    /* Scrollbar - Neon style */
    ::-webkit-scrollbar {
        width: 14px;
        height: 14px;
    }
    
    ::-webkit-scrollbar-track {
        background: rgba(15, 23, 42, 0.5);
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, #8b5cf6 0%, #ec4899 100%);
        border-radius: 10px;
        border: 2px solid rgba(15, 23, 42, 0.5);
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(180deg, #ec4899 0%, #8b5cf6 100%);
        box-shadow: 0 0 10px rgba(236, 72, 153, 0.8);
    }
    
    /* Caption text */
    .stCaption {
        color: #cbd5e1 !important;
        font-size: 0.95rem;
        font-weight: 500;
        font-style: italic;
    }
    
    /* Footer - Gradient text */
    .footer {
        text-align: center;
        padding: 2.5rem;
        color: #cbd5e1;
        font-size: 1rem;
        font-family: 'Poppins', sans-serif;
        border-top: 2px solid rgba(139, 92, 246, 0.3);
        margin-top: 3rem;
    }
    
    .footer strong {
        background: linear-gradient(135deg, #8b5cf6 0%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
    }
    
    /* Code blocks */
    code {
        font-family: 'JetBrains Mono', monospace !important;
        background: rgba(139, 92, 246, 0.2) !important;
        padding: 0.2rem 0.5rem !important;
        border-radius: 6px !important;
        color: #f472b6 !important;
        font-size: 0.95em !important;
    }
</style>
""", unsafe_allow_html=True)

# Configuration
CONFIG = {
    "vector_db_path": "./qdrant_db",  # Local copy to avoid locking issues
    "collection_name": "physics_final_gte_small_fixed",
    "embedding_model": "thenlper/gte-small",
    "images_dir": "./images",  # Local copy of images
    "device": "cpu",
    "retrieval_strategy": "hybrid",  # dense, bm25, hybrid
    "top_k": 5,
    "initial_k": 15,
}

# Initialize components
@st.cache_resource
def load_embeddings():
    """Load embedding model"""
    return HuggingFaceEmbeddings(
        model_name=CONFIG["embedding_model"],
        model_kwargs={"device": CONFIG["device"], "trust_remote_code": True},
        encode_kwargs={"normalize_embeddings": True}
    )

@st.cache_resource
def load_vector_db():
    """Load Qdrant client"""
    return QdrantClient(path=CONFIG["vector_db_path"])

@st.cache_resource
def load_bm25_index():
    """Build BM25 index for hybrid retrieval"""
    client = load_vector_db()
    points, _ = client.scroll(
        collection_name=CONFIG["collection_name"],
        limit=10000,
        with_payload=True,
        with_vectors=False
    )
    docs = [p.payload.get("text", "") for p in points]
    tokenized_corpus = [doc.split(" ") for doc in docs]
    bm25 = BM25Okapi(tokenized_corpus)
    doc_map = {i: p for i, p in enumerate(points)}
    return bm25, doc_map, docs

@st.cache_resource
def load_groq_client():
    """Load Groq LLM client"""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        st.error("⚠️ GROQ_API_KEY not found in .env file!")
        return None
    return Groq(api_key=api_key)

def get_image_base64(image_path):
    """Convert image to base64 for display"""
    try:
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()
    except:
        return None

def dense_search(query, embeddings, client, k=5):
    """Dense vector search"""
    query_vector = embeddings.embed_query(query)
    results = client.query_points(
        collection_name=CONFIG["collection_name"],
        query=query_vector,
        limit=k,
        with_payload=True,
        with_vectors=False
    ).points
    return results

def bm25_search(query, bm25, doc_map, k=5):
    """BM25 sparse search"""
    from qdrant_client.http.models import ScoredPoint
    tokenized_query = query.split(" ")
    scores = bm25.get_scores(tokenized_query)
    top_indices = np.argsort(scores)[::-1][:k]
    
    results = []
    for idx in top_indices:
        point = doc_map[idx]
        results.append(ScoredPoint(
            id=point.id,
            version=0,
            score=float(scores[idx]),
            payload=point.payload,
            vector=None
        ))
    return results

def hybrid_search(query, embeddings, client, bm25, doc_map, k=5):
    """Hybrid retrieval using RRF"""
    # Get candidates from both methods
    dense_hits = dense_search(query, embeddings, client, k * 2)
    sparse_hits = bm25_search(query, bm25, doc_map, k * 2)
    
    # RRF scoring
    scores = {}
    for rank, hit in enumerate(dense_hits):
        if hit.id not in scores:
            scores[hit.id] = {"hit": hit, "score": 0}
        scores[hit.id]["score"] += 1 / (rank + 60)
    
    for rank, hit in enumerate(sparse_hits):
        if hit.id not in scores:
            scores[hit.id] = {"hit": hit, "score": 0}
        scores[hit.id]["score"] += 1 / (rank + 60)
    
    # Sort and return top k
    sorted_hits = sorted(scores.values(), key=lambda x: x["score"], reverse=True)
    return [item["hit"] for item in sorted_hits][:k]

def retrieve_context(query, strategy="hybrid"):
    """Main retrieval function"""
    embeddings = load_embeddings()
    client = load_vector_db()
    
    if strategy == "dense":
        results = dense_search(query, embeddings, client, CONFIG["top_k"])
    elif strategy == "bm25":
        bm25, doc_map, _ = load_bm25_index()
        results = bm25_search(query, bm25, doc_map, CONFIG["top_k"])
    else:  # hybrid
        bm25, doc_map, _ = load_bm25_index()
        results = hybrid_search(query, embeddings, client, bm25, doc_map, CONFIG["top_k"])
    
    return results

def generate_answer(query, context_results):
    """Generate answer using Groq LLM"""
    groq = load_groq_client()
    if not groq:
        return "Error: Groq API key not configured", [], None
    
    # Build context
    context_texts = []
    all_images = []
    
    for r in context_results:
        context_texts.append(r.payload['text'])
        # Extract image paths
        if 'metadata' in r.payload and 'image_paths' in r.payload['metadata']:
            all_images.extend(r.payload['metadata']['image_paths'])
    
    context = "\n\n".join(context_texts)
    
    # Create prompt with strict anti-hallucination guidelines
    system_prompt = """You are an expert Physics tutor who ONLY answers based on the provided textbook context.

CRITICAL RULES - YOU MUST FOLLOW THESE STRICTLY:
1. ONLY use information explicitly stated in the provided context
2. DO NOT add any information from your general knowledge
3. DO NOT make assumptions or inferences beyond what's written
4. If the context doesn't contain enough information to answer fully, clearly state: "The provided context does not contain information about [specific topic]"
5. ALWAYS cite which part of the context you're using (e.g., "According to the context...", "As stated in the textbook...")
6. Use LaTeX notation for formulas ONLY if they appear in the context (e.g., $F = ma$, $$E = mc^2$$)
7. If images are mentioned as [IMAGE: ...] or [Figure X], mention them in your answer
8. Be precise and accurate - quote directly when possible

If the question asks about something NOT in the context:
- Clearly state what IS in the context
- Explain that you cannot answer about topics not covered in the provided material
- Suggest related questions that CAN be answered from the context"""

    user_prompt = f"""Context from Physics Textbook (Chapter 6 - Rotational Motion):
{context}

Student Question: {query}

Instructions:
- Answer ONLY using the context above
- If the context doesn't cover this topic, say so clearly
- Cite specific parts of the context in your answer
- Do NOT use any external knowledge"""

    # Generate response
    try:
        completion = groq.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1,  # Low temperature for factual, grounded responses
            max_tokens=1000,
            stream=True
        )
        
        return completion, all_images, None  # Token usage will be collected during streaming
    except Exception as e:
        return f"Error generating answer: {str(e)}", [], None

# Sidebar
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    
    # Stats
    try:
        client = load_vector_db()
        collection_info = client.get_collection(CONFIG["collection_name"])
        st.metric("📊 Total Chunks", f"{collection_info.vectors_count:,}")
        st.metric("🎯 Embedding Model", "GTE-Small")
        st.metric("🔍 Strategy", CONFIG["retrieval_strategy"].title())
    except:
        st.warning("Vector database not found. Please run the pipeline first.")
    
    st.markdown("---")
    
    # Retrieval settings
    st.markdown("### 🔧 Retrieval Settings")
    retrieval_strategy = st.selectbox(
        "Strategy",
        ["hybrid", "dense", "bm25"],
        index=0,
        help="Hybrid combines semantic + keyword search"
    )
    CONFIG["retrieval_strategy"] = retrieval_strategy
    
    # Increased limits for broader topics/summaries
    top_k = st.slider(
        "Context Chunks (Depth)", 
        min_value=5, 
        max_value=30, 
        value=15,
        help="Increase this value to let the AI 'read' more parts of the chapter at once. Essential for summarization."
    )
    CONFIG["top_k"] = top_k
    
    st.markdown("---")
    
    # About
    st.markdown("### 📚 About")
    st.info("""
    **BookBrain AI** is an intelligent physics tutor powered by:
    - 🧠 Semantic search with GTE embeddings
    - 🔍 Hybrid retrieval (vector + BM25)
    - 🤖 Groq LLM (Llama 3.3 70B)
    - 🖼️ Multimodal support (text + images)
    """)
    
    if st.button("🔄 Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# Main content
st.markdown("# 📚 BookBrain AI - Physics Tutor")
st.markdown("### Ask any question about Physics and get instant answers with relevant diagrams!")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Display images if present
        if "images" in message and message["images"]:
            cols = st.columns(min(len(message["images"]), 3))
            for idx, img_path in enumerate(message["images"][:3]):
                with cols[idx]:
                    full_path = os.path.join(CONFIG["images_dir"], os.path.basename(img_path))
                    if os.path.exists(full_path):
                        st.image(full_path, use_container_width=True, caption=f"Figure {idx+1}")
        
        # Display sources
        if "sources" in message and message["sources"]:
            with st.expander("📖 View Sources"):
                for i, source in enumerate(message["sources"], 1):
                    metadata = source.payload.get('metadata', {})
                    st.markdown(f"""
                    <div class="source-card">
                        <strong>Source {i}</strong> - Section {metadata.get('section_id', 'N/A')}<br>
                        <em>{source.payload['text'][:200]}...</em>
                    </div>
                    """, unsafe_allow_html=True)

# Chat input
if prompt := st.chat_input("💬 Ask a physics question... (e.g., 'What is torque?')"):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("🔍 Searching knowledge base..."):
            # Retrieve context
            results = retrieve_context(prompt, CONFIG["retrieval_strategy"])
            
            if not results:
                st.error("No relevant information found. Please try rephrasing your question.")
                st.stop()
            
            # Generate answer
            completion, images, _ = generate_answer(prompt, results)
            
            if isinstance(completion, str):
                # Error case
                st.error(completion)
                st.stop()
            
            # Stream response and capture token usage
            response_placeholder = st.empty()
            full_response = ""
            token_usage = None
            
            for chunk in completion:
                if chunk.choices[0].delta.content:
                    full_response += chunk.choices[0].delta.content
                    response_placeholder.markdown(full_response + "▌")
                
                # Capture token usage from the last chunk
                if hasattr(chunk, 'x_groq') and chunk.x_groq and hasattr(chunk.x_groq, 'usage') and chunk.x_groq.usage:
                    token_usage = {
                        'prompt_tokens': chunk.x_groq.usage.prompt_tokens,
                        'completion_tokens': chunk.x_groq.usage.completion_tokens,
                        'total_tokens': chunk.x_groq.usage.total_tokens
                    }
            
            response_placeholder.markdown(full_response)
            
            # Display token usage
            if token_usage:
                st.markdown("---")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("📥 Input Tokens", f"{token_usage.get('prompt_tokens', 0):,}")
                with col2:
                    st.metric("📤 Output Tokens", f"{token_usage.get('completion_tokens', 0):,}")
                with col3:
                    st.metric("📊 Total Tokens", f"{token_usage.get('total_tokens', 0):,}")
            
            # Display images
            if images:
                st.markdown("### 🖼️ Relevant Diagrams")
                # Remove duplicates
                unique_images = list(set(images))
                cols = st.columns(min(len(unique_images), 3))
                
                for idx, img_path in enumerate(unique_images[:3]):
                    with cols[idx]:
                        full_path = os.path.join(CONFIG["images_dir"], os.path.basename(img_path))
                        if os.path.exists(full_path):
                            st.markdown('<div class="image-container">', unsafe_allow_html=True)
                            st.image(full_path, use_container_width=True)
                            st.markdown('</div>', unsafe_allow_html=True)
                            st.caption(f"📊 {os.path.basename(img_path)}")
            
            # Display sources
            with st.expander("📖 View Sources & Context"):
                for i, source in enumerate(results, 1):
                    metadata = source.payload.get('metadata', {})
                    st.markdown(f"""
                    <div class="source-card">
                        <strong>Source {i}</strong> - Section {metadata.get('section_id', 'N/A')}: {metadata.get('section_title', 'N/A')}<br>
                        <small>Relevance Score: {source.score:.3f}</small><br><br>
                        <em>{source.payload['text'][:300]}...</em>
                    </div>
                    """, unsafe_allow_html=True)
            
            # Save to history
            st.session_state.messages.append({
                "role": "assistant",
                "content": full_response,
                "images": images if images else [],
                "sources": results,
                "tokens": token_usage
            })

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 2rem;'>
    <p>🚀 Powered by <strong>Groq</strong> • 🧠 <strong>GTE Embeddings</strong> • 💾 <strong>Qdrant</strong></p>
    <p style='font-size: 0.9rem;'>Built with ❤️ using Streamlit</p>
</div>
""", unsafe_allow_html=True)
