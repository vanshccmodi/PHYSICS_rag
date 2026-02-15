import streamlit as st
import os
import time
import mlflow
import re
from groq import Groq
from dotenv import load_dotenv
from src.common import logger, parse_config, setup_mlflow
from src.retrieve import PhysicsRetriever

# Load Environment
load_dotenv()
config = parse_config() # Load Params

st.set_page_config(page_title="Physics Tutor (MLflow Pipeline)", layout="wide")

# Initialize Clients
@st.cache_resource
def get_retriever():
    return PhysicsRetriever(config)

@st.cache_resource
def get_groq_client():
    key = os.getenv("GROQ_API_KEY")
    if not key: return None
    return Groq(api_key=key)

# Session State
if "messages" not in st.session_state: st.session_state.messages = []
if "retriever" not in st.session_state: 
    try:
        st.session_state.retriever = get_retriever()
    except Exception as e:
        st.error(f"Retriever Init Failed: {e}")

# Sidebar
with st.sidebar:
    st.title("⚙️ Config")
    st.info(f"Using Project: {config['base']['project']}")
    if st.button("Run Full Pipeline"):
        with st.spinner("Executing MLflow Pipeline..."):
            os.system("python main_pipeline.py") # Use external call to keep process clean
            st.success("Pipeline Completed! Refresh page to see new data.")
            st.rerun()

    # Stats
    if "retriever" in st.session_state:
        stats = st.session_state.retriever.get_collection_stats()
        st.metric("Total Embeddings", stats.get('vectors_count', 0))

# Main Chat
st.title("📚 Physics AI Tutor")

# Display Messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg:
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.caption(f"Section {s.payload['metadata'].get('section_id')}")
                    st.text(s.payload['text'][:200] + "...")

# Chat Input
if prompt := st.chat_input("Ask a physics question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        retriever = st.session_state.retriever
        groq = get_groq_client()
        
        if not retriever or not groq:
            st.error("System credentials missing.")
            st.stop()
            
        # Retrieval
        with st.spinner("Thinking..."):
            results = retriever.retrieve(prompt, top_k=config["evaluation"]["top_k"])
            context_text = "\n\n".join([r.payload['text'] for r in results])
            
            # Context Note for Images
            # Logic similar to original main.py
            
            system_prompt = "You are a Physics Tutor. Answer using the context provided. Use LaTeX for math."
            
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Context:\n{context_text}\n\nQuestion: {prompt}"}
            ]
            
            completion = groq.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=messages,
                stream=True
            )
            
            container = st.empty()
            full_response = ""
            for chunk in completion:
                if chunk.choices[0].delta.content:
                    full_response += chunk.choices[0].delta.content
                    container.markdown(full_response + "▌")
            
            container.markdown(full_response)
            
            st.session_state.messages.append({
                "role": "assistant",
                "content": full_response,
                "sources": results
            })
