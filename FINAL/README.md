# 📚 BookBrain AI - Final Application

## 🎯 Quick Start

This is the **production-ready** version of BookBrain AI. No pipeline setup needed - just ask questions!

### ✅ Prerequisites

The vector database must already be built. If you haven't run the pipeline yet:

```bash
cd ..
python main_pipeline.py
```

### 🚀 Running the App

1. **Ensure .env file exists in parent directory** with:
   ```
   GROQ_API_KEY=your_groq_api_key_here
   ```

2. **Install dependencies** (if not already installed):
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the app**:
   ```bash
   streamlit run app.py
   ```

4. **Open your browser** to `http://localhost:8501`

---

## 🎨 Features

### ✨ Premium UI
- Modern gradient design with glassmorphism effects
- Smooth animations and transitions
- Responsive layout for all screen sizes
- Dark-themed sidebar with metrics

### 🧠 Intelligent Retrieval
- **Hybrid Search**: Combines semantic (vector) + keyword (BM25) search
- **Configurable Strategy**: Switch between Dense, BM25, or Hybrid
- **Top-K Control**: Adjust number of results retrieved

### 🖼️ Multimodal Answers
- Automatically displays relevant diagrams and figures
- Shows up to 3 images per answer
- Image captions with figure numbers

### 📖 Source Citations
- View exact text chunks used for answers
- Section IDs and titles for reference
- Relevance scores for each source

### 💬 Chat Interface
- Streaming responses (word-by-word)
- Chat history maintained during session
- Clear history button in sidebar

---

## ⚙️ Configuration

### Vector Database
- **Path**: `../qdrant_final_gte_small_fixed`
- **Collection**: `physics_final_gte_small_fixed`
- **Embedding Model**: `thenlper/gte-small` (384 dimensions)

### Retrieval Settings
Adjust in the sidebar:
- **Strategy**: Hybrid (recommended), Dense, or BM25
- **Top-K**: Number of chunks to retrieve (3-10)

### LLM Settings
- **Model**: Groq Llama 3.3 70B Versatile
- **Temperature**: 0.7 (balanced creativity)
- **Max Tokens**: 1000 (comprehensive answers)

---

## 📁 File Structure

```
FINAL/
├── app.py              # Main Streamlit application
├── config.py           # Configuration helper
├── requirements.txt    # Python dependencies
└── README.md          # This file
```

---

## 🔍 How It Works

### 1. **User asks a question**
   Example: "What is torque?"

### 2. **Hybrid Retrieval**
   - **Dense Search**: Embeds query, finds semantically similar chunks
   - **BM25 Search**: Keyword matching for exact terms
   - **RRF Fusion**: Combines both using Reciprocal Rank Fusion

### 3. **Context Building**
   - Top 5 most relevant chunks retrieved
   - Image paths extracted from metadata
   - Context sent to LLM

### 4. **Answer Generation**
   - Groq LLM generates comprehensive answer
   - Response streamed word-by-word
   - LaTeX formulas rendered properly

### 5. **Display Results**
   - Answer shown with formatting
   - Relevant images displayed below
   - Sources available in expandable section

---

## 🎓 Example Questions

Try asking:
- "What is torque?"
- "Explain the theorem of parallel axes"
- "Formula for rotational kinetic energy?"
- "What is the center of mass?"
- "Derive the relation between torque and angular momentum"
- "Value of gravitational constant G?"

---

## 🐛 Troubleshooting

### "Vector database not found"
**Solution**: Run the pipeline first:
```bash
cd ..
python main_pipeline.py
```

### "GROQ_API_KEY not found"
**Solution**: Create `.env` file in parent directory:
```
GROQ_API_KEY=gsk_your_key_here
```

### Images not displaying
**Solution**: Ensure `../data/processed/images/` directory exists with extracted figures

### Slow response times
**Solution**: 
- Switch to "Dense" strategy (faster than Hybrid)
- Reduce Top-K value in sidebar
- Ensure you're using CPU mode if no GPU available

---

## 🚀 Performance

- **Retrieval Latency**: ~100-200ms (hybrid)
- **LLM Response**: ~2-5 seconds (streaming)
- **Total Time**: ~3-7 seconds per query

---

## 🎨 UI Customization

The app uses custom CSS for premium aesthetics:
- **Color Scheme**: Purple gradient (#667eea → #764ba2)
- **Typography**: Inter font family
- **Effects**: Glassmorphism, shadows, smooth transitions

To customize, edit the `st.markdown("""<style>...</style>""")` section in `app.py`.

---

## 📊 Tech Stack

| Component | Technology |
|-----------|------------|
| **Frontend** | Streamlit |
| **Vector DB** | Qdrant |
| **Embeddings** | HuggingFace (GTE-Small) |
| **Sparse Retrieval** | BM25 (rank-bm25) |
| **LLM** | Groq (Llama 3.3 70B) |
| **Reranking** | Sentence-Transformers |

---

## 🔮 Future Enhancements

- [ ] Multi-chapter support
- [ ] Conversation memory (follow-up questions)
- [ ] Export chat as PDF
- [ ] Voice input/output
- [ ] Mobile-optimized UI
- [ ] Dark/Light theme toggle

---

## 📝 License

Built for educational purposes. Physics content from NCERT textbooks.

---

## 🙏 Credits

- **Embeddings**: GTE-Small by Alibaba DAMO Academy
- **LLM**: Groq Cloud (Llama 3.3 70B by Meta)
- **Vector DB**: Qdrant
- **Framework**: Streamlit

---

**Enjoy learning Physics with AI! 🎓✨**
