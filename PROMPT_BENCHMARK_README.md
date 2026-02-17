# 🎯 Prompt Engineering Benchmark - Multimodal RAG

Test different prompt templates to find the best one for your Physics textbook RAG!

## ✅ What's Already Set Up

1. **Retrieval Strategy**: ✅ Hybrid (RRF) with gte-small embeddings
2. **LLM Backend**: ✅ Groq (llama-3.1-70b-versatile) - configured in `.env`
3. **Multimodal**: ✅ Returns both text answers AND relevant images

---

## 🚀 Quick Start

### 1. Configure Your LLM (Already Done!)

Your `.env` is already configured with Groq:
```bash
LLM_BACKEND=groq
LLM_MODEL=llama-3.1-70b-versatile
LLM_TEMPERATURE=0.7
LLM_MAX_TOKENS=500
GROQ_API_KEY=your_key_here
```

### 2. Run the Benchmark

```bash
python run_prompt_benchmark.py
```

This will:
- Test **6 different prompt templates**
- Run on your **10 test queries**
- Track **text quality + image retrieval**
- Log everything to **MLflow**

---

## 📊 What Gets Tested

### 6 Prompt Templates:

1. **simple_rag**: Basic "Answer based on context"
2. **structured**: Organized (Definition → Formula → Explanation)
3. **student_friendly**: Simple language for high school students
4. **exam_focused**: Concise exam-style answers
5. **chain_of_thought**: Step-by-step reasoning
6. **multimodal_aware**: References figures/diagrams

### Metrics Tracked:

- ⏱️ **Latency**: Total time (retrieval + LLM)
- 📊 **Tokens**: Token usage (cost estimation)
- 🎯 **Faithfulness**: % of answer grounded in context
- 🖼️ **Images/Query**: Average images retrieved per query

---

## 🔧 Switching LLM Backends

Edit `.env` to change backends:

### Use OpenAI (GPT-4):
```bash
LLM_BACKEND=openai
LLM_MODEL=gpt-4
OPENAI_API_KEY=your_key_here
```

### Use Ollama (Local):
```bash
LLM_BACKEND=ollama
LLM_MODEL=llama3.1
# No API key needed - runs locally!
```

### Use Mock (Testing):
```bash
LLM_BACKEND=mock
# Returns fake answers for testing
```

---

## 📈 View Results

After running, check MLflow:
```
https://dagshub.com/vanshccmodi/PHYSICS_rag.mlflow/#/experiments/
```

Look for experiment: **PROMPT_ENGINEERING**

---

## 🏆 Expected Output

```
🏆 PROMPT ENGINEERING CHAMPIONSHIP 🏆
======================================================================
Template                  | Latency    | Tokens   | Faith  | Images
----------------------------------------------------------------------
multimodal_aware          | 1.234      | 450      | 0.85   | 2.3   
structured                | 1.189      | 420      | 0.82   | 2.1   
student_friendly          | 1.256      | 480      | 0.80   | 2.0   
exam_focused              | 1.145      | 380      | 0.78   | 1.9   
chain_of_thought          | 1.312      | 520      | 0.76   | 2.2   
simple_rag                | 1.098      | 350      | 0.74   | 1.8   
======================================================================
```

---

## 💡 Next Steps

1. **Run the benchmark** → `python run_prompt_benchmark.py`
2. **Check MLflow** → Find the best prompt template
3. **Manual review** → Read a few answers to verify quality
4. **Pick winner** → Update your production RAG with the best prompt!

---

## 🐛 Troubleshooting

### "groq module not found"
```bash
pip install groq
```

### "GROQ_API_KEY not set"
Check your `.env` file has the key (already set!)

### "No images found"
Normal! Some queries don't have relevant figures.

---

## 📝 Notes

- **Faithfulness**: Simple word overlap metric. For production, use LLM-as-judge or RAGAS.
- **Image Extraction**: Looks for `[IMAGE: path]` patterns in retrieved context.
- **Cost**: Groq is fast and cheap! ~$0.10 per 1M tokens.

---

**Ready to find your best prompt?** 🚀

```bash
python run_prompt_benchmark.py
```
