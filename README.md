---
title: MindPulse Backend
emoji: 🧠
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# MindPulse Backend

Flask API for MindPulse: hybrid RoBERTa + lexicon emotion analysis, chat screening, and RAG chatbot.

Runs as a Docker Space. Configuration comes from Space secrets/variables:

| Name | Purpose |
|---|---|
| `HF_MODEL_REPO` | Hugging Face repo holding `best_hybrid_model.pt` |
| `HF_TOKEN` | Read token (needed because the model repo is private) |
| `PINECONE_API_KEY`, `PINECONE_INDEX_NAME`, `PINECONE_ENVIRONMENT` | RAG vector store |
| `GEMINI_API_KEY` | Embeddings |
| `OPENROUTER_API_KEY`, `OPENROUTER_MODEL` | Chat responses |
| `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY` | Database |
| `ALLOWED_ORIGINS` | Comma-separated frontend URLs allowed by CORS (optional) |
