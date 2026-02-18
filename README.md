# 📄 Mini RAG - PDF Question Answering System

A Retrieval-Augmented Generation (RAG) based application that allows users to upload a PDF and ask contextual questions from the document.

## 🚀 Features
- Upload any PDF
- Extract text automatically
- Convert text into embeddings using SentenceTransformers
- Store vectors in FAISS
- Retrieve relevant chunks using semantic search
- Generate contextual answers using HuggingFace LLM (FLAN-T5)
- Simple UI built using Streamlit

## 🛠️ Tech Stack
- Python
- SentenceTransformers
- FAISS
- HuggingFace Transformers
- Streamlit

## 🧠 Architecture
1. PDF → Text Extraction
2. Text → Chunking
3. Chunk → Embeddings
4. Embeddings → FAISS Vector Store
5. User Question → Embedding
6. Retrieve Top K Chunks
7. Context + Question → LLM → Final Answer

## ▶ Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
