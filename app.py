import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch


# -------------------------
# Load Models (only once)
# -------------------------
@st.cache_resource
def load_models():
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
    llm_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
    return embed_model, tokenizer, llm_model


# -------------------------
# PDF Loader
# -------------------------
def load_pdf(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text


# -------------------------
# Text Splitter
# -------------------------
def split_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


# -------------------------
# FAISS Index
# -------------------------
def create_faiss_index(embeddings):
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))
    return index


# -------------------------
# Search
# -------------------------
def search(query, embed_model, index, chunks, top_k=3):
    query_embedding = embed_model.encode([query])
    distances, indices = index.search(np.array(query_embedding), top_k)
    return [chunks[idx] for idx in indices[0]]


# -------------------------
# Generate Answer
# -------------------------
def generate_answer(question, context, tokenizer, llm_model):
    prompt = f"""
    Answer the question based only on the context below.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)

    outputs = llm_model.generate(
        **inputs,
        max_length=200,
        temperature=0.3
    )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)


# -------------------------
# Streamlit UI
# -------------------------
st.title("📄 Mini RAG - PDF Question Answering System")

embed_model, tokenizer, llm_model = load_models()

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:
    text = load_pdf(uploaded_file)
    chunks = split_text(text)

    embeddings = embed_model.encode(chunks)
    index = create_faiss_index(embeddings)

    question = st.text_input("Ask a question from the document:")

    if question:
        retrieved_chunks = search(question, embed_model, index, chunks)
        context = " ".join(retrieved_chunks)

        answer = generate_answer(question, context, tokenizer, llm_model)

        st.subheader("Answer:")
        st.write(answer)
