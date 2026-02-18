from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch


# -------------------------
# PDF Loading
# -------------------------
def load_pdf(file_path):
    reader = PdfReader(file_path)
    text = ""

    for page in reader.pages:
        text += page.extract_text()

    return text


# -------------------------
# Text Chunking
# -------------------------
def split_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap

    return chunks


# -------------------------
# Create FAISS Index
# -------------------------
def create_faiss_index(embeddings):
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))
    return index


# -------------------------
# Search Similar Chunks
# -------------------------
def search(query, model, index, chunks, top_k=3):
    query_embedding = model.encode([query])
    distances, indices = index.search(np.array(query_embedding), top_k)

    results = []
    for idx in indices[0]:
        results.append(chunks[idx])

    return results


# -------------------------
# Generate Answer
# -------------------------
def generate_answer(question, context, tokenizer, model):
    prompt = f"""
    Answer the question based only on the context below.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)

    outputs = model.generate(
        **inputs,
        max_length=200,
        temperature=0.3
    )

    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return answer


# -------------------------
# MAIN
# -------------------------
if __name__ == "__main__":
    print("Loading models...")

    embed_model = SentenceTransformer("all-MiniLM-L6-v2")

    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
    llm_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")

    print("Models loaded successfully!")

    text = load_pdf("sample.pdf")
    chunks = split_text(text)

    embeddings = embed_model.encode(chunks)
    index = create_faiss_index(embeddings)

    print("\nSystem Ready! Ask a question.")
    print("--------------------------------")

    while True:
        query = input("\nYour Question (type 'exit' to quit): ")

        if query.lower() == "exit":
            break

        retrieved_chunks = search(query, embed_model, index, chunks)

        context = " ".join(retrieved_chunks)

        answer = generate_answer(query, context, tokenizer, llm_model)

        print("\nFinal Answer:\n")
        print(answer)
