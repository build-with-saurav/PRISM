import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from groq import Groq


EMBEDDING_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"


RESEARCH_PROMPTS = {
    "Summarize paper": "Summarize the paper with problem, method, results, and conclusion.",
    "Extract methodology": "Extract the complete methodology from the research paper.",
    "Extract limitations": "Extract limitations and weaknesses from the paper.",
    "Extract future scope": "Extract future scope and possible improvements.",
    "Generate reviewer comments": "Generate academic reviewer comments with strengths and weaknesses.",
    "Compare multiple papers": "Compare the uploaded research papers clearly.",
    "Extract research gap": "Identify the research gap addressed by this paper. Explain what problem previous work did not solve.",
    "Estimate novelty": "Estimate the novelty of the paper and justify whether the contribution is low, medium, or high.",
    "Extract contributions": "Extract the main technical and research contributions of this paper.",
    "Generate related work summary": "Summarize the related work and explain how this paper differs from previous studies."
}


def extract_text_from_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    pages = []

    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        if text and text.strip():
            pages.append({
                "page": page_num,
                "text": text.strip()
            })

    return pages


def process_uploaded_pdfs(uploaded_files):
    documents = []

    for uploaded_file in uploaded_files:
        pages = extract_text_from_pdf(uploaded_file)

        for page in pages:
            documents.append({
                "source": uploaded_file.name,
                "page": page["page"],
                "text": page["text"]
            })

    return documents


def chunk_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = []
    chunk_id = 1

    for doc in documents:
        texts = splitter.split_text(doc["text"])

        for text in texts:
            chunks.append({
                "chunk_id": chunk_id,
                "source": doc["source"],
                "page": doc["page"],
                "text": text
            })
            chunk_id += 1

    return chunks


def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def create_faiss_index(chunks, embedding_model):
    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=False
    ).astype("float32")

    embeddings = embeddings / np.linalg.norm(
        embeddings,
        axis=1,
        keepdims=True
    )

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    return index

def extract_paper_titles(documents):
    titles = {}

    for doc in documents:
        source = doc["source"]

        if source not in titles:
            lines = doc["text"].split("\n")
            clean_lines = [line.strip() for line in lines if len(line.strip()) > 10]

            if clean_lines:
                titles[source] = clean_lines[0]
            else:
                titles[source] = "Title not detected"

    return titles


def search_similar_chunks(query, index, chunks, embedding_model, top_k=5, selected_source="All PDFs"):
    filtered_chunks = chunks

    if selected_source != "All PDFs":
        filtered_chunks = [
            chunk for chunk in chunks
            if chunk["source"] == selected_source
        ]

    if not filtered_chunks:
        return []

    texts = [chunk["text"] for chunk in filtered_chunks]

    temp_embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=False
    ).astype("float32")

    temp_embeddings = temp_embeddings / np.linalg.norm(
        temp_embeddings,
        axis=1,
        keepdims=True
    )

    dimension = temp_embeddings.shape[1]
    temp_index = faiss.IndexFlatIP(dimension)
    temp_index.add(temp_embeddings)

    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True
    ).astype("float32")

    query_embedding = query_embedding / np.linalg.norm(
        query_embedding,
        axis=1,
        keepdims=True
    )

    scores, indices = temp_index.search(query_embedding, top_k)

    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx < len(filtered_chunks):
            chunk = filtered_chunks[idx]
            results.append({
                "score": float(score),
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "page": chunk["page"],
                "text": chunk["text"]
            })

    return results


def build_context(retrieved_chunks):
    context = ""

    for item in retrieved_chunks:
        context += f"""
[Source: {item['source']} | Page: {item['page']} | Chunk: {item['chunk_id']}]
{item['text']}
"""

    return context


def generate_groq_response(api_key, query, mode, retrieved_chunks, chat_history):
    client = Groq(api_key=api_key)

    context = build_context(retrieved_chunks)
    mode_prompt = RESEARCH_PROMPTS.get(mode, "")

    history_text = ""
    for chat in chat_history[-5:]:
        history_text += f"User: {chat['user']}\nAssistant: {chat['assistant']}\n"

    prompt = f"""
You are PRISM, a research paper assistant.

Task Mode:
{mode}

Instruction:
{mode_prompt}

Use only the given research context.
If multiple PDFs are uploaded, first identify the main research paper.
Prioritize the main paper over review comments, feedback files, or supplementary files.
Always mention which file your answer is based on.
Give citation after important points using:
(Source: filename, Page: page number, Chunk: chunk id)

Previous Chat:
{history_text}

Research Context:
{context}

User Question:
{query}

Now give a clear research-focused answer.
"""

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.2,
            max_tokens=1500
        )

        return response.choices[0].message.content

    except Exception as e:
        return f"Groq API Error: {str(e)}"
