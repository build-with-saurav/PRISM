import streamlit as st

from utils import (
    process_uploaded_pdfs,
    chunk_documents,
    load_embedding_model,
    create_faiss_index,
    search_similar_chunks,
    generate_groq_response,
    extract_paper_titles
)


st.set_page_config(
    page_title="PRISM",
    page_icon="🔬",
    layout="wide"
)

st.markdown("""
<style>
    .main {
        background-color: #f8fafc;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }

    .prism-title {
        font-size: 3rem;
        font-weight: 800;
        color: #1e293b;
        margin-bottom: 0;
    }

    .prism-subtitle {
        font-size: 1.2rem;
        color: #475569;
        margin-top: 0.3rem;
        margin-bottom: 1.5rem;
    }

    .hero-box {
        padding: 1.5rem;
        border-radius: 16px;
        background: linear-gradient(135deg, #0f172a, #1e293b);
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.18);
    }

    .feature-card {
        padding: 1rem;
        border-radius: 14px;
        background-color: white;
        border: 1px solid #e2e8f0;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.08);
        margin-bottom: 1rem;
    }

    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        border: none;
        background-color: #2563eb;
        color: white;
    }

    .stDownloadButton > button {
        border-radius: 10px;
        font-weight: 600;
        background-color: #16a34a;
        color: white;
        border: none;
    }

    section[data-testid="stSidebar"] {
        background-color: #0f172a;
    }

    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p {
    	color: white;
    }
    	
</style>
""", unsafe_allow_html=True)


st.markdown('<h1 class="prism-title">🔬 PRISM</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="prism-subtitle">Paper Retrieval and Intelligent Summarization Model</p>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="hero-box">
    <h3>AI-powered Research Paper Assistant</h3>
    <p>
        Upload research papers, retrieve relevant context using semantic search,
        and generate citation-based answers using Groq, FAISS, and Sentence Transformers.
    </p>
</div>
""", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="feature-card">
        <h4>📄 Multi-PDF RAG</h4>
        <p>Upload and analyze multiple research papers together.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="feature-card">
        <h4>🔎 Semantic Search</h4>
        <p>Uses Sentence Transformers and FAISS for fast retrieval.</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="feature-card">
        <h4>🧠 Research Modes</h4>
        <p>Summaries, methodology, gaps, novelty, and reviewer comments.</p>
    </div>
    """, unsafe_allow_html=True)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "chunks" not in st.session_state:
    st.session_state.chunks = None

if "index" not in st.session_state:
    st.session_state.index = None

if "embedding_model" not in st.session_state:
    st.session_state.embedding_model = None

if "paper_titles" not in st.session_state:
    st.session_state.paper_titles = {}


try:
    GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
except Exception:
    GROQ_API_KEY = None


if not GROQ_API_KEY:
    st.error("Groq API key missing. Add it inside `.streamlit/secrets.toml`.")
    st.stop()


with st.sidebar:
    st.markdown("## 📄 Research Workspace")

    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    mode = st.selectbox(
        "Research Mode",
        [
            "Summarize paper",
            "Extract methodology",
            "Extract limitations",
            "Extract future scope",
            "Extract research gap",
            "Estimate novelty",
            "Extract contributions",
            "Generate related work summary",
            "Generate reviewer comments",
            "Compare multiple papers",
            "Custom question answering"
        ]
    )

    top_k = st.slider(
        "Source chunks to retrieve",
        min_value=3,
        max_value=10,
        value=5
    )

    process_btn = st.button("Process PDFs")
    clear_btn = st.button("Clear Chat History")


if clear_btn:
    st.session_state.chat_history = []
    st.success("Chat history cleared.")


if process_btn:
    if not uploaded_files:
        st.warning("Please upload at least one PDF.")
    else:
        with st.spinner("Processing PDFs and creating FAISS index..."):
            documents = process_uploaded_pdfs(uploaded_files)

            if not documents:
                st.error("No readable text found. The PDFs may be scanned or empty.")
                st.stop()

            paper_titles = extract_paper_titles(documents)
            st.session_state.paper_titles = paper_titles

            chunks = chunk_documents(documents)

            embedding_model = load_embedding_model()
            index = create_faiss_index(chunks, embedding_model)

            st.session_state.chunks = chunks
            st.session_state.index = index
            st.session_state.embedding_model = embedding_model

        st.success(
            f"Processed {len(uploaded_files)} PDF(s) and created {len(chunks)} text chunks."
        )


st.divider()


if st.session_state.chunks is None:
    st.info("Upload and process PDFs to start using PRISM.")
    st.stop()


available_sources = sorted(
    list(set([chunk["source"] for chunk in st.session_state.chunks]))
)

selected_source = st.selectbox(
    "Select paper for analysis",
    ["All PDFs"] + available_sources
)


if st.session_state.paper_titles:
    with st.expander("📚 Detected Paper Titles"):
        for source, title in st.session_state.paper_titles.items():
            st.write(f"**{source}**: {title}")


default_queries = {
    "Summarize paper": "Summarize the uploaded research paper.",
    "Extract methodology": "Extract the methodology used in the paper.",
    "Extract limitations": "What are the limitations of this research?",
    "Extract future scope": "What is the future scope of this research?",
    "Extract research gap": "What research gap does this paper address?",
    "Estimate novelty": "Estimate the novelty of this paper and justify it.",
    "Extract contributions": "What are the main contributions of this paper?",
    "Generate related work summary": "Summarize the related work and compare it with this paper.",
    "Generate reviewer comments": "Generate reviewer comments for this paper.",
    "Compare multiple papers": "Compare the uploaded research papers.",
    "Custom question answering": ""
}


query = st.text_area(
    "Ask PRISM",
    value=default_queries.get(mode, ""),
    height=120
)


if st.button("Generate Response"):
    if not query.strip():
        st.warning("Please enter a question.")
        st.stop()

    with st.spinner("Retrieving context and generating Groq response..."):
        retrieved_chunks = search_similar_chunks(
            query=query,
            index=st.session_state.index,
            chunks=st.session_state.chunks,
            embedding_model=st.session_state.embedding_model,
            top_k=top_k,
            selected_source=selected_source
        )

        if not retrieved_chunks:
            st.error("No relevant chunks found. Try another question or process PDFs again.")
            st.stop()

        response = generate_groq_response(
            api_key=GROQ_API_KEY,
            query=query,
            mode=mode,
            retrieved_chunks=retrieved_chunks,
            chat_history=st.session_state.chat_history
        )

        st.session_state.chat_history.append({
            "user": query,
            "assistant": response
        })

    st.subheader("🧠 PRISM Response")
    st.write(response)

    st.download_button(
        label="⬇️ Download Response",
        data=response,
        file_name="prism_response.txt",
        mime="text/plain"
    )

    with st.expander("📌 Source Chunks Used"):
        for item in retrieved_chunks:
            st.markdown(
                f"**Source:** `{item['source']}` | "
                f"**Page:** `{item['page']}` | "
                f"**Chunk:** `{item['chunk_id']}` | "
                f"**Similarity:** `{item['score']:.4f}`"
            )
            st.write(item["text"])
            st.divider()


st.divider()

st.subheader("💬 Chat History")

if st.session_state.chat_history:
    for chat in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(chat["user"])

        with st.chat_message("assistant"):
            st.write(chat["assistant"])
else:
    st.info("No chat history yet.")

st.markdown("""
<hr>
<div style="text-align:center; color:#64748b; font-size:14px;">
    Built with Python, Streamlit, FAISS, Sentence Transformers, and Groq API.
</div>
""", unsafe_allow_html=True)
