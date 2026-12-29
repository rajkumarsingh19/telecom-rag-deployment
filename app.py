
import os
import io
import streamlit as st
import numpy as np
import faiss

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from openai import OpenAI


# -----------------------------------------
# 1. Application configuration
# -----------------------------------------

st.set_page_config(
    page_title="Telecom RAG Assistant",
    page_icon="📡",
    layout="wide"
)

st.title("📡 Telecom KPI Intelligence Assistant")
st.caption("Document-based Retrieval Augmented Generation")


# -----------------------------------------
# 2. Load embedding model
# -----------------------------------------

@st.cache_resource
def load_embedding_model():

    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )


model = load_embedding_model()


# -----------------------------------------
# 3. Read uploaded documents
# -----------------------------------------

def extract_text(uploaded_file):

    filename = uploaded_file.name.lower()

    if filename.endswith(".pdf"):

        reader = PdfReader(
            io.BytesIO(uploaded_file.getvalue())
        )

        text = "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    elif filename.endswith(".txt"):

        text = uploaded_file.getvalue().decode(
            "utf-8",
            errors="ignore"
        )

    else:
        return ""

    return text.strip()


# -----------------------------------------
# 4. Text chunking
# -----------------------------------------

def split_text(text, chunk_size=900, overlap=150):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# -----------------------------------------
# 5. Build FAISS vector database
# -----------------------------------------

def build_vector_database(documents):

    all_chunks = []
    all_sources = []

    for filename, text in documents:

        chunks = split_text(text)

        for chunk in chunks:

            all_chunks.append(chunk)
            all_sources.append(filename)

    if not all_chunks:
        raise ValueError("No readable text found.")

    embeddings = model.encode(
        all_chunks,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype="float32"
    )

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index, all_chunks, all_sources


# -----------------------------------------
# 6. Retrieve relevant chunks
# -----------------------------------------

def retrieve_documents(question, index, chunks, sources, top_k=4):

    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    )

    scores, indices = index.search(
        query_embedding,
        min(top_k, len(chunks))
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        results.append({
            "text": chunks[idx],
            "source": sources[idx],
            "score": float(score)
        })

    return results


# -----------------------------------------
# 7. Connect to OpenRouter
# -----------------------------------------

def get_llm_client():

    api_key = st.secrets.get(
        "OPENROUTER_API_KEY",
        os.getenv("OPENROUTER_API_KEY", "")
    )

    if not api_key:
        raise ValueError(
            "Please configure OPENROUTER_API_KEY."
        )

    return OpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1"
    )


# -----------------------------------------
# 8. Generate grounded answer
# -----------------------------------------

def generate_answer(question, retrieved_docs):

    context = "\n\n".join(
        [
            f"Source: {doc['source']}\n{doc['text']}"
            for doc in retrieved_docs
        ]
    )

    prompt = f"""
You are a Telecom Network KPI Intelligence Assistant.

Answer the user's question using the retrieved context.

Rules:
1. Use the supplied context as your primary evidence.
2. Do not invent network measurements or facts.
3. If information is missing, explicitly say so.
4. Separate established facts from possible hypotheses.
5. Explain technical concepts in simple language.
6. Mention relevant source documents.

Retrieved Context:
{context}

User Question:
{question}

Provide a clear and structured answer.
"""

    client = get_llm_client()

    llm_model = st.secrets.get(
        "OPENROUTER_MODEL",
        "openai/gpt-4o-mini"
    )

    response = client.chat.completions.create(
        model=llm_model,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful telecom RAG assistant."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2
    )

    return response.choices[0].message.content


# -----------------------------------------
# 9. Sidebar - Document upload
# -----------------------------------------

st.sidebar.header("📂 Knowledge Base")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF or TXT documents",
    type=["pdf", "txt"],
    accept_multiple_files=True
)

if st.sidebar.button("Build Knowledge Base"):

    documents = []

    if uploaded_files:

        with st.spinner("Processing documents..."):

            for file in uploaded_files:

                extracted = extract_text(file)

                if extracted:
                    documents.append(
                        (file.name, extracted)
                    )

            if documents:

                index, chunks, sources = (
                    build_vector_database(documents)
                )

                st.session_state.index = index
                st.session_state.chunks = chunks
                st.session_state.sources = sources

                st.session_state.ready = True

                st.sidebar.success(
                    f"Indexed {len(chunks)} chunks."
                )

            else:

                st.sidebar.error(
                    "No readable document content found."
                )

    else:
        st.sidebar.warning("Upload at least one document.")


# -----------------------------------------
# 10. Load default knowledge base
# -----------------------------------------

if "ready" not in st.session_state:

    default_file = "data/telecom_knowledge.txt"

    if os.path.exists(default_file):

        with open(default_file, "r", encoding="utf-8") as f:

            default_text = f.read()

        index, chunks, sources = build_vector_database(
            [(default_file, default_text)]
        )

        st.session_state.index = index
        st.session_state.chunks = chunks
        st.session_state.sources = sources

        st.session_state.ready = True


# -----------------------------------------
# 11. Ask questions
# -----------------------------------------

if st.session_state.get("ready", False):

    st.success("Knowledge base is ready.")

    question = st.text_input(
        "Ask a telecom network question:",
        placeholder="Why does DL throughput decrease when SINR drops?"
    )

    top_k = st.slider(
        "Number of retrieved chunks",
        min_value=1,
        max_value=8,
        value=4
    )

    if st.button("Generate Answer"):

        if question.strip():

            with st.spinner(
                "Retrieving knowledge and generating answer..."
            ):

                try:

                    retrieved_docs = retrieve_documents(
                        question,
                        st.session_state.index,
                        st.session_state.chunks,
                        st.session_state.sources,
                        top_k
                    )

                    answer = generate_answer(
                        question,
                        retrieved_docs
                    )

                    st.subheader("🤖 AI Answer")

                    st.markdown(answer)

                    st.subheader("📚 Retrieved Sources")

                    for i, doc in enumerate(
                        retrieved_docs,
                        start=1
                    ):

                        with st.expander(
                            f"Source {i}: {doc['source']}"
                        ):

                            st.write(doc["text"])

                            st.caption(
                                f"Similarity score: {doc['score']:.3f}"
                            )

                except Exception as e:

                    st.error(f"Application error: {e}")

        else:

            st.warning("Please enter a question.")

else:

    st.info("Build your knowledge base to get started.")

