
import os
import io
import csv
import hashlib

import streamlit as st
import numpy as np
import pandas as pd
import faiss

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from openai import OpenAI


# =========================================================
# 1. APPLICATION CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Telecom KPI Intelligence Assistant",
    page_icon="📡",
    layout="wide"
)

st.title("📡 Telecom KPI Intelligence Assistant")

st.caption(
    "Document and structured-data Retrieval Augmented Generation"
)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 140
CHUNK_OVERLAP = 25

TABLE_ROWS_PER_GROUP = 5
MAX_TABLE_ROWS = 20000


# =========================================================
# 2. LOAD EMBEDDING MODEL
# =========================================================

@st.cache_resource
def load_embedding_model():

    return SentenceTransformer(EMBEDDING_MODEL)


try:
    model = load_embedding_model()

except Exception as e:
    st.error(f"Could not load embedding model: {e}")
    st.stop()


# =========================================================
# 3. TEXT CHUNKING
# =========================================================

def split_text(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):

    words = str(text).split()

    chunks = []

    if not words:
        return chunks

    start = 0

    while start < len(words):

        end = min(
            start + chunk_size,
            len(words)
        )

        chunk = " ".join(
            words[start:end]
        ).strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(words):
            break

        start = end - overlap

    return chunks


# =========================================================
# 4. STRUCTURED DATA CONVERSION
# =========================================================

def dataframe_to_documents(
    dataframe,
    source,
    location_prefix
):

    documents = []

    if dataframe.empty:
        return documents

    dataframe = dataframe.fillna("").astype(str)

    # Process the table in small groups.
    # Each group retains its original row range.

    for start in range(
        0,
        len(dataframe),
        TABLE_ROWS_PER_GROUP
    ):

        end = min(
            start + TABLE_ROWS_PER_GROUP,
            len(dataframe)
        )

        group = dataframe.iloc[start:end]

        row_texts = []

        for row_index, row in group.iterrows():

            # Include column names with every value.
            # This helps RAG understand what each value means.

            fields = []

            for column, value in row.items():

                value = str(value).strip()

                if value:
                    fields.append(
                        f"{column}: {value}"
                    )

            if fields:

                row_number = row_index + 2

                row_texts.append(
                    f"Record row {row_number}. "
                    + ". ".join(fields)
                )

        if row_texts:

            documents.append({
                "source": source,
                "location": (
                    f"{location_prefix}, "
                    f"rows {start + 2}-{end + 1}"
                ),
                "text": "\n".join(row_texts)
            })

    return documents


# =========================================================
# 5. EXTRACT PDF, TXT, CSV AND EXCEL DOCUMENTS
# =========================================================

def extract_document(uploaded_file):

    filename = uploaded_file.name
    extension = os.path.splitext(filename)[1].lower()

    raw_data = uploaded_file.getvalue()

    documents = []

    # ---------------- PDF ----------------

    if extension == ".pdf":

        reader = PdfReader(
            io.BytesIO(raw_data)
        )

        for page_number, page in enumerate(
            reader.pages,
            start=1
        ):

            text = page.extract_text() or ""

            if text.strip():

                documents.append({
                    "source": filename,
                    "location": f"Page {page_number}",
                    "text": text.strip()
                })

    # ---------------- TXT ----------------

    elif extension == ".txt":

        text = raw_data.decode(
            "utf-8",
            errors="ignore"
        )

        if text.strip():

            documents.append({
                "source": filename,
                "location": "Text document",
                "text": text.strip()
            })

    # ---------------- CSV ----------------

    elif extension == ".csv":

        try:

            dataframe = pd.read_csv(
                io.BytesIO(raw_data),
                dtype=str,
                keep_default_na=False,
                encoding="utf-8-sig"
            )

        except UnicodeDecodeError:

            dataframe = pd.read_csv(
                io.BytesIO(raw_data),
                dtype=str,
                keep_default_na=False,
                encoding="latin-1"
            )

        if len(dataframe) > MAX_TABLE_ROWS:

            st.warning(
                f"{filename}: Only the first "
                f"{MAX_TABLE_ROWS} rows will be indexed."
            )

            dataframe = dataframe.head(MAX_TABLE_ROWS)

        documents.extend(
            dataframe_to_documents(
                dataframe,
                filename,
                "CSV data"
            )
        )

    # ---------------- EXCEL ----------------

    elif extension in [".xlsx", ".xls"]:

        excel_file = pd.ExcelFile(
            io.BytesIO(raw_data)
        )

        for sheet_name in excel_file.sheet_names:

            dataframe = pd.read_excel(
                excel_file,
                sheet_name=sheet_name,
                dtype=str
            )

            if len(dataframe) > MAX_TABLE_ROWS:

                st.warning(
                    f"{filename}, sheet {sheet_name}: "
                    f"Only the first {MAX_TABLE_ROWS} rows "
                    f"will be indexed."
                )

                dataframe = dataframe.head(MAX_TABLE_ROWS)

            documents.extend(
                dataframe_to_documents(
                    dataframe,
                    filename,
                    f"Sheet: {sheet_name}"
                )
            )

    return documents


# =========================================================
# 6. BUILD FAISS VECTOR DATABASE
# =========================================================

def build_vector_database(documents):

    all_chunks = []
    all_metadata = []

    for document in documents:

        chunks = split_text(
            document["text"]
        )

        for chunk_number, chunk in enumerate(
            chunks,
            start=1
        ):

            all_chunks.append(chunk)

            all_metadata.append({
                "source": document["source"],
                "location": document["location"],
                "chunk_id": chunk_number
            })

    if not all_chunks:

        raise ValueError(
            "No readable text or table data was found."
        )

    embeddings = model.encode(
        all_chunks,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    embeddings = np.asarray(
        embeddings,
        dtype="float32"
    )

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index, all_chunks, all_metadata


# =========================================================
# 7. RETRIEVE RELEVANT DOCUMENTS
# =========================================================

def retrieve_documents(
    question,
    index,
    chunks,
    metadata,
    top_k=4
):

    if index.ntotal == 0:
        return []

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
        min(top_k, index.ntotal)
    )

    results = []

    for score, idx in zip(
        scores[0],
        indices[0]
    ):

        if idx == -1:
            continue

        results.append({
            "text": chunks[idx],
            "source": metadata[idx]["source"],
            "location": metadata[idx]["location"],
            "chunk_id": metadata[idx]["chunk_id"],
            "score": float(score)
        })

    return results


# =========================================================
# 8. OPENROUTER CONFIGURATION
# =========================================================

def get_llm_client():

    api_key = None

    # First try Streamlit Cloud or local Streamlit Secrets.

    try:
        api_key = st.secrets.get(
            "OPENROUTER_API_KEY",
            None
        )
    except Exception:
        pass

    # Environment variable is the fallback.

    if not api_key:

        api_key = os.getenv(
            "OPENROUTER_API_KEY"
        )

    if not api_key:

        raise ValueError(
            "OPENROUTER_API_KEY is missing. "
            "Configure it in Streamlit Secrets."
        )

    return OpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1"
    )


def get_llm_model():

    try:

        return st.secrets.get(
            "OPENROUTER_MODEL",
            "openai/gpt-4o-mini"
        )

    except Exception:

        return os.getenv(
            "OPENROUTER_MODEL",
            "openai/gpt-4o-mini"
        )


# =========================================================
# 9. GENERATE GROUNDED ANSWER
# =========================================================

def generate_answer(
    question,
    retrieved_docs
):

    if not retrieved_docs:

        return (
            "I could not retrieve relevant information "
            "from the current knowledge base. "
            "Please upload a relevant document or dataset."
        )

    context_parts = []

    for index, doc in enumerate(
        retrieved_docs,
        start=1
    ):

        context_parts.append(
            f"""
[S{index}]
Source: {doc['source']}
Location: {doc['location']}
Evidence:
{doc['text']}
"""
        )

    context = "\n\n".join(context_parts)

    system_prompt = """
You are a Telecom KPI Intelligence Assistant.

Your task is to answer questions using the supplied evidence.

STRICT RULES:

1. Use retrieved evidence as the source of document-specific facts.
2. Never invent KPI measurements, thresholds, network events,
   source documents, or RCA conclusions.
3. Cite important claims using the supplied labels, such as [S1].
4. If evidence is insufficient, explicitly say so.
5. Separate document-supported facts from possible hypotheses.
6. Never present a hypothesis as a confirmed root cause.
7. Explain telecom concepts in clear technical language.
8. Do not claim that a KPI was measured unless the evidence
   contains that measurement.
9. If the user asks about a particular cell, time, or KPI,
   use only matching evidence where available.
10. If evidence does not answer the question, say what
    additional information is needed.
"""

    user_prompt = f"""
RETRIEVED EVIDENCE:

{context}

USER QUESTION:

{question}

Please structure your response as:

1. Direct Answer
2. Evidence from Knowledge Base
3. Possible Explanations (only if relevant)
4. Missing Information / Limitations

Cite evidence using [S1], [S2], etc.
Do not invent citations.
"""

    client = get_llm_client()

    response = client.chat.completions.create(
        model=get_llm_model(),
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        temperature=0.1
    )

    answer = response.choices[0].message.content

    return answer or "The model returned an empty answer."


# =========================================================
# 10. SESSION STATE
# =========================================================

if "ready" not in st.session_state:
    st.session_state.ready = False

if "index" not in st.session_state:
    st.session_state.index = None

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "metadata" not in st.session_state:
    st.session_state.metadata = []

if "last_answer" not in st.session_state:
    st.session_state.last_answer = None

if "last_sources" not in st.session_state:
    st.session_state.last_sources = []


# =========================================================
# 11. SIDEBAR - KNOWLEDGE BASE
# =========================================================

st.sidebar.header("📂 Knowledge Base")

st.sidebar.caption(
    "Upload PDF, TXT, CSV or Excel documents."
)

uploaded_files = st.sidebar.file_uploader(
    "Upload your knowledge files",
    type=["pdf", "txt", "csv", "xlsx", "xls"],
    accept_multiple_files=True
)

if st.sidebar.button(
    "Build Knowledge Base",
    use_container_width=True
):

    if uploaded_files:

        documents = []

        try:

            with st.spinner(
                "Extracting and processing your documents..."
            ):

                for uploaded_file in uploaded_files:

                    extracted = extract_document(
                        uploaded_file
                    )

                    documents.extend(extracted)

                if not documents:

                    raise ValueError(
                        "No readable content was extracted."
                    )

                index, chunks, metadata = (
                    build_vector_database(documents)
                )

                # Replace the existing knowledge base
                # only after successful processing.

                st.session_state.index = index
                st.session_state.chunks = chunks
                st.session_state.metadata = metadata
                st.session_state.ready = True

                st.session_state.last_answer = None
                st.session_state.last_sources = []

            st.sidebar.success(
                f"Knowledge base built successfully: "
                f"{len(chunks)} chunks."
            )

        except Exception as e:

            st.sidebar.error(
                f"Knowledge-base error: {e}"
            )

    else:

        st.sidebar.warning(
            "Please upload at least one file."
        )


# =========================================================
# 12. LOAD DEFAULT KNOWLEDGE BASE
# =========================================================

if not st.session_state.ready:

    default_file = "data/telecom_knowledge.txt"

    if os.path.exists(default_file):

        try:

            with open(
                default_file,
                "r",
                encoding="utf-8"
            ) as file:

                default_text = file.read()

            default_documents = [{
                "source": default_file,
                "location": "Default knowledge base",
                "text": default_text
            }]

            index, chunks, metadata = (
                build_vector_database(default_documents)
            )

            st.session_state.index = index
            st.session_state.chunks = chunks
            st.session_state.metadata = metadata
            st.session_state.ready = True

        except Exception as e:

            st.error(
                f"Could not load default knowledge base: {e}"
            )


# =========================================================
# 13. DISPLAY KNOWLEDGE BASE STATUS
# =========================================================

if st.session_state.ready:

    st.success(
        f"Knowledge base is ready | "
        f"{len(st.session_state.chunks)} chunks indexed"
    )

    unique_sources = sorted(
        set(
            item["source"]
            for item in st.session_state.metadata
        )
    )

    with st.expander("View indexed documents"):

        for source in unique_sources:
            st.write(f"📄 {source}")

    st.divider()


# =========================================================
# 14. ASK QUESTIONS
# =========================================================

if st.session_state.ready:

    st.subheader("🤖 Ask your Telecom Question")

    question = st.text_input(
        "Enter your question",
        placeholder=(
            "Why does DL throughput decrease when SINR drops?"
        )
    )

    col1, col2 = st.columns([2, 1])

    with col1:

        top_k = st.slider(
            "Number of retrieved chunks",
            min_value=1,
            max_value=10,
            value=4
        )

    with col2:

        st.metric(
            "Indexed chunks",
            len(st.session_state.chunks)
        )

    if st.button(
        "Generate Answer",
        type="primary"
    ):

        if not question.strip():

            st.warning(
                "Please enter a question."
            )

        else:

            try:

                with st.spinner(
                    "Searching knowledge base and generating answer..."
                ):

                    retrieved_docs = retrieve_documents(
                        question,
                        st.session_state.index,
                        st.session_state.chunks,
                        st.session_state.metadata,
                        top_k
                    )

                    answer = generate_answer(
                        question,
                        retrieved_docs
                    )

                    st.session_state.last_answer = answer
                    st.session_state.last_sources = retrieved_docs

            except Exception as e:

                st.error(
                    f"Application error: {e}"
                )

    # Display the most recent answer.

    if st.session_state.last_answer:

        st.subheader("🤖 AI Answer")

        st.markdown(
            st.session_state.last_answer
        )

        st.subheader("📚 Retrieved Evidence")

        for i, doc in enumerate(
            st.session_state.last_sources,
            start=1
        ):

            with st.expander(
                f"[S{i}] {doc['source']} | "
                f"{doc['location']}"
            ):

                st.write(doc["text"])

                st.caption(
                    f"Chunk ID: {doc['chunk_id']} | "
                    f"Cosine similarity: {doc['score']:.3f}"
                )

else:

    st.info(
        "Upload documents or add a default knowledge file "
        "to build your knowledge base."
    )


# =========================================================
# 15. FOOTER
# =========================================================

st.divider()

st.caption(
    "Telecom KPI Intelligence Assistant | "
    "Powered by Streamlit, FAISS, Sentence Transformers "
    "and OpenRouter"
)
