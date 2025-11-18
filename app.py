import json
import os
from typing import List, Dict, Tuple
import dotenv
dotenv.load_dotenv()
import faiss
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K = 5
SIM_THRESHOLD = 0.25
DATA_DIR = "data"
INDEX_PATH = os.path.join(DATA_DIR, "index.faiss")
CHUNKS_PATH = os.path.join(DATA_DIR, "chunks.jsonl")
PROMPT_TEMPLATE = (
    "You are a handbook assistant. Answer ONLY from the context. "
    "Cite page numbers like (p. X). If unsure, say you don't know.\n"
    "Question: {user_question}\n\nContext:\n{top_chunks_text}\n"
)


@st.cache_resource(show_spinner=False)
def load_encoder():
    return SentenceTransformer(MODEL_NAME)


@st.cache_resource(show_spinner=False)
def load_index():
    if not os.path.exists(INDEX_PATH) or not os.path.exists(CHUNKS_PATH):
        raise FileNotFoundError("Run ingest.py to build the index first.")
    index = faiss.read_index(INDEX_PATH)
    chunks: List[Dict] = []
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))
    return index, chunks


def embed(texts: List[str], encoder: SentenceTransformer) -> np.ndarray:
    return encoder.encode(texts, convert_to_numpy=True, normalize_embeddings=True)


def retrieve(query: str, index, chunks: List[Dict], encoder) -> Tuple[List[Dict], float]:
    q_emb = embed([query], encoder)
    scores, idx = index.search(q_emb, TOP_K)
    matches = []
    for rank, (i, score) in enumerate(zip(idx[0], scores[0])):
        if i == -1:
            continue
        match = chunks[i].copy()
        match["score"] = float(score)
        match["rank"] = rank + 1
        matches.append(match)
    max_score = max((m["score"] for m in matches), default=0.0)
    return matches, max_score


def format_context(chunks: List[Dict]) -> str:
    parts = []
    for c in chunks:
        parts.append(f"[p.{c['page']}] {c['text']}")
    return "\n\n".join(parts)


def call_gemini(prompt: str) -> str:
    env = dotenv.dotenv_values()  # read .env file
    api_key = env.get("GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "(Set GEMINI_API_KEY to use Gemini. No generation run.)\n" + prompt
    import google.generativeai as genai  # type: ignore

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-2.5-flash")
    resp = model.generate_content(prompt)
    return resp.text or ""


def answer_question(question: str, matches: List[Dict], threshold: float) -> str:
    if not question.strip():
        return "Please enter a question about the FYP handbook."
    if not matches:
        return "I don't have that in the handbook."
    max_score = max(m["score"] for m in matches)
    if max_score < threshold:
        return "I don't have that in the handbook."
    context = format_context(matches)
    prompt = PROMPT_TEMPLATE.format(user_question=question, top_chunks_text=context)
    return call_gemini(prompt)


st.set_page_config(page_title="FYP Handbook Assistant", layout="wide")
st.title("FYP Handbook Assistant")

st.write("Ask questions about the BS FYP Handbook 2023. Answers include page references.")

encoder = load_encoder()
index, chunks = load_index()

query = st.text_input("Your question", value="")
threshold = st.slider("Similarity threshold", 0.0, 1.0, SIM_THRESHOLD, 0.01)

if st.button("Ask"):
    matches, _ = retrieve(query, index, chunks, encoder)
    answer = answer_question(query, matches, threshold)
    st.markdown("### Answer")
    st.write(answer)

    with st.expander("Sources (page refs)"):
        for m in matches:
            st.write(f"Rank {m['rank']} | p.{m['page']} | score={m['score']:.3f} | {m.get('section_hint','')}")
            st.write(m["text"])
