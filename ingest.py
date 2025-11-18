import json
import os
import re
from dataclasses import dataclass
from typing import List, Dict, Tuple

import numpy as np
from pypdf import PdfReader
from pdf2image import convert_from_path
import pytesseract
from sentence_transformers import SentenceTransformer
import faiss

DATA_DIR = "data"
PDF_PATH = "3. FYP-Handbook-2023.pdf"
MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE_WORDS = 320
OVERLAP_RATIO = 0.25  # 25% overlap
TOP_K = 5
SIM_THRESHOLD = 0.25


def ensure_data_dir() -> str:
    os.makedirs(DATA_DIR, exist_ok=True)
    return DATA_DIR


def normalize_text(text: str) -> str:
    text = text.replace("\r", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_pages(pdf_path: str) -> List[Tuple[int, str]]:
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append((i + 1, normalize_text(text)))
    return pages


def ocr_pages(pdf_path: str) -> List[Tuple[int, str]]:
    images = convert_from_path(pdf_path)
    results = []
    for i, img in enumerate(images):
        text = pytesseract.image_to_string(img)
        results.append((i + 1, normalize_text(text)))
    return results


def first_heading(text: str) -> str:
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    for line in lines:
        if len(line) < 8:
            continue
        if line.isupper():
            return line[:80]
        if re.match(r"^[A-Z][A-Za-z0-9 ,.\-]{3,}$", line) and line == line.title():
            return line[:80]
    return ""


def chunk_text(text: str, page: int, base_hint: str) -> List[Dict]:
    words = text.split()
    if not words:
        return []
    chunk_size = CHUNK_SIZE_WORDS
    overlap = max(1, int(chunk_size * OVERLAP_RATIO))
    step = chunk_size - overlap
    chunks = []
    chunk_id = 0
    for start in range(0, len(words), step):
        token_slice = words[start : start + chunk_size]
        if len(token_slice) < 30:
            continue
        chunk_text = " ".join(token_slice)
        chunks.append(
            {
                "id": f"p{page}_c{chunk_id}",
                "page": page,
                "section_hint": base_hint,
                "text": chunk_text,
            }
        )
        chunk_id += 1
    return chunks


@dataclass
class IndexArtifacts:
    index_path: str
    metadata_path: str
    embeddings_path: str


def build_index(chunks: List[Dict]) -> IndexArtifacts:
    model = SentenceTransformer(MODEL_NAME)
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    data_dir = ensure_data_dir()
    index_path = os.path.join(data_dir, "index.faiss")
    metadata_path = os.path.join(data_dir, "chunks.jsonl")
    embeddings_path = os.path.join(data_dir, "embeddings.npy")

    faiss.write_index(index, index_path)
    np.save(embeddings_path, embeddings)
    with open(metadata_path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")

    return IndexArtifacts(index_path, metadata_path, embeddings_path)


def ingest(pdf_path: str = PDF_PATH) -> IndexArtifacts:
    ensure_data_dir()
    pages = extract_pages(pdf_path)
    # If text is empty for most pages, fall back to OCR.
    empty_ratio = sum(1 for _, t in pages if not t) / max(1, len(pages))
    if empty_ratio > 0.4:
        pages = ocr_pages(pdf_path)
    all_chunks: List[Dict] = []
    for page_num, text in pages:
        heading = first_heading(text)
        page_chunks = chunk_text(text, page_num, heading)
        all_chunks.extend(page_chunks)
    if not all_chunks:
        raise RuntimeError("No text extracted; check the PDF path and content.")
    artifacts = build_index(all_chunks)
    print(f"Chunks: {len(all_chunks)} -> index saved to {artifacts.index_path}")
    return artifacts


if __name__ == "__main__":
    ingest()
