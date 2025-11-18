import datetime

def make_pdf(lines, path="note.pdf"):
    # Simple single-page PDF writer (Helvetica 12)
    # Page size 612x792 (Letter)
    contents = []
    y = 760
    leading = 16
    for line in lines:
        safe = line.replace("(", "[" ).replace(")", "]")  # parentheses can be used but keep simple
        contents.append(f"BT /F1 12 Tf 72 {y} Td ({safe}) Tj ET")
        y -= leading
        if y < 72:
            break
    stream = "\n".join(contents)
    stream_bytes = stream.encode("latin-1", errors="ignore")
    length = len(stream_bytes)

    objects = []
    objects.append("1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj")
    objects.append("2 0 obj << /Type /Pages /Count 1 /Kids [3 0 R] >> endobj")
    objects.append("3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj")
    objects.append(f"4 0 obj << /Length {length} >> stream\n{stream}\nendstream endobj")
    objects.append("5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj")

    offsets = []
    pdf_parts = ["%PDF-1.4"]
    for obj in objects:
        offsets.append(sum(len(p) + 1 for p in pdf_parts))
        pdf_parts.append(obj)
    xref_offset = sum(len(p) + 1 for p in pdf_parts)

    xref = ["xref", f"0 {len(objects)+1}", "0000000000 65535 f "]
    for off in offsets:
        xref.append(f"{off:010d} 00000 n ")

    trailer = [
        "trailer",
        f"<< /Size {len(objects)+1} /Root 1 0 R >>",
        "startxref",
        str(xref_offset),
        "%%EOF",
    ]

    pdf_parts.extend(xref)
    pdf_parts.extend(trailer)

    with open(path, "wb") as f:
        f.write("\n".join(pdf_parts).encode("latin-1", errors="ignore"))


def main():
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "FYP Handbook RAG Pipeline Note",
        f"Generated: {now}",
        "Chunking: ~320 words, 25% overlap, per-page extraction with page metadata.",
        "Model: all-MiniLM-L6-v2 (SentenceTransformer), FAISS IndexFlatIP.",
        "Retrieval: top_k=5, cosine similarity; threshold=0.25 drop to fallback.",
        "Prompt: Answer only from context; cite pages as (p. X); admit unknowns.",
        "UI: Streamlit text box + Ask button; expandable sources with scores.",
        "Generation: Gemini 2.5 Flash via GEMINI_API_KEY (optional).",
        "To validate: run ingest.py then streamlit run app.py.",
        "Screenshots: add two Q&A runs with cited pages (placeholder).",
    ]
    make_pdf(lines)


if __name__ == "__main__":
    main()
