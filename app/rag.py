from pathlib import Path
from uuid import uuid4

import chromadb
import fitz
from sentence_transformers import SentenceTransformer

from app.config import (
    CHROMA_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K,
)

# Load the embedding model once when the application starts.
# The first run downloads the model; later runs use the local cache.
embedding_model = SentenceTransformer(EMBEDDING_MODEL)

# ChromaDB persists vectors on disk, so they remain after restarting the API.
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"description": "Chunks extracted from uploaded PDF files"}
)


def extract_pdf_pages(pdf_bytes: bytes) -> list[dict]:
    """Extract text page by page so we can preserve page metadata."""
    pages = []

    with fitz.open(stream=pdf_bytes, filetype="pdf") as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append({
                    "page": page_number,
                    "text": text
                })

    return pages


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into character-based chunks with a small overlap."""
    text = " ".join(text.split())

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        # Prefer ending at a word boundary.
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(end - overlap, start + 1)

    return chunks


def index_pdf(pdf_bytes: bytes, filename: str) -> dict:
    """Extract, chunk, embed and store one PDF in ChromaDB."""
    pages = extract_pdf_pages(pdf_bytes)

    if not pages:
        raise ValueError(
            "No readable text was found. This PDF may be scanned; "
            "OCR support would be needed for scanned documents."
        )

    documents = []
    metadatas = []
    ids = []

    for page_data in pages:
        page_chunks = chunk_text(page_data["text"])

        for chunk_index, chunk in enumerate(page_chunks):
            documents.append(chunk)
            metadatas.append({
                "source": filename,
                "page": page_data["page"],
                "chunk_index": chunk_index
            })
            ids.append(str(uuid4()))

    if not documents:
        raise ValueError("The PDF did not produce any text chunks.")

    # SentenceTransformer converts each chunk into a numerical vector.
    vectors = embedding_model.encode(
        documents,
        normalize_embeddings=True
    ).tolist()

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=vectors
    )

    return {
        "filename": filename,
        "pages_read": len(pages),
        "chunks_stored": len(documents)
    }


def retrieve_relevant_chunks(question: str, top_k: int = TOP_K) -> list[dict]:
    """Embed the question and retrieve the nearest document chunks."""
    query_vector = embedding_model.encode(
        [question],
        normalize_embeddings=True
    ).tolist()[0]

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, max(collection.count(), 1)),
        include=["documents", "metadatas", "distances"]
    )

    retrieved = []
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for document, metadata, distance in zip(documents, metadatas, distances):
        retrieved.append({
            "text": document,
            "source": metadata.get("source", "unknown"),
            "page": metadata.get("page", "unknown"),
            "distance": distance
        })

    return retrieved
