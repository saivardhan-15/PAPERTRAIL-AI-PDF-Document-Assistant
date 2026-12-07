# AI PDF Knowledge Assistant

A beginner-friendly Retrieval-Augmented Generation (RAG) project.

## What it does

1. Upload a PDF through FastAPI.
2. Extract text page by page with PyMuPDF.
3. Split text into overlapping chunks.
4. Generate embeddings locally with Sentence Transformers.
5. Store chunks, vectors and metadata in persistent ChromaDB.
6. Embed a question and retrieve relevant chunks.
7. Send the question plus retrieved context to the selected Gemini or Groq model.
8. Return an answer and source metadata.

## Requirements

- Python 3.10 or newer
- A Gemini or Groq API key
- Internet access on first run to download the embedding model and call the selected provider
- On Windows, use standard CPython; this setup was tested with CPython 3.11.9.

## Setup (Windows PowerShell)

```powershell
cd ai_pdf_assistant

$python311 = "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe"
& $python311 -m venv .venv-py311
.\.venv-py311\Scripts\Activate.ps1

pip install -r requirements.txt

if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Open `.env` and set credentials for at least one provider. Gemini is configured with
`GEMINI_API_KEY` and `GEMINI_MODEL`; Groq uses `GROQ_API_KEY` and `GROQ_MODEL`.
Set `CHROMA_PATH=./data/chroma_db_py311`. Keep API keys private. The existing `data/chroma_db` may have been created by a newer
ChromaDB version; leave it untouched and re-upload PDFs into the new database.

The sample defaults to `gemini-2.5-flash`. Model availability and pricing depend on your
provider account; set each model ID to one enabled for your account. The application does
not automatically switch providers or models.

## Run the API

```powershell
python -m uvicorn app.main:app --reload
```

Open the application UI at:

- http://127.0.0.1:8000

The interactive API reference is available at http://127.0.0.1:8000/docs.

The chat UI renders model Markdown replies with locally served `markdown-it` and sanitizes
the generated HTML with DOMPurify. These browser assets are included in the project, so
Node.js is not needed to run the application.

## Test the project

### 1. Upload a PDF in the UI

- Open the application URL and choose or drop a text-based PDF.
- Select **Upload and index PDF**.
- A successful upload shows the filename, pages read and chunks stored.

### 2. Ask a question

- Enter a question in the assistant panel, or choose one of the suggested prompts.
- Answers include source filenames and page references when available.

### 3. Check stored chunks

The UI shows the indexed chunk count. You can also open `GET /stats` in `/docs`.

## Important concepts

- Chunking: splitting long text into manageable pieces.
- Overlap: repeating a small portion between neighboring chunks to preserve boundary context.
- Embedding: representing text as a numerical vector.
- Vector database: storing vectors and metadata and searching for similar vectors.
- Retrieval: finding chunks relevant to a question.
- RAG: supplying retrieved information to an LLM so it can answer using your documents.

## Learning notes and limitations

- The sample uses character-based chunking to keep the first implementation easy to understand.
  Production systems should consider token-aware or semantic chunking.
- The local Sentence Transformers model is used for embeddings. Gemini and Groq are supported
  for answer generation; the UI lets you select a configured provider and model.
- Keep the same embedding model for indexing and querying. Changing it requires re-embedding stored documents.
- Scanned/image-only PDFs need OCR; this starter project reports when no extractable text is found.
- This demo does not implement user accounts, per-user document isolation, file-size limits,
  rate limiting, deletion, or production-grade observability. Add those before exposing it publicly.
- Do not upload confidential company documents or credentials to a personal project without authorization.
