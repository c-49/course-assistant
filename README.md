# Course / Syllabus Assistant

A locally-running AI chatbot that lets you upload a course syllabus or any course document and ask questions about it. All inference runs on your own machine — no API keys, no cloud calls.

---

## What it is

The Course Assistant is a Retrieval-Augmented Generation (RAG) application built with Streamlit. You drop in one or more PDF or plain-text course documents — a syllabus plus lecture notes, for example — and the app indexes them into a local vector store. From that point on, every question you ask is answered strictly from the content of those documents, and retrieved context is tagged with the file it came from. If the answer isn't there, the bot says so rather than guessing.

---

## How it works

```
User uploads one or more PDF / TXT files
        │
        ▼
  Document Loader          (LangChain — PyPDFLoader / TextLoader, tagged with source filename)
        │
        ▼
   Text Splitter           (RecursiveCharacterTextSplitter, 500-token chunks)
        │
        ▼
   Embeddings              (HuggingFace all-MiniLM-L6-v2, runs locally)
        │
        ▼
  Vector Store             (ChromaDB, persisted to ./chroma_db/ — documents accumulate)
        │
  ── at query time ──
        │
        ▼
  Similarity Search        (top-4 most relevant chunks retrieved, from any loaded document)
        │
        ▼
  Prompt Assembly          (context labeled by source + last 3 chat exchanges + question)
        │
        ▼
     Llama 3               (via Ollama, running locally)
        │
        ▼
   Chat Response           (displayed in Streamlit UI)
```

The LLM is instructed to answer **only** from the retrieved context. If the answer is not in the document it responds with:

> "I don't know based on the provided document."

---

## Features

- **PDF and plain-text support** — upload `.pdf` or `.txt` files
- **Multi-document support** — select several files at once (or upload them across multiple sessions) and ask questions across all of them together
- **Source-tagged retrieval** — every indexed chunk remembers which file it came from, so the LLM's context is labeled by document
- **Local RAG pipeline** — documents are chunked, embedded, and stored in ChromaDB on your machine
- **Local LLM** — Llama 3 runs via Ollama; no internet connection or API key required after setup
- **Conversational memory** — the last 3 exchanges are included in every prompt so follow-up questions work naturally
- **Start fresh when you want to** — check "Replace existing documents" before processing to clear everything and index only the newly uploaded files; leave it unchecked to add to what's already loaded
- **Graceful "I don't know"** — the model is prompted to decline rather than hallucinate answers not in the document
- **Error resilience** — if Ollama is unreachable the chat shows a friendly message instead of crashing; if one file in a batch fails to process, the others are still indexed
- **Clean UI** — sidebar for upload and a list of active documents, main area for chat; no raw error text exposed to the user

---

## Project structure

```
course-assistant/
├── app.py              # Streamlit frontend and chat logic
├── rag.py              # RAG pipeline: ingestion, retrieval, prompting
├── requirements.txt    # Python dependencies
└── tests/
    ├── conftest.py     # Shared pytest fixtures (all external deps mocked)
    ├── test_rag.py     # Unit tests for RAGPipeline
    └── test_app.py     # UI tests via Streamlit AppTest
```

---

## Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.11+ | Earlier versions may work but are untested |
| [Ollama](https://ollama.com) | Latest | Must be installed and running |
| Llama 3 model | — | Pulled via Ollama (see below) |

---

## Quick start

The project ships with two task runners that expose the same commands — use whichever fits your OS.

### Windows (no extra tools needed)

```bash
python tasks.py dev        # first-time setup then launch the app
python tasks.py run        # start the app (after setup is done)
python tasks.py test       # run the test suite
python tasks.py test-v     # run tests with verbose output
python tasks.py clean      # delete the ChromaDB cache and build artefacts
```

Individual steps:

```bash
python tasks.py install    # pip install -r requirements.txt
python tasks.py model      # ollama pull llama3
python tasks.py setup      # install + model (no app launch)
```

See all commands at any time:

```bash
python tasks.py --help
```

### Mac / Linux (Makefile)

```bash
make dev        # first-time setup then launch the app
make run        # start the app (after setup is done)
make test       # run the test suite
make test-v     # run tests with verbose output
make clean      # delete the ChromaDB cache and build artefacts
```

> **Windows + `make`:** If you prefer `make` on Windows, install it via `winget install GnuWin32.Make` (then add `C:\Program Files (x86)\GnuWin32\bin` to your PATH), or use WSL where it is pre-installed.

---

## Manual setup (without `make`)

### 1. Install Ollama and pull Llama 3

Download Ollama from [ollama.com](https://ollama.com), then pull the model:

```bash
ollama pull llama3
```

Start the Ollama server (it may already be running as a background service):

```bash
ollama serve
```

### 2. Clone the repository and install dependencies

```bash
git clone <repo-url>
cd course-assistant
pip install -r requirements.txt
```

> The first run will also download the `all-MiniLM-L6-v2` embedding model (~90 MB) from HuggingFace. This happens automatically and only once.

### 3. Run the app

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

---

## Usage

1. **Upload documents** — click "Choose one or more syllabus or course documents" in the sidebar and select one or several PDF or TXT files.
2. **Process them** — click **Process Document(s)**. The app chunks, embeds, and indexes each file. You'll see a confirmation with the number of chunks created and which files were indexed. Every file already loaded stays queryable — the sidebar lists all active documents.
3. **Ask questions** — type in the chat input at the bottom. The assistant answers from the content of all loaded documents, and the retrieved context is labeled with the source file it came from.
4. **Add more documents** — upload and process additional files at any time; they're added to the existing collection alongside what's already loaded, and your chat history is preserved.
5. **Start fresh** — check **"Replace existing documents (start fresh)"** before clicking Process to clear everything currently loaded (and the chat history) and index only the newly uploaded files.
6. **Clear chat** — use the "Clear Chat History" button in the sidebar to reset the conversation without touching the loaded documents.

---

## Running the tests

All tests mock external dependencies (HuggingFace, ChromaDB, Ollama), so they run without any models or servers:

```bash
pytest tests/ -v
```

### Test coverage

| File | Tests | What is covered |
|---|---|---|
| `test_rag.py` | 58 | Pipeline init, TXT/PDF ingestion, chunk count, multi-document accumulation, source metadata tagging, `reset()`/clear behavior, prompt building, source-labeled context injection, chat history formatting and truncation, edge cases (empty/long questions, empty retrieval), prompt template integrity |
| `test_app.py` | 43 | Initial UI state, sidebar elements, multi-file uploader, replace-existing checkbox, doc-loaded state, message rendering, clear-chat, chat submission (question, response, history passing), whitespace input guard, long question, Ollama error fallback, multi-document sidebar listing, batch upload (including partial failure), append-vs-replace chat history behavior, multi-exchange history accumulation, full demo flow |

---

## Configuration

The following constants in `rag.py` can be adjusted without changing any other code:

| Constant | Default | Description |
|---|---|---|
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | HuggingFace sentence-transformer model |
| `LLM_MODEL` | `llama3` | Ollama model name |
| `CHROMA_DIR` | `./chroma_db` | Where ChromaDB persists the vector store |
| `COLLECTION_NAME` | `course_syllabus` | ChromaDB collection name |
| Chunk size | `500` | Tokens per chunk (in `ingest()`) |
| Chunk overlap | `50` | Overlap between chunks (in `ingest()`) |
| Retrieved docs | `4` | Number of chunks retrieved per query (`k=4`) |
| History window | `6` | Messages (3 exchanges) included in each prompt |

---

## Troubleshooting

**"Please upload and process a document first."**
The chat was opened before a document was indexed. Upload and process a file from the sidebar.

**"Sorry, I ran into a problem generating a response."**
Ollama is likely not running. Start it with `ollama serve` and retry.

**"Could not process: [filenames]."**
One or more files in the batch could not be parsed. For PDFs, make sure the file is not password-protected or corrupted. For TXT files, make sure it is valid UTF-8 text. Files that failed are skipped — any other files in the same batch that processed successfully are still indexed and listed as active documents.

**Slow responses**
Llama 3 running locally on CPU is expected to be slow (30–90 seconds per response depending on hardware). Running on a machine with a GPU will improve this significantly.

**Embedding model download hangs**
The `all-MiniLM-L6-v2` model is downloaded from HuggingFace on first use. Make sure you have an internet connection for the initial setup. Subsequent runs use the cached model.
