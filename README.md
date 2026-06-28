# Course / Syllabus Assistant

A locally-running AI chatbot that lets you upload a course syllabus or any course document and ask questions about it. All inference runs on your own machine — no API keys, no cloud calls.

---

## What it is

The Course Assistant is a Retrieval-Augmented Generation (RAG) application built with Streamlit. You drop in a PDF or plain-text syllabus, and the app indexes it into a local vector store. From that point on, every question you ask is answered strictly from the content of that document. If the answer isn't there, the bot says so rather than guessing.

---

## How it works

```
User uploads PDF / TXT
        │
        ▼
  Document Loader          (LangChain — PyPDFLoader / TextLoader)
        │
        ▼
   Text Splitter           (RecursiveCharacterTextSplitter, 500-token chunks)
        │
        ▼
   Embeddings              (HuggingFace all-MiniLM-L6-v2, runs locally)
        │
        ▼
  Vector Store             (ChromaDB, persisted to ./chroma_db/)
        │
  ── at query time ──
        │
        ▼
  Similarity Search        (top-4 most relevant chunks retrieved)
        │
        ▼
  Prompt Assembly          (context + last 3 chat exchanges + question)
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
- **Local RAG pipeline** — document is chunked, embedded, and stored in ChromaDB on your machine
- **Local LLM** — Llama 3 runs via Ollama; no internet connection or API key required after setup
- **Conversational memory** — the last 3 exchanges are included in every prompt so follow-up questions work naturally
- **Document replacement** — uploading a second document replaces the first; the vector store and chat history are both reset automatically
- **Graceful "I don't know"** — the model is prompted to decline rather than hallucinate answers not in the document
- **Error resilience** — if Ollama is unreachable the chat shows a friendly message instead of crashing
- **Clean UI** — sidebar for upload, main area for chat; no raw error text exposed to the user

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

1. **Upload a document** — click "Choose a syllabus or course document" in the sidebar and select a PDF or TXT file.
2. **Process it** — click **Process Document**. The app chunks, embeds, and indexes the file. You'll see a confirmation with the number of chunks created.
3. **Ask questions** — type in the chat input at the bottom. The assistant answers from the document content only.
4. **Upload a new document** — upload and process another file at any time. The old document and chat history are cleared automatically.
5. **Clear chat** — use the "Clear Chat History" button in the sidebar to reset the conversation without re-uploading the document.

---

## Running the tests

All tests mock external dependencies (HuggingFace, ChromaDB, Ollama), so they run without any models or servers:

```bash
pytest tests/ -v
```

### Test coverage

| File | Tests | What is covered |
|---|---|---|
| `test_rag.py` | 35 | Pipeline init, TXT/PDF ingestion, chunk count, collection reset, prompt building, context injection, chat history formatting and truncation, edge cases (empty/long questions, empty retrieval), prompt template integrity |
| `test_app.py` | 32 | Initial UI state, sidebar elements, process-button disabled state, doc-loaded state, message rendering, clear-chat, chat submission (question, response, history passing), whitespace input guard, long question, Ollama error fallback, second-document replacement, multi-exchange history accumulation, full demo flow |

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

**"Could not process [filename]."**
The file could not be parsed. For PDFs, make sure the file is not password-protected or corrupted. For TXT files, make sure it is valid UTF-8 text.

**Slow responses**
Llama 3 running locally on CPU is expected to be slow (30–90 seconds per response depending on hardware). Running on a machine with a GPU will improve this significantly.

**Embedding model download hangs**
The `all-MiniLM-L6-v2` model is downloaded from HuggingFace on first use. Make sure you have an internet connection for the initial setup. Subsequent runs use the cached model.
