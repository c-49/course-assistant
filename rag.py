import os
import tempfile

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM

CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "course_syllabus"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "llama3"

PROMPT_TEMPLATE = """\
You are a helpful course assistant. Your ONLY job is to answer questions based on the \
course document provided below. Do NOT use any outside knowledge.

If the answer cannot be found in the document, respond with exactly:
"I don't know based on the provided document."

--- DOCUMENT CONTEXT ---
{context}
--- END CONTEXT ---

{chat_history}\
Question: {question}

Answer:"""


class RAGPipeline:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        self.llm = OllamaLLM(model=LLM_MODEL)
        self.vectorstore: Chroma | None = None
        self.retriever = None
        self.sources: list[str] = []

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Fully clear the vector store so the next ingest() starts fresh."""
        if self.vectorstore is not None:
            self.vectorstore.delete_collection()
        self.vectorstore = None
        self.retriever = None
        self.sources = []

    def ingest(self, file_path: str, file_type: str, source_name: str | None = None) -> int:
        """Load a document, chunk it, embed it, and add it to the vector store.

        Documents accumulate across calls so multiple files can be queried
        together — call reset() first if you want to start from scratch.
        Returns the number of chunks stored for this document.
        """
        source_name = source_name or os.path.basename(file_path)

        # Load
        if file_type == "pdf":
            loader = PyPDFLoader(file_path)
        else:
            loader = TextLoader(file_path, encoding="utf-8")

        documents = loader.load()
        for doc in documents:
            doc.metadata["source"] = source_name

        # Chunk
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_documents(documents)

        # Embed + store — add to the existing collection if there is one
        if self.vectorstore is None:
            self.vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=self.embeddings,
                collection_name=COLLECTION_NAME,
                persist_directory=CHROMA_DIR,
            )
        else:
            self.vectorstore.add_documents(chunks)

        self.retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4},
        )

        if source_name not in self.sources:
            self.sources.append(source_name)

        return len(chunks)

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    def _build_prompt(self, question: str, chat_history: list[dict]) -> str:
        """Retrieve relevant chunks and assemble the full prompt string."""
        docs = self.retriever.invoke(question)
        context = "\n\n".join(
            f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
            for doc in docs
        )

        history_lines = ""
        for msg in chat_history[-6:]:
            label = "User" if msg["role"] == "user" else "Assistant"
            history_lines += f"{label}: {msg['content']}\n"
        if history_lines:
            history_lines = f"--- CHAT HISTORY ---\n{history_lines}--- END HISTORY ---\n\n"

        return PROMPT_TEMPLATE.format(
            context=context,
            chat_history=history_lines,
            question=question,
        )

    def query(self, question: str, chat_history: list[dict]) -> str:
        """Retrieve relevant context and answer the question via Llama 3."""
        if self.retriever is None:
            return "Please upload and process a document first."
        return self.llm.invoke(self._build_prompt(question, chat_history))

    def stream(self, question: str, chat_history: list[dict]):
        """Stream the response token-by-token for a faster perceived response."""
        if self.retriever is None:
            yield "Please upload and process a document first."
            return
        yield from self.llm.stream(self._build_prompt(question, chat_history))
