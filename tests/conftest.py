import pytest
from unittest.mock import MagicMock, patch


@pytest.fixture
def mock_rag_deps():
    """Patch all heavy external dependencies used by RAGPipeline so no models
    are downloaded and no Ollama server is needed during tests."""
    mock_vs = MagicMock(name="vectorstore_instance")
    mock_vs.as_retriever.return_value = MagicMock(name="retriever_instance")

    with (
        patch("rag.HuggingFaceEmbeddings") as mock_emb,
        patch("rag.OllamaLLM") as mock_llm,
        patch("rag.Chroma") as mock_chroma,
    ):
        mock_emb.return_value = MagicMock(name="embeddings_instance")
        mock_llm.return_value = MagicMock(name="llm_instance")
        mock_chroma.from_documents.return_value = mock_vs

        yield {
            "embeddings_cls": mock_emb,
            "llm_cls": mock_llm,
            "chroma_cls": mock_chroma,
            "vectorstore": mock_vs,
        }


@pytest.fixture
def pipeline(mock_rag_deps):
    """A RAGPipeline instance with all external deps mocked."""
    from rag import RAGPipeline
    return RAGPipeline()


@pytest.fixture
def fake_docs():
    """Fake LangChain Document objects returned by a mock retriever."""
    doc = MagicMock()
    doc.page_content = "The midterm is on October 15. The final is on December 10."
    doc.metadata = {"source": "syllabus.txt"}
    return [doc]
