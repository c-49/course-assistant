"""Unit tests for rag.py — RAGPipeline ingestion, querying, and prompt logic.

All external dependencies (HuggingFace, Ollama, ChromaDB) are mocked so
these tests run without any models or servers installed.
"""

import pytest
from unittest.mock import MagicMock, patch

from rag import PROMPT_TEMPLATE


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_doc(content="Sample course content.", source="sample.txt"):
    doc = MagicMock()
    doc.page_content = content
    doc.metadata = {"source": source}
    return doc


def _setup_retriever(pipeline, docs):
    """Bypass ingest() and give the pipeline a retriever directly."""
    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = docs
    pipeline.retriever = mock_retriever
    return mock_retriever


def _ingest_with_mocks(pipeline, file_type="txt", num_chunks=3, source_name=None):
    """Call pipeline.ingest() with loaders and splitter fully mocked."""
    loader_target = "rag.TextLoader" if file_type == "txt" else "rag.PyPDFLoader"
    chunks = [_make_doc(f"chunk {i}") for i in range(num_chunks)]

    with (
        patch(loader_target) as MockLoader,
        patch("rag.RecursiveCharacterTextSplitter") as MockSplitter,
    ):
        MockLoader.return_value.load.return_value = [_make_doc()]
        MockSplitter.return_value.split_documents.return_value = chunks
        pipeline.ingest(f"syllabus.{file_type}", file_type, source_name=source_name)
        return MockLoader, chunks


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------

class TestInit:
    def test_vectorstore_is_none_on_init(self, pipeline):
        assert pipeline.vectorstore is None

    def test_retriever_is_none_on_init(self, pipeline):
        assert pipeline.retriever is None

    def test_embeddings_constructed_with_correct_model(self, pipeline, mock_rag_deps):
        mock_rag_deps["embeddings_cls"].assert_called_once_with(
            model_name="all-MiniLM-L6-v2"
        )

    def test_llm_constructed_with_llama3(self, pipeline, mock_rag_deps):
        mock_rag_deps["llm_cls"].assert_called_once_with(model="llama3")


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------

class TestIngest:
    def test_txt_file_uses_text_loader(self, pipeline, mock_rag_deps):
        MockLoader, _ = _ingest_with_mocks(pipeline, file_type="txt")
        MockLoader.assert_called_once_with("syllabus.txt", encoding="utf-8")

    def test_pdf_file_uses_pdf_loader(self, pipeline, mock_rag_deps):
        MockLoader, _ = _ingest_with_mocks(pipeline, file_type="pdf")
        MockLoader.assert_called_once_with("syllabus.pdf")

    def test_returns_number_of_chunks(self, pipeline, mock_rag_deps):
        with (
            patch("rag.TextLoader") as MockLoader,
            patch("rag.RecursiveCharacterTextSplitter") as MockSplitter,
        ):
            MockLoader.return_value.load.return_value = [_make_doc()]
            MockSplitter.return_value.split_documents.return_value = [
                _make_doc(), _make_doc(), _make_doc()
            ]
            result = pipeline.ingest("doc.txt", "txt")
        assert result == 3

    def test_sets_vectorstore_after_ingest(self, pipeline, mock_rag_deps):
        _ingest_with_mocks(pipeline)
        assert pipeline.vectorstore is not None

    def test_sets_retriever_after_ingest(self, pipeline, mock_rag_deps):
        _ingest_with_mocks(pipeline)
        assert pipeline.retriever is not None

    def test_chroma_called_with_correct_args(self, pipeline, mock_rag_deps):
        _, chunks = _ingest_with_mocks(pipeline, num_chunks=2)
        mock_rag_deps["chroma_cls"].from_documents.assert_called_once_with(
            documents=chunks,
            embedding=pipeline.embeddings,
            collection_name="course_syllabus",
            persist_directory="./chroma_db",
        )

    def test_re_ingest_adds_to_existing_collection_instead_of_replacing(self, pipeline, mock_rag_deps):
        _ingest_with_mocks(pipeline, source_name="syllabus.txt")
        first_vs = pipeline.vectorstore

        _, second_chunks = _ingest_with_mocks(pipeline, source_name="lecture1.txt")  # second upload

        first_vs.add_documents.assert_called_once_with(second_chunks)
        first_vs.delete_collection.assert_not_called()

    def test_re_ingest_only_creates_vectorstore_once(self, pipeline, mock_rag_deps):
        _ingest_with_mocks(pipeline, source_name="syllabus.txt")
        _ingest_with_mocks(pipeline, source_name="lecture1.txt")
        mock_rag_deps["chroma_cls"].from_documents.assert_called_once()

    def test_first_ingest_does_not_call_delete(self, pipeline, mock_rag_deps):
        # No old collection exists yet — delete_collection must NOT be called
        _ingest_with_mocks(pipeline)
        mock_rag_deps["vectorstore"].delete_collection.assert_not_called()


# ---------------------------------------------------------------------------
# Source metadata tracking
# ---------------------------------------------------------------------------

class TestSourceMetadata:
    def test_documents_tagged_with_explicit_source_name(self, pipeline, mock_rag_deps):
        with (
            patch("rag.TextLoader") as MockLoader,
            patch("rag.RecursiveCharacterTextSplitter") as MockSplitter,
        ):
            doc = _make_doc()
            MockLoader.return_value.load.return_value = [doc]
            MockSplitter.return_value.split_documents.return_value = [_make_doc()]
            pipeline.ingest("temp123.txt", "txt", source_name="Week 1 Notes.pdf")
        assert doc.metadata["source"] == "Week 1 Notes.pdf"

    def test_documents_tagged_with_file_basename_by_default(self, pipeline, mock_rag_deps):
        with (
            patch("rag.TextLoader") as MockLoader,
            patch("rag.RecursiveCharacterTextSplitter") as MockSplitter,
        ):
            doc = _make_doc()
            MockLoader.return_value.load.return_value = [doc]
            MockSplitter.return_value.split_documents.return_value = [_make_doc()]
            pipeline.ingest("some/dir/syllabus.txt", "txt")
        assert doc.metadata["source"] == "syllabus.txt"


class TestSources:
    def test_sources_starts_empty(self, pipeline):
        assert pipeline.sources == []

    def test_sources_tracks_each_ingested_file(self, pipeline, mock_rag_deps):
        _ingest_with_mocks(pipeline, source_name="syllabus.txt")
        _ingest_with_mocks(pipeline, source_name="lecture1.txt")
        assert pipeline.sources == ["syllabus.txt", "lecture1.txt"]

    def test_sources_has_no_duplicate_for_repeated_file(self, pipeline, mock_rag_deps):
        _ingest_with_mocks(pipeline, source_name="syllabus.txt")
        _ingest_with_mocks(pipeline, source_name="syllabus.txt")
        assert pipeline.sources == ["syllabus.txt"]


# ---------------------------------------------------------------------------
# Reset / clear
# ---------------------------------------------------------------------------

class TestReset:
    def test_reset_before_any_ingest_does_not_raise(self, pipeline, mock_rag_deps):
        pipeline.reset()
        mock_rag_deps["vectorstore"].delete_collection.assert_not_called()

    def test_reset_deletes_existing_collection(self, pipeline, mock_rag_deps):
        _ingest_with_mocks(pipeline)
        vs = pipeline.vectorstore
        pipeline.reset()
        vs.delete_collection.assert_called_once()

    def test_reset_clears_vectorstore(self, pipeline, mock_rag_deps):
        _ingest_with_mocks(pipeline)
        pipeline.reset()
        assert pipeline.vectorstore is None

    def test_reset_clears_retriever(self, pipeline, mock_rag_deps):
        _ingest_with_mocks(pipeline)
        pipeline.reset()
        assert pipeline.retriever is None

    def test_reset_clears_sources(self, pipeline, mock_rag_deps):
        _ingest_with_mocks(pipeline, source_name="syllabus.txt")
        pipeline.reset()
        assert pipeline.sources == []

    def test_ingest_after_reset_creates_a_fresh_collection(self, pipeline, mock_rag_deps):
        _ingest_with_mocks(pipeline)
        pipeline.reset()
        _ingest_with_mocks(pipeline)
        assert mock_rag_deps["chroma_cls"].from_documents.call_count == 2

    def test_query_after_reset_prompts_for_upload(self, pipeline, mock_rag_deps):
        _ingest_with_mocks(pipeline)
        pipeline.reset()
        result = pipeline.query("Anything?", [])
        assert result == "Please upload and process a document first."


# ---------------------------------------------------------------------------
# Query — before ingest
# ---------------------------------------------------------------------------

class TestQueryBeforeIngest:
    def test_returns_upload_prompt_message(self, pipeline):
        result = pipeline.query("What is the syllabus?", [])
        assert result == "Please upload and process a document first."

    def test_llm_not_called_before_ingest(self, pipeline):
        pipeline.query("Anything?", [])
        pipeline.llm.invoke.assert_not_called()


# ---------------------------------------------------------------------------
# Query — after ingest
# ---------------------------------------------------------------------------

class TestQuery:
    def test_invokes_llm(self, pipeline, mock_rag_deps, fake_docs):
        _setup_retriever(pipeline, fake_docs)
        pipeline.query("When is the midterm?", [])
        pipeline.llm.invoke.assert_called_once()

    def test_returns_llm_response(self, pipeline, mock_rag_deps, fake_docs):
        _setup_retriever(pipeline, fake_docs)
        pipeline.llm.invoke.return_value = "The midterm is on October 15."
        result = pipeline.query("When is the midterm?", [])
        assert result == "The midterm is on October 15."

    def test_retriever_queried_with_user_question(self, pipeline, mock_rag_deps, fake_docs):
        mock_retriever = _setup_retriever(pipeline, fake_docs)
        pipeline.query("When is the final exam?", [])
        mock_retriever.invoke.assert_called_once_with("When is the final exam?")

    def test_retrieved_context_included_in_prompt(self, pipeline, mock_rag_deps, fake_docs):
        _setup_retriever(pipeline, fake_docs)
        pipeline.query("When is the midterm?", [])
        prompt = pipeline.llm.invoke.call_args[0][0]
        assert "The midterm is on October 15." in prompt

    def test_question_included_in_prompt(self, pipeline, mock_rag_deps, fake_docs):
        _setup_retriever(pipeline, fake_docs)
        pipeline.query("When is the final exam?", [])
        prompt = pipeline.llm.invoke.call_args[0][0]
        assert "When is the final exam?" in prompt

    def test_multiple_docs_joined_in_context(self, pipeline, mock_rag_deps):
        doc_a, doc_b = _make_doc("Week 1: Intro."), _make_doc("Week 2: Variables.")
        _setup_retriever(pipeline, [doc_a, doc_b])
        pipeline.query("What topics are covered?", [])
        prompt = pipeline.llm.invoke.call_args[0][0]
        assert "Week 1: Intro." in prompt
        assert "Week 2: Variables." in prompt

    def test_context_includes_source_label(self, pipeline, mock_rag_deps):
        doc = _make_doc("Week 1: Intro.", source="lecture1.txt")
        _setup_retriever(pipeline, [doc])
        pipeline.query("What is covered?", [])
        prompt = pipeline.llm.invoke.call_args[0][0]
        assert "[Source: lecture1.txt]" in prompt

    def test_context_labels_each_source_separately(self, pipeline, mock_rag_deps):
        doc_a = _make_doc("Week 1: Intro.", source="syllabus.txt")
        doc_b = _make_doc("Week 2: Variables.", source="lecture1.txt")
        _setup_retriever(pipeline, [doc_a, doc_b])
        pipeline.query("What topics are covered?", [])
        prompt = pipeline.llm.invoke.call_args[0][0]
        assert "[Source: syllabus.txt]" in prompt
        assert "[Source: lecture1.txt]" in prompt


# ---------------------------------------------------------------------------
# Chat history handling
# ---------------------------------------------------------------------------

class TestChatHistory:
    def test_no_history_section_when_empty(self, pipeline, mock_rag_deps, fake_docs):
        _setup_retriever(pipeline, fake_docs)
        pipeline.query("When is the midterm?", [])
        prompt = pipeline.llm.invoke.call_args[0][0]
        assert "--- CHAT HISTORY ---" not in prompt

    def test_history_section_present_when_provided(self, pipeline, mock_rag_deps, fake_docs):
        _setup_retriever(pipeline, fake_docs)
        history = [
            {"role": "user", "content": "What is this course about?"},
            {"role": "assistant", "content": "It is an intro to Python."},
        ]
        pipeline.query("What is the textbook?", history)
        prompt = pipeline.llm.invoke.call_args[0][0]
        assert "--- CHAT HISTORY ---" in prompt

    def test_history_content_appears_in_prompt(self, pipeline, mock_rag_deps, fake_docs):
        _setup_retriever(pipeline, fake_docs)
        history = [
            {"role": "user", "content": "What is this course about?"},
            {"role": "assistant", "content": "It is an intro to Python."},
        ]
        pipeline.query("What is the textbook?", history)
        prompt = pipeline.llm.invoke.call_args[0][0]
        assert "What is this course about?" in prompt
        assert "It is an intro to Python." in prompt

    def test_user_role_labelled_correctly(self, pipeline, mock_rag_deps, fake_docs):
        _setup_retriever(pipeline, fake_docs)
        history = [{"role": "user", "content": "Hello?"}]
        pipeline.query("Next question", history)
        prompt = pipeline.llm.invoke.call_args[0][0]
        assert "User: Hello?" in prompt

    def test_assistant_role_labelled_correctly(self, pipeline, mock_rag_deps, fake_docs):
        _setup_retriever(pipeline, fake_docs)
        history = [{"role": "assistant", "content": "Hi there!"}]
        pipeline.query("Next question", history)
        prompt = pipeline.llm.invoke.call_args[0][0]
        assert "Assistant: Hi there!" in prompt

    def test_history_truncated_to_last_6_messages(self, pipeline, mock_rag_deps, fake_docs):
        _setup_retriever(pipeline, fake_docs)
        # Build 10 messages; only the last 6 should appear in the prompt
        history = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"message_{i}"}
            for i in range(10)
        ]
        pipeline.query("Current question", history)
        prompt = pipeline.llm.invoke.call_args[0][0]
        # Oldest 4 messages must NOT appear
        for i in range(4):
            assert f"message_{i}" not in prompt
        # Most recent 6 messages must appear
        for i in range(4, 10):
            assert f"message_{i}" in prompt

    def test_history_within_6_not_truncated(self, pipeline, mock_rag_deps, fake_docs):
        _setup_retriever(pipeline, fake_docs)
        history = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"msg_{i}"}
            for i in range(4)
        ]
        pipeline.query("Question", history)
        prompt = pipeline.llm.invoke.call_args[0][0]
        for i in range(4):
            assert f"msg_{i}" in prompt


# ---------------------------------------------------------------------------
# Prompt template integrity
# ---------------------------------------------------------------------------

class TestStream:
    def test_stream_before_ingest_yields_upload_message(self, pipeline):
        chunks = list(pipeline.stream("Anything?", []))
        assert chunks == ["Please upload and process a document first."]

    def test_stream_yields_multiple_tokens(self, pipeline, mock_rag_deps, fake_docs):
        _setup_retriever(pipeline, fake_docs)
        pipeline.llm.stream.return_value = iter(["The ", "midterm ", "is ", "soon."])
        tokens = list(pipeline.stream("When is the midterm?", []))
        assert tokens == ["The ", "midterm ", "is ", "soon."]

    def test_stream_calls_llm_stream_not_invoke(self, pipeline, mock_rag_deps, fake_docs):
        _setup_retriever(pipeline, fake_docs)
        pipeline.llm.stream.return_value = iter(["Answer."])
        list(pipeline.stream("Question?", []))
        pipeline.llm.stream.assert_called_once()
        pipeline.llm.invoke.assert_not_called()

    def test_stream_prompt_contains_question(self, pipeline, mock_rag_deps, fake_docs):
        _setup_retriever(pipeline, fake_docs)
        pipeline.llm.stream.return_value = iter(["Answer."])
        list(pipeline.stream("What is the deadline?", []))
        prompt = pipeline.llm.stream.call_args[0][0]
        assert "What is the deadline?" in prompt

    def test_stream_concatenated_equals_full_response(self, pipeline, mock_rag_deps, fake_docs):
        _setup_retriever(pipeline, fake_docs)
        pipeline.llm.stream.return_value = iter(["Hello ", "world", "!"])
        result = "".join(pipeline.stream("Hi?", []))
        assert result == "Hello world!"


class TestQueryEdgeCases:
    def test_empty_string_question_still_calls_llm(self, pipeline, mock_rag_deps, fake_docs):
        _setup_retriever(pipeline, fake_docs)
        pipeline.query("", [])
        pipeline.llm.invoke.assert_called_once()

    def test_whitespace_only_question_still_calls_llm(self, pipeline, mock_rag_deps, fake_docs):
        _setup_retriever(pipeline, fake_docs)
        pipeline.query("   ", [])
        pipeline.llm.invoke.assert_called_once()

    def test_very_long_question_no_exception(self, pipeline, mock_rag_deps, fake_docs):
        _setup_retriever(pipeline, fake_docs)
        long_q = "What topics are covered in week " * 200
        pipeline.query(long_q, [])  # must not raise
        pipeline.llm.invoke.assert_called_once()

    def test_retriever_returning_no_docs_produces_empty_context(self, pipeline, mock_rag_deps):
        _setup_retriever(pipeline, [])  # retriever returns nothing
        pipeline.query("Any question?", [])
        prompt = pipeline.llm.invoke.call_args[0][0]
        # Context section should be present but empty
        assert "--- DOCUMENT CONTEXT ---" in prompt
        assert "--- END CONTEXT ---" in prompt

    def test_multiple_sequential_queries_all_invoke_llm(self, pipeline, mock_rag_deps, fake_docs):
        _setup_retriever(pipeline, fake_docs)
        pipeline.query("First question?", [])
        pipeline.query("Second question?", [])
        pipeline.query("Third question?", [])
        assert pipeline.llm.invoke.call_count == 3


class TestPromptTemplate:
    def test_has_context_placeholder(self):
        assert "{context}" in PROMPT_TEMPLATE

    def test_has_chat_history_placeholder(self):
        assert "{chat_history}" in PROMPT_TEMPLATE

    def test_has_question_placeholder(self):
        assert "{question}" in PROMPT_TEMPLATE

    def test_instructs_no_outside_knowledge(self):
        assert "outside knowledge" in PROMPT_TEMPLATE

    def test_contains_idontknow_instruction(self):
        assert "I don't know based on the provided document" in PROMPT_TEMPLATE

    def test_placeholders_are_formattable(self):
        # Ensure the template has no syntax errors
        rendered = PROMPT_TEMPLATE.format(
            context="Some context.",
            chat_history="",
            question="Test question?",
        )
        assert "Test question?" in rendered
        assert "Some context." in rendered
