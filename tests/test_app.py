"""UI tests for app.py using Streamlit's AppTest framework.

A mock RAGPipeline is injected via session_state before each run so that no
models or servers are needed. The session_state pre-population also bypasses
the RAGPipeline() constructor, which would otherwise try to load embeddings.
"""

import pytest
from unittest.mock import MagicMock
from streamlit.testing.v1 import AppTest

APP_PATH = "app.py"
DEFAULT_TIMEOUT = 10


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_at(doc_loaded: bool = False, messages: list = None, documents: list = None) -> AppTest:
    """Return an AppTest with session state pre-populated."""
    at = AppTest.from_file(APP_PATH, default_timeout=DEFAULT_TIMEOUT)
    at.session_state["rag"] = MagicMock(name="mock_rag")
    at.session_state["messages"] = messages or []
    if documents is not None:
        at.session_state["documents"] = documents
    else:
        at.session_state["documents"] = ["test_syllabus.txt"] if doc_loaded else []
    return at


def _make_at_with_rag(query_response: str = "Mock answer.", documents: list = None) -> tuple[AppTest, MagicMock]:
    """Return an AppTest and a mock RAG whose query() returns query_response."""
    mock_rag = MagicMock(name="mock_rag")
    mock_rag.query.return_value = query_response

    at = AppTest.from_file(APP_PATH, default_timeout=DEFAULT_TIMEOUT)
    at.session_state["rag"] = mock_rag
    at.session_state["messages"] = []
    at.session_state["documents"] = documents or ["syllabus.txt"]
    return at, mock_rag


# ---------------------------------------------------------------------------
# Initial state (no document loaded)
# ---------------------------------------------------------------------------

class TestInitialState:
    def test_app_runs_without_exception(self):
        at = _make_at()
        at.run()
        assert not at.exception

    def test_shows_info_when_no_doc_loaded(self):
        at = _make_at()
        at.run()
        assert len(at.info) >= 1
        assert any("Upload" in info.value for info in at.info)

    def test_title_contains_expected_text(self):
        at = _make_at()
        at.run()
        titles = [t.value for t in at.title]
        assert any("Course" in t or "Syllabus" in t or "Assistant" in t for t in titles)


# ---------------------------------------------------------------------------
# Sidebar elements
# ---------------------------------------------------------------------------

class TestSidebar:
    def test_has_file_uploader(self):
        at = _make_at()
        at.run()
        assert len(at.file_uploader) >= 1

    def test_has_process_document_button(self):
        at = _make_at()
        at.run()
        labels = [b.label for b in at.button]
        assert any("Process" in label for label in labels)

    def test_has_clear_chat_button(self):
        at = _make_at()
        at.run()
        labels = [b.label for b in at.button]
        assert any("Clear" in label for label in labels)

    def test_process_button_disabled_without_file(self):
        at = _make_at()
        at.run()
        process_btn = next(b for b in at.button if "Process" in b.label)
        assert process_btn.disabled

    def test_file_uploader_accepts_multiple_files(self):
        at = _make_at()
        at.run()
        assert at.file_uploader[0].accept_multiple_files

    def test_has_replace_existing_checkbox(self):
        at = _make_at()
        at.run()
        assert len(at.checkbox) >= 1
        assert any("Replace" in c.label for c in at.checkbox)

    def test_replace_existing_checkbox_defaults_unchecked(self):
        at = _make_at()
        at.run()
        replace_cb = next(c for c in at.checkbox if "Replace" in c.label)
        assert replace_cb.value is False


# ---------------------------------------------------------------------------
# Doc-loaded state
# ---------------------------------------------------------------------------

class TestDocLoadedState:
    def test_app_runs_without_exception(self):
        at = _make_at(doc_loaded=True)
        at.run()
        assert not at.exception

    def test_no_upload_info_message_shown(self):
        at = _make_at(doc_loaded=True)
        at.run()
        upload_infos = [i for i in at.info if "Upload" in i.value]
        assert len(upload_infos) == 0

    def test_chat_input_is_present(self):
        at = _make_at(doc_loaded=True)
        at.run()
        assert len(at.chat_input) >= 1

    def test_existing_user_messages_are_rendered(self):
        messages = [
            {"role": "user", "content": "When is the midterm?"},
            {"role": "assistant", "content": "The midterm is on October 15."},
        ]
        at = _make_at(doc_loaded=True, messages=messages)
        at.run()
        assert not at.exception
        assert len(at.chat_message) == len(messages)

    def test_chat_message_roles_match(self):
        messages = [
            {"role": "user", "content": "Test question"},
            {"role": "assistant", "content": "Test answer"},
        ]
        at = _make_at(doc_loaded=True, messages=messages)
        at.run()
        roles = [c.name for c in at.chat_message]
        assert "user" in roles
        assert "assistant" in roles


# ---------------------------------------------------------------------------
# Multiple active documents
# ---------------------------------------------------------------------------

class TestMultipleDocuments:
    def test_no_active_documents_list_when_none_loaded(self):
        at = _make_at(documents=[])
        at.run()
        markdown_values = " ".join(m.value for m in at.markdown)
        assert "Active documents" not in markdown_values

    def test_single_document_listed_in_sidebar(self):
        at = _make_at(documents=["syllabus.txt"])
        at.run()
        markdown_values = " ".join(m.value for m in at.markdown)
        assert "Active documents" in markdown_values
        assert "syllabus.txt" in markdown_values

    def test_multiple_documents_all_listed_in_sidebar(self):
        at = _make_at(documents=["syllabus.txt", "lecture1.txt", "lecture2.pdf"])
        at.run()
        markdown_values = " ".join(m.value for m in at.markdown)
        assert "syllabus.txt" in markdown_values
        assert "lecture1.txt" in markdown_values
        assert "lecture2.pdf" in markdown_values

    def test_processing_multiple_files_in_one_batch_adds_all_to_documents(self):
        mock_rag = MagicMock()
        mock_rag.ingest.return_value = 5

        at = AppTest.from_file(APP_PATH, default_timeout=DEFAULT_TIMEOUT)
        at.session_state["rag"] = mock_rag
        at.session_state["messages"] = []
        at.session_state["documents"] = []
        at.run()

        at.file_uploader[0].set_value(
            [
                ("syllabus.txt", b"Course syllabus content", "text/plain"),
                ("lecture1.txt", b"Lecture 1 content", "text/plain"),
            ]
        )
        process_btn = next(b for b in at.button if "Process" in b.label)
        process_btn.click().run()

        assert not at.exception
        assert at.session_state["documents"] == ["syllabus.txt", "lecture1.txt"]
        assert mock_rag.ingest.call_count == 2

    def test_partial_ingest_failure_still_keeps_successful_documents(self):
        mock_rag = MagicMock()
        mock_rag.ingest.side_effect = [5, Exception("bad pdf")]

        at = AppTest.from_file(APP_PATH, default_timeout=DEFAULT_TIMEOUT)
        at.session_state["rag"] = mock_rag
        at.session_state["messages"] = []
        at.session_state["documents"] = []
        at.run()

        at.file_uploader[0].set_value(
            [
                ("good.txt", b"Good content", "text/plain"),
                ("bad.pdf", b"%PDF-broken", "application/pdf"),
            ]
        )
        process_btn = next(b for b in at.button if "Process" in b.label)
        process_btn.click().run()

        assert not at.exception
        assert at.session_state["documents"] == ["good.txt"]
        assert len(at.error) >= 1


# ---------------------------------------------------------------------------
# Clear chat
# ---------------------------------------------------------------------------

class TestClearChat:
    def test_clear_chat_empties_messages(self):
        messages = [
            {"role": "user", "content": "Hello?"},
            {"role": "assistant", "content": "Hi!"},
        ]
        at = _make_at(doc_loaded=True, messages=messages)
        at.run()
        clear_btn = next(b for b in at.button if "Clear" in b.label)
        clear_btn.click().run()
        assert at.session_state["messages"] == []

    def test_clear_chat_works_when_already_empty(self):
        at = _make_at(doc_loaded=True, messages=[])
        at.run()
        clear_btn = next(b for b in at.button if "Clear" in b.label)
        clear_btn.click().run()
        assert not at.exception
        assert at.session_state["messages"] == []


# ---------------------------------------------------------------------------
# Chat submission
# ---------------------------------------------------------------------------

class TestChatSubmission:
    def test_user_message_added_to_session_state(self):
        at, _ = _make_at_with_rag()
        at.run()
        at.chat_input[0].set_value("When is the final?").run()
        messages = at.session_state["messages"]
        assert any(
            m["role"] == "user" and "When is the final?" in m["content"]
            for m in messages
        )

    def test_assistant_response_added_to_session_state(self):
        at, _ = _make_at_with_rag(query_response="The final is on December 10.")
        at.run()
        at.chat_input[0].set_value("When is the final?").run()
        messages = at.session_state["messages"]
        assert any(
            m["role"] == "assistant" and "December 10" in m["content"]
            for m in messages
        )

    def test_both_roles_present_after_exchange(self):
        at, _ = _make_at_with_rag()
        at.run()
        at.chat_input[0].set_value("What topics are covered?").run()
        messages = at.session_state["messages"]
        roles = {m["role"] for m in messages}
        assert "user" in roles
        assert "assistant" in roles

    def test_rag_query_called_with_user_question(self):
        at, mock_rag = _make_at_with_rag()
        at.run()
        at.chat_input[0].set_value("What topics are covered?").run()
        mock_rag.query.assert_called_once()
        call_kwargs = mock_rag.query.call_args.kwargs
        assert call_kwargs["question"] == "What topics are covered?"

    def test_rag_query_called_with_prior_chat_history(self):
        prior = [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer"},
        ]
        at, mock_rag = _make_at_with_rag()
        at.session_state["messages"] = prior.copy()
        at.run()
        at.chat_input[0].set_value("Second question").run()
        call_kwargs = mock_rag.query.call_args.kwargs
        assert call_kwargs["chat_history"] == prior

    def test_message_count_grows_after_exchange(self):
        at, _ = _make_at_with_rag()
        at.run()
        at.chat_input[0].set_value("Any question?").run()
        assert len(at.session_state["messages"]) == 2  # user + assistant

    def test_no_exception_on_chat_submission(self):
        at, _ = _make_at_with_rag()
        at.run()
        at.chat_input[0].set_value("Test question").run()
        assert not at.exception


# ---------------------------------------------------------------------------
# Stage 3 — Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_whitespace_only_message_does_not_call_rag(self):
        at, mock_rag = _make_at_with_rag()
        at.run()
        at.chat_input[0].set_value("   ").run()
        mock_rag.query.assert_not_called()

    def test_whitespace_only_message_leaves_history_empty(self):
        at, _ = _make_at_with_rag()
        at.run()
        at.chat_input[0].set_value("   ").run()
        assert at.session_state["messages"] == []

    def test_very_long_question_no_exception(self):
        at, _ = _make_at_with_rag(query_response="Long answer.")
        at.run()
        long_q = "What topics are covered in week " * 150  # ~4 500 chars
        at.chat_input[0].set_value(long_q).run()
        assert not at.exception

    def test_very_long_question_still_gets_response(self):
        at, _ = _make_at_with_rag(query_response="Long answer.")
        at.run()
        long_q = "What topics are covered in week " * 150
        at.chat_input[0].set_value(long_q).run()
        messages = at.session_state["messages"]
        assert any(m["role"] == "assistant" for m in messages)

    def test_rag_query_exception_does_not_crash_app(self):
        at, mock_rag = _make_at_with_rag()
        mock_rag.query.side_effect = RuntimeError("Ollama connection refused")
        at.run()
        at.chat_input[0].set_value("When is the midterm?").run()
        assert not at.exception

    def test_rag_query_exception_shows_friendly_message(self):
        at, mock_rag = _make_at_with_rag()
        mock_rag.query.side_effect = RuntimeError("Ollama connection refused")
        at.run()
        at.chat_input[0].set_value("When is the midterm?").run()
        messages = at.session_state["messages"]
        assistant_msgs = [m for m in messages if m["role"] == "assistant"]
        assert len(assistant_msgs) == 1
        # Should be a friendly string, not a raw traceback
        assert "Ollama connection refused" not in assistant_msgs[0]["content"]
        assert "sorry" in assistant_msgs[0]["content"].lower() or "problem" in assistant_msgs[0]["content"].lower()

    def test_rag_query_exception_message_stored_in_history(self):
        at, mock_rag = _make_at_with_rag()
        mock_rag.query.side_effect = RuntimeError("Connection error")
        at.run()
        at.chat_input[0].set_value("Any question?").run()
        # Both user message and fallback assistant message must be in history
        roles = [m["role"] for m in at.session_state["messages"]]
        assert "user" in roles
        assert "assistant" in roles

    def test_appending_second_doc_keeps_chat_history_by_default(self):
        """By default, processing an additional doc adds to the corpus and keeps chat history."""
        existing_messages = [
            {"role": "user", "content": "Old question about first doc"},
            {"role": "assistant", "content": "Old answer"},
        ]
        mock_rag = MagicMock()
        mock_rag.ingest.return_value = 7

        at = AppTest.from_file(APP_PATH, default_timeout=DEFAULT_TIMEOUT)
        at.session_state["rag"] = mock_rag
        at.session_state["messages"] = existing_messages.copy()
        at.session_state["documents"] = ["first.txt"]
        at.run()

        at.file_uploader[0].upload("second.txt", b"Week 1: Introduction\nWeek 2: Variables\n")
        process_btn = next(b for b in at.button if "Process" in b.label)
        process_btn.click().run()

        assert not at.exception
        assert at.session_state["messages"] == existing_messages
        assert at.session_state["documents"] == ["first.txt", "second.txt"]
        mock_rag.reset.assert_not_called()

    def test_replace_checkbox_resets_documents_and_clears_chat_history(self):
        """Checking 'Replace existing documents' should reset() the pipeline and clear history."""
        existing_messages = [
            {"role": "user", "content": "Old question about first doc"},
            {"role": "assistant", "content": "Old answer"},
        ]
        mock_rag = MagicMock()
        mock_rag.ingest.return_value = 7

        at = AppTest.from_file(APP_PATH, default_timeout=DEFAULT_TIMEOUT)
        at.session_state["rag"] = mock_rag
        at.session_state["messages"] = existing_messages.copy()
        at.session_state["documents"] = ["first.txt"]
        at.run()

        at.file_uploader[0].upload("second.txt", b"Week 1: Introduction\nWeek 2: Variables\n")
        at.checkbox[0].check().run()
        process_btn = next(b for b in at.button if "Process" in b.label)
        process_btn.click().run()

        assert not at.exception
        mock_rag.reset.assert_called_once()
        assert at.session_state["messages"] == []
        assert at.session_state["documents"] == ["second.txt"]


# ---------------------------------------------------------------------------
# Stage 4 — Demo readiness
# ---------------------------------------------------------------------------

class TestDemoReadiness:
    def test_chat_history_accumulates_across_exchanges(self):
        at, _ = _make_at_with_rag(query_response="Answer.")
        at.run()
        at.chat_input[0].set_value("Question 1").run()
        at.chat_input[0].set_value("Question 2").run()
        at.chat_input[0].set_value("Question 3").run()
        messages = at.session_state["messages"]
        # 3 user + 3 assistant = 6 messages total
        assert len(messages) == 6

    def test_user_messages_preserved_in_history(self):
        at, _ = _make_at_with_rag(query_response="Answer.")
        at.run()
        at.chat_input[0].set_value("First question").run()
        at.chat_input[0].set_value("Second question").run()
        user_msgs = [m["content"] for m in at.session_state["messages"] if m["role"] == "user"]
        assert "First question" in user_msgs
        assert "Second question" in user_msgs

    def test_full_demo_flow_open_ask_three_questions(self):
        """Full happy-path: doc loaded, three questions, no crash."""
        at, mock_rag = _make_at_with_rag()
        mock_rag.query.side_effect = [
            "The midterm is on October 15.",
            "The textbook is 'Introduction to CS'.",
            "Office hours are on Tuesdays at 3 PM.",
        ]
        at.run()

        at.chat_input[0].set_value("When is the midterm?").run()
        at.chat_input[0].set_value("What is the textbook?").run()
        at.chat_input[0].set_value("When are office hours?").run()

        assert not at.exception
        assert mock_rag.query.call_count == 3
        messages = at.session_state["messages"]
        assert len(messages) == 6

    def test_no_raw_error_text_on_clean_run(self):
        at, _ = _make_at_with_rag()
        at.run()
        # No error elements should be shown during a clean session
        assert len(at.error) == 0

    def test_app_title_always_visible(self):
        """Title must render regardless of doc state."""
        for doc_loaded in (False, True):
            at = _make_at(doc_loaded=doc_loaded)
            at.run()
            titles = [t.value for t in at.title]
            assert any("Assistant" in t or "Course" in t for t in titles)
