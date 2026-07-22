import os
import tempfile

import streamlit as st

from rag import RAGPipeline

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Course Assistant",
    page_icon="📚",
    layout="centered",
)

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------

if "rag" not in st.session_state:
    st.session_state.rag = RAGPipeline()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "documents" not in st.session_state:
    st.session_state.documents = []

# ---------------------------------------------------------------------------
# Sidebar — document upload
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("📂 Upload Documents")
    st.caption("Supports PDF and plain-text (.txt) files. Select multiple files to load them together.")

    uploaded_files = st.file_uploader(
        "Choose one or more syllabus or course documents",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    replace_existing = st.checkbox(
        "Replace existing documents (start fresh)",
        value=False,
        help="If checked, previously loaded documents are removed before these are indexed.",
    )

    process_btn = st.button(
        "Process Document(s)",
        type="primary",
        disabled=not uploaded_files,
        use_container_width=True,
    )

    if process_btn and uploaded_files:
        if replace_existing:
            st.session_state.rag.reset()
            st.session_state.documents = []
            st.session_state.messages = []

        with st.spinner("Indexing documents — this may take a moment…"):
            indexed_names = []
            total_chunks = 0
            failed_names = []

            for uploaded_file in uploaded_files:
                file_type = "pdf" if uploaded_file.name.lower().endswith(".pdf") else "txt"
                suffix = f".{file_type}"

                # Write to a temporary file so loaders can read from disk
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name

                try:
                    num_chunks = st.session_state.rag.ingest(
                        tmp_path, file_type, source_name=uploaded_file.name
                    )
                    total_chunks += num_chunks
                    indexed_names.append(uploaded_file.name)
                    if uploaded_file.name not in st.session_state.documents:
                        st.session_state.documents.append(uploaded_file.name)
                except Exception:
                    failed_names.append(uploaded_file.name)
                finally:
                    os.unlink(tmp_path)

        if indexed_names:
            st.success(
                f"Ready! Indexed **{total_chunks}** chunks from "
                f"{len(indexed_names)} document(s): {', '.join(indexed_names)}."
            )
        if failed_names:
            st.error(
                f"Could not process: {', '.join(failed_names)}. "
                "Make sure they are valid PDF or plain-text files and try again."
            )

    # Show active documents
    if st.session_state.documents:
        st.divider()
        st.markdown("**Active documents:**")
        for name in st.session_state.documents:
            st.markdown(f"- {name}")

    # Clear chat button
    st.divider()
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------------------
# Main area — header
# ---------------------------------------------------------------------------

st.title("📚 Course / Syllabus Assistant")
st.caption(
    "Ask questions about your uploaded course documents. "
    "Answers are based *only* on the document content."
)

# ---------------------------------------------------------------------------
# Main area — chat
# ---------------------------------------------------------------------------

if not st.session_state.documents:
    st.info(
        "👈 Upload one or more PDF or TXT course documents in the sidebar and click "
        "**Process Document(s)** to get started."
    )
    st.stop()

# Render existing chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
user_input = st.chat_input("Ask a question about the course…")

if user_input and user_input.strip():
    # Display user message immediately
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate and display the assistant response
    with st.chat_message("assistant"):
        history = st.session_state.messages[:-1]
        with st.spinner("Thinking… this may take up to a minute with Llama 3."):
            try:
                response = st.session_state.rag.query(
                    question=user_input,
                    chat_history=history,
                )
            except Exception:
                response = (
                    "Sorry, I ran into a problem generating a response. "
                    "Please check that Ollama is running and try again."
                )
        st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
