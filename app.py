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

if "doc_loaded" not in st.session_state:
    st.session_state.doc_loaded = False

if "doc_name" not in st.session_state:
    st.session_state.doc_name = ""

# ---------------------------------------------------------------------------
# Sidebar — document upload
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("📂 Upload Document")
    st.caption("Supports PDF and plain-text (.txt) files.")

    uploaded_file = st.file_uploader(
        "Choose a syllabus or course document",
        type=["pdf", "txt"],
        label_visibility="collapsed",
    )

    process_btn = st.button(
        "Process Document",
        type="primary",
        disabled=uploaded_file is None,
        use_container_width=True,
    )

    if process_btn and uploaded_file is not None:
        file_type = "pdf" if uploaded_file.name.lower().endswith(".pdf") else "txt"
        suffix = f".{file_type}"

        with st.spinner("Indexing document — this may take a moment…"):
            # Write to a temporary file so loaders can read from disk
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            try:
                num_chunks = st.session_state.rag.ingest(tmp_path, file_type)
                st.session_state.doc_loaded = True
                st.session_state.doc_name = uploaded_file.name
                # Clear chat history whenever a new document is loaded
                st.session_state.messages = []
                st.success(f"Ready! Indexed **{num_chunks}** chunks from *{uploaded_file.name}*.")
            except Exception:
                st.error(
                    f"Could not process **{uploaded_file.name}**. "
                    "Make sure it is a valid PDF or plain-text file and try again."
                )
            finally:
                os.unlink(tmp_path)

    # Show active document
    if st.session_state.doc_loaded:
        st.divider()
        st.markdown(f"**Active document:** {st.session_state.doc_name}")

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
    "Ask questions about your uploaded course document. "
    "Answers are based *only* on the document content."
)

# ---------------------------------------------------------------------------
# Main area — chat
# ---------------------------------------------------------------------------

if not st.session_state.doc_loaded:
    st.info(
        "👈 Upload a PDF or TXT syllabus in the sidebar and click **Process Document** to get started."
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
