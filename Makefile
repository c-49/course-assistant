# ── Course Assistant — task runner ─────────────────────────────────────────
# Usage:
#   make install   install Python dependencies
#   make model     pull the Llama 3 model via Ollama (one-time setup)
#   make setup     install deps + pull model  (full first-time setup)
#   make run       start the Streamlit app
#   make dev       setup + run  (the "npm run dev" equivalent)
#   make test      run the full test suite
#   make test-v    run tests with verbose output
#   make clean     remove ChromaDB cache and Python build artefacts

.PHONY: install model setup run dev test test-v clean

# ── Install ─────────────────────────────────────────────────────────────────
install:
	pip install -r requirements.txt

# ── Ollama model ─────────────────────────────────────────────────────────────
model:
	ollama pull llama3

# ── First-time setup ─────────────────────────────────────────────────────────
setup: install model
	@echo ""
	@echo "Setup complete. Run 'make run' to start the app."

# ── Run ──────────────────────────────────────────────────────────────────────
run:
	streamlit run app.py

# ── Dev (setup + run) ────────────────────────────────────────────────────────
dev: setup run

# ── Tests ────────────────────────────────────────────────────────────────────
test:
	pytest tests/

test-v:
	pytest tests/ -v

# ── Clean ────────────────────────────────────────────────────────────────────
clean:
	rm -rf chroma_db/
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .pytest_cache -exec rm -rf {} +
	find . -name "*.pyc" -delete
	@echo "Cache cleared."
