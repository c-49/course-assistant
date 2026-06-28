"""
Cross-platform task runner — Windows-native alternative to `make`.

Usage:
    python tasks.py install   install Python dependencies
    python tasks.py model     pull the Llama 3 model via Ollama (one-time)
    python tasks.py setup     install deps + pull model  (full first-time setup)
    python tasks.py run       start the Streamlit app
    python tasks.py dev       setup + run  (the "npm run dev" equivalent)
    python tasks.py test      run the test suite
    python tasks.py test-v    run tests with verbose output
    python tasks.py clean     remove ChromaDB cache and Python build artefacts
"""

import os
import shutil
import subprocess
import sys


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run(cmd: str) -> None:
    """Run a shell command and exit with its return code on failure."""
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        sys.exit(result.returncode)


def _banner(text: str) -> None:
    print(f"\n── {text} {'─' * (50 - len(text))}\n")


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------

def install() -> None:
    _banner("Installing dependencies")
    _run("pip install -r requirements.txt")


def model() -> None:
    _banner("Pulling Llama 3 via Ollama")
    _run("ollama pull llama3")


def setup() -> None:
    install()
    model()
    print("\nSetup complete. Run  python tasks.py run  to start the app.\n")


def run() -> None:
    _banner("Starting Streamlit app")
    _run("streamlit run app.py")


def dev() -> None:
    setup()
    run()


def test() -> None:
    _banner("Running tests")
    _run("pytest tests/")


def test_v() -> None:
    _banner("Running tests (verbose)")
    _run("pytest tests/ -v")


def clean() -> None:
    _banner("Cleaning cache and build artefacts")
    targets = ["chroma_db"]

    for root, dirs, files in os.walk(".", topdown=False):
        for d in dirs:
            if d in ("__pycache__", ".pytest_cache"):
                targets.append(os.path.join(root, d))
        for f in files:
            if f.endswith(".pyc"):
                targets.append(os.path.join(root, f))

    for path in targets:
        if os.path.isdir(path):
            shutil.rmtree(path)
            print(f"  removed  {path}/")
        elif os.path.isfile(path):
            os.remove(path)
            print(f"  removed  {path}")

    print("\nDone.\n")


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

COMMANDS: dict[str, tuple[callable, str]] = {
    "install": (install, "Install Python dependencies"),
    "model":   (model,   "Pull Llama 3 via Ollama (one-time)"),
    "setup":   (setup,   "install + model — full first-time setup"),
    "run":     (run,     "Start the Streamlit app"),
    "dev":     (dev,     "setup + run  (first-time start)"),
    "test":    (test,    "Run the test suite"),
    "test-v":  (test_v,  "Run tests with verbose output"),
    "clean":   (clean,   "Remove ChromaDB cache and build artefacts"),
}


def _help() -> None:
    print(__doc__)
    print("Available commands:\n")
    width = max(len(k) for k in COMMANDS)
    for name, (_, description) in COMMANDS.items():
        print(f"  {name:<{width}}   {description}")
    print()


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help", "help"):
        _help()
        sys.exit(0)

    command = sys.argv[1]
    if command not in COMMANDS:
        print(f"Unknown command: '{command}'")
        _help()
        sys.exit(1)

    COMMANDS[command][0]()
