# MaintiDoc

MaintiDoc is a local document assistant for maintenance teams. It indexes PDF
text, tables, and figures, then answers questions with references to the source
pages. Part I is developed in six steps and exposed through a Streamlit
interface. Notebooks document the extraction, retrieval, image-processing, and
orchestration work.

## What it does

- Extracts PDF text, tables, and embedded images.
- Indexes text and image descriptions in PostgreSQL with pgvector.
- Uses CLIP image vectors to find relevant figures.
- Uses Ollama for embeddings, image descriptions, and grounded answers.
- Uses a LangChain agent to select text or figure search for each question.
- Restricts retrieval and the last four exchanges of chat context to the active
  PDF.

All document processing and model calls are intended to run locally.

## Run locally

Requirements: Windows, Python 3.14, `uv`, Docker, and Ollama.

1. Create a `.env` file in the project root with:

   ```dotenv
   DB_HOST=localhost
   DB_PORT=5432
   DB_NAME=maintidoc
   DB_USER=postgres
   DB_PASSWORD=your-local-password
   OLLAMA_BASE_URL=http://localhost:11434
   LLM_MODEL=qwen:latest
   AGENT_MODEL=qwen3:latest
   VLM_MODEL=qwen3-vl:2b
   ```

2. Start PostgreSQL with pgvector on port `5432`; create the `maintidoc`
   database and enable the `vector` extension. Start Ollama and pull the
   configured models plus `nomic-embed-text`. The LangChain agent model must
   support Ollama tool calling; `qwen3:latest` is the current default.
3. From the repository root, install the project environment and start the app:

   ```powershell
   uv sync
   .\.venv\Scripts\streamlit.exe run app\streamlit_app.py
   ```

   If `uv sync` reports access denied for an ONNX Runtime DLL, close the
   project's open Jupyter kernels and rerun `uv sync`.

4. Upload a PDF (up to 25 MB), wait for indexing, and ask a question. The answer
   panel shows the search tool used and the supporting source pages.

Keep `.env` and source PDFs out of version control. The local environment and
verification details are in [PROJECT_HANDOFF.md](./PROJECT_HANDOFF.md).

## Notebooks and tests

The notebooks under `notebooks/` document Part I in sequence: document
selection, extraction/indexing, image processing, question answering, and
agentic orchestration. Run them with the repository `.venv` Jupyter kernel
after configuring PostgreSQL and Ollama.

Run the automated tests from the project root:

```powershell
uv run python -m unittest discover -s tests -v
```
