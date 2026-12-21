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
- Uses a LangChain agent to select text or figure search, while the final factual
  wording is regenerated from the retrieved evidence.
- Accepts a direct technician photo or camera capture. Photos are inspected by
  the configured Ollama vision model and can be matched to indexed PDF figures;
  they remain case evidence and are not mixed into PDF document scope.
- Keeps the last four exchanges of chat context. Bounded follow-ups reuse prior
  grounded evidence while remaining inside the active document.
- Queries intervention history by equipment ID and can prepare a validated
  maintenance-ticket draft. Ticket creation requires an explicit approval
  checkbox and button in the UI.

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
   VLM_MODEL=qwen3-vl:2b-instruct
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

4. Upload a PDF (up to 25 MB), optionally upload or capture a technician photo,
   enter an equipment ID when intervention history is needed, and ask a question.
   Requests to prepare a ticket produce a draft; creation remains behind the
   human approval gate.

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
