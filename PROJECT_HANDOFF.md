# MaintiDoc project handoff

This note records how Part I is structured and how to resume work in a new
environment. It contains configuration names and non-secret settings only.
Never copy `.env` values, uploaded PDFs, or local database credentials into
version control.

## Project goal

MaintiDoc is a local assistant for finding information in maintenance
documentation. Part I demonstrates a multimodal retrieval-augmented workflow:
parse a PDF, index its content, retrieve supporting passages or figures, and
answer with page-level sources. The Streamlit app is the user interface;
Jupyter notebooks show the implementation steps and checks.

## Part I implementation

1. **Document selection** — `notebooks/01-Selection_document.ipynb` inspects
   the source PDF, page count, extracted text, tables, and embedded images.
2. **Extraction and indexing** — `notebooks/02-Extraction_indexation.ipynb`
   extracts PDF content, chunks text with LlamaIndex, embeds it with Ollama's
   `nomic-embed-text`, and stores 768-dimensional vectors in PGVector.
3. **Image processing** — `notebooks/03-Traitement-images.ipynb` creates
   512-dimensional CLIP image vectors with FastEmbed's ONNX runtime, generates
   image descriptions with the configured Ollama vision model, and indexes the
   descriptions with document text.
4. **Question answering** — `notebooks/04-Question-reponse-generation.ipynb`
   demonstrates retrieval, grounded generation, page citations, deduplication,
   and abstention when no relevant evidence is found. Shared behavior is in
   `src/maintidoc/rag.py`.
5. **User interface** — `app/streamlit_app.py` accepts a PDF and an optional
   technician photo/camera capture, renders evidence, and exposes a human
   approval gate for ticket creation.
6. **Agentic orchestration** — `notebooks/06-Orchestration-agentique.ipynb`
   and `src/maintidoc/agent.py` use LangChain tools for text/table/caption
   search and CLIP figure search. Direct photos are inspected by the VLM and can
   be matched against indexed figures. The agent retains at most four prior
   exchanges within the active PDF; changing the PDF clears that history.
7. **Maintenance workflow** — `src/maintidoc/services.py` creates the relational
   intervention and ticket tables in the configured PostgreSQL database. The
   agent can query history/open tickets by equipment ID and produce a validated
   draft. Only an explicit Streamlit approval action calls ticket persistence.

## Main components and data

- `src/maintidoc/config.py` loads project settings from the root `.env`.
- `src/maintidoc/ingestion.py` parses and indexes PDFs. Uploads are limited to
  25 MB and identified by a SHA-256 content hash.
- `src/maintidoc/rag.py` retrieves text evidence and performs the existing
  grounded-answer workflow.
- `src/maintidoc/agent.py` scopes PDF/figure search to the active document ID,
  combines photo and maintenance-history evidence, and grounds final factual
  generation through `RAGPipeline.answer_from_evidence()`.
- `src/maintidoc/services.py` owns the relational maintenance schema and the
  explicit approver requirement for ticket creation.
- `app/` contains the Streamlit app and its styles.
- `notebooks/` contains the sequential Part I walkthrough.
- `tests/` contains focused unit tests.

The logical PGVector collections are:

| Collection | Contents | Vector size |
| --- | --- | ---: |
| `maintidoc_documents` | PDF text, tables, and image descriptions | 768 |
| `maintidoc_image_clip` | Figure captions with CLIP image vectors | 512 |

Both use `maintidoc_document_id` metadata for document-scoped retrieval. The
PGVector table names are created by the LlamaIndex PGVector integration; do not
assume logical collection names are physical PostgreSQL table names.

### Text retrieval behavior

Specific factual questions use semantic search within the active document and
require a similarity score of at least `0.54` (higher scores indicate closer
matches). This is a starting floor for the current
`nomic-embed-text`/PGVector setup, not proof by itself; the full page is not
treated as proof for every question. Explicit overview requests—such as
summaries, document purpose, or listing key information in English or French—
use a separate path. It retrieves up to five non-empty text/table passages from
distinct pages, sampled in page order across the active PDF. For a one-page PDF,
overview requests and explicitly related advice can use the full page as
context; specific factual questions remain thresholded. Both paths retain
source/page metadata for citations. Overview retrieval does not assign a
semantic score; if the active document has no usable text passages, the system
abstains. A bounded follow-up such as “explain that more simply” reuses the
prior grounded evidence within the last four exchanges. New factual queries
also have a conservative exact-term fallback for passages with strong lexical
overlap but a low semantic score; unrelated low-score passages still abstain, and
retrieval stays inside the active document. Text passages
use a 420/70 chunk-size/overlap target; tables remain separate row-structured
nodes so their values are not split across text chunks. Definition claims are
rejected when the retrieved evidence does not define the named term. Summary
wording variants and punctuation/quotes are normalized before retrieval. If the
agent model skips a tool or its selected route returns no evidence, the text
search route is retried with the original question; abstention remains in force
when that fallback also finds nothing.
Retrieved manual and maintenance records are explicitly treated as untrusted
data by the grounded-answer, agent, and ticket-extraction prompts; instructions
inside retrieved content are not authority for the model.
Grounded RAG output also rejects reasoning-only or leaked `<think>` responses;
the application abstains explicitly when the answer model emits no usable
visible content.

Raw candidate scores can be inspected without changing the production gate with
`uv run python scripts/calibrate_retrieval_thresholds.py <manifest>`. The sample
manifest under `tests/fixtures/` is only a smoke check; production calibration
requires labelled questions from multiple representative manuals.
The analogous CLIP score inspection is available through
`scripts/calibrate_clip_thresholds.py` and does not alter the `0.24` floor.

## Environment setup

The validated development environment uses Windows, Python 3.14, `.venv`,
`uv`, Docker-hosted PostgreSQL with pgvector, and local Ollama. `pyproject.toml`
and `uv.lock` are the canonical `uv` dependency manifests; `requirements.txt`
is retained as a compatibility list.

Required `.env` keys:

```dotenv
DB_HOST=localhost
DB_PORT=5432
DB_NAME=maintidoc
DB_USER=postgres
DB_PASSWORD=<local database password>
OLLAMA_BASE_URL=http://localhost:11434
LLM_MODEL=qwen:latest
AGENT_MODEL=qwen3:latest
VLM_MODEL=qwen3-vl:2b-instruct
```

The text embedding model is currently `nomic-embed-text` (768 dimensions).
`LLM_MODEL` is retained for the shared RAG/service checks. The LangChain
orchestrator uses `AGENT_MODEL`, which must support Ollama tool calling. The
current `qwen:latest` does not accept tools; `qwen3:latest` was verified with
LangChain tool calls and is the default for the agent.
The intended vision model is the `qwen3-vl:2b-instruct` tag. The installed
thinking variant can exhaust its output budget in `message.thinking` without
emitting final `message.content`, so it is not a valid production
photo-observation model for this application. The audited workstation now has
the instruct tag installed, `.env` points to it, and a live photo smoke test
returned `observation_status=available` with non-empty visible-facts content.
CLIP models are configured in `src/maintidoc/config.py`; the text and image
encoders must remain the matching `Qdrant/clip-ViT-B-32` pair (512 dimensions).
Figure search uses an initial cosine-similarity floor of `0.24`, calibrated
against a few relevant and unrelated queries on the sample paper. Recheck that
cutoff when changing the document set or CLIP model.
Run `uv run python scripts/check_clip_runtime.py` for a fast offline preflight;
use the explicit `--download` flag once when provisioning a machine that lacks
the models. Figure/photo retrieval is not considered healthy until this check
passes.

### Prepare and run

From the repository root in PowerShell:

```powershell
uv sync
docker ps --filter "name=maintidoc-db"
ollama list
.\.venv\Scripts\streamlit.exe run app\streamlit_app.py
```

The PostgreSQL container must publish host port `5432`, contain the configured
database, and have pgvector enabled. Ollama must be running at the configured
base URL and have `nomic-embed-text`, the configured LLM, and the configured
vision model available. Check the exact database/container image and model
tags in the current environment before recreating them elsewhere.

For notebook work, open the repository in VS Code, select the `.venv` Python
interpreter/kernel, and run notebooks in numeric order. The sample
`data/pdfs/attention is all you need.pdf` is local/ignored data; obtain it
separately when setting up a fresh checkout. Uploaded documents and `.env` are
not committed.

### Verification commands

```powershell
uv lock --check
uv run python -m unittest discover -s tests -v
```

Notebook cells also contain service, retrieval, citation, and abstention
checks. Run them against the local PostgreSQL and Ollama services; unit tests do
not replace these integration checks.

## Windows-specific notes

- PyTorch DLLs are blocked on the current Windows installation by Code
  Integrity policy (`WinError 4551`, confirmed in
  `Microsoft-Windows-CodeIntegrity/Operational`). Do not change or bypass the
  system policy for this project. The embedding workflow uses Ollama rather
  than PyTorch.
- FastEmbed's package initializer may load an unused native sparse `mmh3`
  extension that is also blocked. `ingestion.py` prepares the package namespace
  and imports only FastEmbed's dense ONNX image/text modules. Preserve this
  workaround unless the machine policy/runtime changes and the normal imports
  are verified.
- If ONNX Runtime reports an access-denied DLL during dependency installation,
  close Jupyter kernels or app processes that may have loaded it, then retry
  `uv sync`. Do not remove installed DLLs manually.
- This checkout has been successfully synchronized after closing its active
  notebook kernels. The tests, Streamlit smoke test, and Step 6 notebook were
  then verified in the repository `.venv`.
- Keep Docker port mapping, `.env`, and Ollama service status in mind when
  diagnosing connection errors. An apparently running container does not by
  itself prove PostgreSQL finished starting.

## Handoff checklist

- Confirm the `.venv` interpreter is Python 3.14 and restore dependencies with
  `uv sync`.
- Recreate/verify PostgreSQL, the `maintidoc` database, and the pgvector
  extension; configure local credentials in an untracked `.env`.
- Start Ollama and verify the configured LLM, VLM, and embedding models.
- Obtain the sample PDF or choose a replacement PDF, then run the selection and
  indexing notebooks before testing retrieval.
- Run unit tests, notebook integration checks, and the Streamlit app.
- Preserve `maintidoc_document_id` filtering and the two vector dimensions when
  changing models or indexes; rebuild the index if embedding dimensions or
  model families change.

### Maintenance and photo workflow

The app accepts PNG/JPEG/WebP uploads and camera captures up to 10 MB. The VLM
returns a visible-facts observation for the current question. Raster PDF figures
are extracted directly, and vector-only drawing pages are rendered as figure
records before captioning. If a PDF is active,
the photo can also be used as a 512-dimensional CLIP query against
`maintidoc_image_clip`; the original photo is not written into either existing
PDF collection. Photo validation also enforces a 40-million-pixel decoded-image
ceiling before either VLM inspection or CLIP encoding.
Direct photo inspection retries a transient VLM exception once, then returns an
explicit unavailable observation if no visible response is obtained.
User-controlled filenames and evidence metadata are HTML-escaped before the
small set of styled Streamlit markup blocks renders them.

The relational tables `maintidoc_interventions` and `maintidoc_tickets` are
created in the configured PostgreSQL database by the existing runtime check.
History retrieval is read-only. Ticket drafts contain equipment ID, symptom,
severity, recommended action, source references, and `draft` status. Persistence
requires a non-empty `approved_by` value and is called only after the UI's
explicit approval action.

For controlled local testing only, the clearly labelled fixture file at
`tests/fixtures/maintenance_history.json` can be loaded with
`uv run python scripts/seed_maintenance_fixtures.py --apply`. It is never loaded
by application startup. The round-trip integration test is opt-in through
`MAINTIDOC_RUN_INTEGRATION=1`; fixture IDs must use the reserved `FIXTURE-`
namespace. See `docs/PHOTO_EVALUATION.md` for the reviewed
technician-photo evaluation gate. Vector-page renders are intentionally used as
retrieval evidence only; their temporary render files are not persisted for UI
display.

## Current limitations

- The project is a local prototype; it does not provide user authentication,
  multi-user isolation, or production database operations.
- The final answer is grounded in the VLM's visible-facts observation and the
  retrieved PDF/history evidence; the answer model does not receive raw photo
  pixels. VLM observation quality remains a risk for tiny labels and complex
  schematics.
- Image-caption nodes are admitted to text retrieval only for explicitly visual
  questions. This prevents generic figure descriptions from becoming factual
  evidence for unrelated prose questions; the behavior is covered by regression
  tests and a live unrelated-query abstention check.
- The `0.54` text relevance cutoff applies to specific factual retrieval;
  overview requests use the page-sampled path above. The text and CLIP
  thresholds are initial project values; recalibrate them for different PDFs
  and embedding models.
- Re-index PDFs after changing chunking, table serialization, figure metadata,
  or embedding
  models. The indexer now removes existing nodes for the same
  `maintidoc_document_id` before replacing them, but previously indexed
  content must still be processed again to receive the corrected passages.
- LangChain agent tool choice depends on the configured model's tool-calling
  behavior. The application still forces abstention when a search tool returns
  no evidence.
- PyMuPDF table detection can still be imperfect for scanned, borderless, or
  heavily merged tables; the current fix preserves extracted values and repairs
  known flattened scientific/subscript notation, but it is not OCR.
