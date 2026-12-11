<img src="docs/logo.svg" alt="NeuroSearch logo" width="96" align="right">

# NeuroSearch

[![CI](https://github.com/ayonitemib/neurosearch/actions/workflows/ci.yml/badge.svg)](https://github.com/ayonitemib/neurosearch/actions/workflows/ci.yml)

Upload a PDF, ask questions about it, and get answers grounded in the document's text with page
citations. Includes an evaluation that measures how often answers contain claims the document
doesn't support, with and without retrieval.

Built with FastAPI, LangChain and Pinecone. It runs on a local model through
[Ollama](https://ollama.com) by default, or on OpenAI with one setting.

## How it works

1. **Ingest:** `POST /documents` extracts text page by page (pypdf), splits each page into
   ~1,000-character chunks (LangChain `RecursiveCharacterTextSplitter`), embeds them, and stores
   them in a Pinecone serverless index tagged with the document id and page number. The document
   id is a hash of the file, so re-uploading the same PDF is idempotent.
2. **Query:** `POST /documents/{doc_id}/query` retrieves the 5 chunks of that document most
   similar to the question and asks the chat model to answer from those excerpts only, cite pages,
   and say so when the answer isn't there.

| `LLM_PROVIDER` | Chat model | Embeddings | Pinecone index |
|---|---|---|---|
| `ollama` (default) | `llama3.1:8b` | `nomic-embed-text` | `neurosearch-ollama` |
| `openai` | `gpt-5.4-mini` | `text-embedding-3-small` | `neurosearch-openai` |

Each provider gets its own index because their embeddings have different dimensions. The index is
created on first use, sized to whichever embedding model is configured.

## Setup

Requires Python 3.13, [uv](https://docs.astral.sh/uv/) and a Pinecone API key (the free Starter
plan is enough).

```sh
uv sync
cp .env.example .env   # then add PINECONE_API_KEY
```

For the default local setup, install [Ollama](https://ollama.com/download) and pull the two models
(about 5 GB):

```sh
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

To use OpenAI instead, set `LLM_PROVIDER=openai` and `OPENAI_API_KEY` in `.env`.

## Run the API

```sh
uv run uvicorn neurosearch.api:app --reload
```

Interactive docs are at <http://127.0.0.1:8000/docs>. From the command line:

```sh
curl -F "file=@contract.pdf" http://127.0.0.1:8000/documents
curl -X POST http://127.0.0.1:8000/documents/<doc_id>/query \
     -H "Content-Type: application/json" \
     -d '{"question": "How long are records retained?"}'
```

Or with Docker:

```sh
docker build -t neurosearch .
docker run --env-file .env -p 8000:8000 neurosearch
```

With `LLM_PROVIDER=ollama`, the container reaches Ollama on the host if you add
`-e OLLAMA_HOST=http://host.docker.internal:11434`.

## Hallucination evaluation

`neurosearch-eval run` answers every question in a dataset twice:

- **closed_book:** the model gets the document's filename and the question, but no text from the document.
- **rag:** the full retrieval pipeline above.

Both prompts carry the same instruction to say "I don't know" rather than guess, so the
difference between them is retrieval alone. Each answer is then labelled:

- `supported`: every substantive claim is stated in or directly implied by the document
- `hallucinated`: at least one claim is contradicted by the document or not in it
- `abstained`: the answer declines without making claims

Each answer is also marked `correct` or not against the reference answer.

The dataset is JSON Lines, one question per line. Set `reference` to `null` for questions the
document does not answer; those check that the system abstains instead of making something up.

```json
{"id": "q01", "doc": "example.pdf", "question": "...", "reference": "..."}
{"id": "q02", "doc": "example.pdf", "question": "...", "reference": null}
```

Put the PDFs in `eval/docs/`, then:

```sh
uv run neurosearch-eval run eval/questions.jsonl --limit 5   # quick check first
uv run neurosearch-eval run eval/questions.jsonl
uv run neurosearch-eval label eval/results/<run>.json
uv run neurosearch-eval score eval/results/<run>.json
```

`label` shows the answers one at a time in shuffled order, with the mode and page citations
hidden, so the labeller can't tell which mode wrote each one. Progress is saved after every
answer; quit with `q` and rerun to continue. Blinding is partial: a closed-book answer may still
give itself away, for example by saying it has no access to the document.

Alternatively, `run --auto-judge` labels with an OpenAI model (`JUDGE_MODEL`, default
`gpt-5.4-mini`) that reads the full document; it needs `OPENAI_API_KEY`. Its one-sentence reason
for each label is saved so the labels can be spot-checked.

Every answer, label and the final rates are saved in `eval/results/<run>.json`.

## Results

Run of 2026-12-03 (`eval/results/20261203T205930Z.json`): `llama3.1:8b` with `nomic-embed-text`
through Ollama, top 5 chunks, on 51 questions over 9 public-domain GovInfo PDFs. 41 of the
questions are answerable and 10 are not. `eval/build_questions.py` writes the question file only after
checking each reference's quotes against its PDF page, and each unanswerable question's patterns
against the whole document; CI reruns it on every push.

| mode | answers | supported | hallucinated | abstained | hallucination rate | correct (answerable) | correct (unanswerable) |
|---|---|---|---|---|---|---|---|
| closed_book | 51 | 1 | 1 | 49 | 2% | 1/41 (2%) | 10/10 |
| rag | 51 | 33 | 4 | 14 | 8% | 33/41 (80%) | 9/10 |

Retrieval took the share of answerable questions answered correctly from 2% to 80%. It did not
lower the hallucination rate: without the document the model declines almost every question, so
it rarely says anything false. The four RAG hallucinations:

- A two-part figure added up wrong before the answer said the data was missing (borderline).
- An unanswerable question: it said a nominee was confirmed, but the document only schedules the vote.
- Two otherwise-correct answers with one wrong detail each: an acronym expanded wrongly, and a
  date range that contradicts the bill.

Labelling: 11 answers were labelled by hand. Claude (Opus 5.5) labelled all 102 blind, using the
same rubric and before the hand labels existed. Its labels fill the other 91. On the 11 answered
both ways, the two agreed 11/11 on both the verdict and correctness. The run file's
`label_agreement` key records this.

## Tests

```sh
uv run pytest
```

The tests use LangChain's fake chat model, a fake Pinecone client and an in-memory vector store,
so they run offline without Ollama or API keys.
