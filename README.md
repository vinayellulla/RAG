# Research Paper Assistant (RAG)

A retrieval-augmented question-answering service over four research papers: *Attention Is All You Need*, *BERT*, *Generative Adversarial Nets* and *An Image is Worth 16x16 Words* (ViT). Ask a question through a REST API and get an answer that cites the passages it came from, or an explicit "not enough information" reply when the papers don't cover the question.

It started as an IT incident assistant (NGINX and Kubernetes troubleshooting docs). Those PDFs had no extractable text layer, so the knowledge base was switched to research papers. The pipeline is document-agnostic: put different files in `data/raw/` and re-run ingestion.

## How it works

```mermaid
flowchart LR
    A["PDF papers (data/raw)"] --> B["Ingestion: parse, clean, chunk, embed"]
    B --> C[("Chroma vector store")]
    Q["POST /questions"] --> D["Retrieval: per-paper search + distance threshold"]
    C --> D
    D --> E["Grounded prompt + Groq LLM"]
    E --> F["Answer with citations, or fallback message"]
    F --> R["JSON response"]
```

1. **Ingestion** (`app/ingestion.py`): loads each PDF page by page, cleans the text, splits it into 1000-character chunks with 150 overlap, embeds them with `sentence-transformers/all-MiniLM-L6-v2`, and stores them in Chroma with `filename` and `page` metadata.
2. **Retrieval** (`app/retrieval.py`): finds the closest chunks by distance (lower means closer). A chunk further than `RELEVANCE_THRESHOLD` (1.2) is never used. Each paper is also searched separately, so a question that mentions two papers can pull evidence from both.
3. **Generation** (`app/rag_chain.py`): the retrieved chunks are numbered and placed in a prompt that tells the model to answer only from them and to cite passage numbers like `[1]`. If nothing is relevant enough, or the model says the context is insufficient, the reply is a fixed fallback message and `grounded` is `false`.
4. **API** (`app/main.py`, `app/schemas.py`): FastAPI with Pydantic validation, structured logging, and clear error codes.

## Quick start

```bash
git clone https://github.com/vinayellulla/RAG.git
cd RAG
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env          # then put your Groq API key in .env
# put your PDFs in data/raw/
python3 -m app.ingestion      # builds data/chroma_db
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs for the interactive API page. A Groq API key is free to create at console.groq.com (free-tier rate limits apply).

## API

`POST /questions`

```bash
curl -X POST http://127.0.0.1:8000/questions \
  -H "Content-Type: application/json" \
  -d '{"question": "What is multi-head attention and why is it used?", "top_k": 5}'
```

Response (abridged):

```json
{
  "answer": "Multi-head attention runs several attention heads in parallel ... [1]",
  "grounded": true,
  "sources": [
    {"id": 1, "filename": "Attention is all you need.pdf", "page": 5, "distance": 0.875}
  ],
  "latency_s": 7.97
}
```

`grounded` is `false` (and `sources` is empty) when the papers don't contain enough information.

| Status | Meaning |
|---|---|
| 200 | Answer returned |
| 422 | Invalid request (question shorter than 3 or longer than 1000 characters, `top_k` outside 1 to 10) |
| 429 | The LLM service rate limit was hit (`Retry-After` header set) |
| 503 | Vector store or LLM service unavailable |
| 504 | The LLM service timed out |
| 500 | Unexpected error (details are logged, not returned) |

`GET /health` returns `{"status": "ok"}`, or 503 if the vector store can't be opened.

## Configuration

Every value can be overridden with an environment variable or `.env`.

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | none | Required for generation |
| `LLM_MODEL` | see `app/config.py` | Groq model name |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 1000 / 150 | Chunking (re-run ingestion after changing) |
| `TOP_K` | 5 | Chunks retrieved per question |
| `RELEVANCE_THRESHOLD` | 1.2 | Maximum distance for a chunk to count as relevant |
| `SOURCE_MARGIN` | 0.6 | How close to the best match a chunk from another paper must be |
| `PER_SOURCE_K` | 3 | Chunks fetched from each paper in the per-paper search |
| `BALANCED_RETRIEVAL` | 1 | 1 = per-paper search, 0 = plain search over all papers |

## Evaluation

`evaluation/questions.json` holds 27 questions: 20 about a single paper, 3 comparison questions that need two papers, and 4 off-topic questions that should be rejected.

```bash
python3 -m evaluation.evaluate          # retrieval only, no API calls
python3 -m evaluation.evaluate --llm    # also runs the full chain (uses Groq quota)
```

Results (top-k 5, chunk 1000/150, threshold 1.2, margin 0.6):

| Metric | Result |
|---|---|
| Right paper in top-k (single-paper questions) | 20/20 |
| Right paper ranked first | 18/20 |
| Mean reciprocal rank | 0.942 |
| Both papers retrieved (comparison questions) | 2/3 |
| Off-topic questions rejected | 4/4 |
| Answerable questions wrongly refused | 0/23 |
| Correct `grounded` flag (full chain) | 27/27 |
| Average time per question (full chain, Groq free tier) | 10.05 s |

**What improved.** The first baseline covered both papers on only 1 of 3 comparison questions. A question naming two papers becomes one blended query, so the search favours one paper. Searching each paper separately and widening the margin to 0.6 raised this to 2/3 without changing any single-paper or rejection result.

**What this does not measure.** The evaluation checks which paper was retrieved and whether the `grounded` flag is right. It does not check page numbers or whether the answer text is correct, and 27 questions is a small set.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The API tests replace the RAG chain with a fake one, so they need no models, vector store or API key. They cover validation, the response shape, and each error code.

## Docker

<!-- Verify this section by running the commands before publishing. -->

```bash
docker build -t research-assistant .
docker run --rm -p 8000:8000 --env-file .env research-assistant
```

The image uses CPU-only PyTorch, includes the embedding model, and builds the vector store from `data/raw/` at build time. The API key is passed at runtime and is not stored in the image.

## Known limitations

- **A comparison question can miss one paper.** In the evaluation, "How do positional encodings in the Transformer compare with position embeddings in ViT?" retrieves ViT but not the Transformer passage. The Transformer chunk scores about 1.14 against the blended question, too far for the margin. Splitting comparison questions into one query per paper would address this.
- **`top_k` is not a strict cap.** When several papers match, up to `2 x top_k` chunks are returned, and `sources` lists the retrieved chunks, not only the ones the answer cites.
- **PDF extraction is imperfect.** Equations, tables and two-column layouts can come out garbled. Answers may contain LaTeX, which clients must render.
- **Retrieval can vary slightly between runs** for questions far from every paper. This was observed in testing; the likely cause is approximate nearest-neighbour search, but it was not confirmed. It did not change any pass or fail result.
- **Free-tier limits.** Groq's free tier has rate limits, so heavy use returns 429 errors.
- **Scanned or vector-outline PDFs have no text to extract.** The original NGINX and Kubernetes PDFs were like this. OCR or Markdown source files would be needed.

## Project structure

```
app/
  config.py            settings (paths, chunking, retrieval, LLM)
  ingestion.py         PDF loading, cleaning, chunking, embedding, Chroma
  retrieval.py         search, per-paper retrieval, distance threshold
  rag_chain.py         grounded prompt, LLM call, citations, fallback
  schemas.py           Pydantic request and response models
  main.py              FastAPI application
  query_retrieval.py   command-line tool to inspect retrieved chunks
evaluation/
  questions.json       27 test questions
  evaluate.py          evaluation script
tests/
  test_api.py          API tests
data/raw/              source PDFs (the vector store in data/chroma_db is generated)
Dockerfile
requirements.txt
requirements-dev.txt
.env.example
```

Check the license of each paper before redistributing the PDFs. They are from arXiv.
