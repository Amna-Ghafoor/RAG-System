# RAG System: Vector Retrieval + Cross-Encoder Re-ranking

A small, readable Retrieval-Augmented Generation pipeline in a single file. It chunks documents, embeds them into a vector store, retrieves candidates by cosine similarity, re-ranks them with a cross-encoder, and produces a grounded, cited answer.

```mermaid
flowchart LR
    D[Documents .md / .txt] --> C[Chunker<br/>paragraphs + overlapping windows]
    C --> E[Embedder]
    E --> V[(Vector store<br/>normalised matrix)]
    Q[Query] --> QE[Embed query]
    QE --> V
    V -->|top K by cosine<br/>recall| R[Cross-encoder re-ranker<br/>precision]
    R -->|top N| P[Grounded prompt<br/>with numbered sources]
    P --> L[LLM answer with citations]
```

## Why two stages?

| Stage | Model | Strength | Cost |
|---|---|---|---|
| Vector search | bi-encoder (`all-MiniLM-L6-v2`) | fast, handles paraphrases | one dot product per chunk |
| Re-ranking | cross-encoder (`ms-marco-MiniLM-L-6-v2`) | reads query and chunk together, far more precise | one model pass per candidate |

The bi-encoder casts a wide net over the whole corpus. The cross-encoder is too slow to run on everything, so it only reorders the top K candidates. The CLI prints how each chunk moved, so you can see the re-ranker doing its job:

```
#1 rag.md  vec=0.275 rerank=6.081 (vector rank 3 -> 1, promoted)
```

## Quick start

```bash
pip install -r requirements.txt

# Real models (downloads ~100 MB from Hugging Face on first run)
python rag.py "How long do LFP batteries last?"

# Offline mode: no downloads, no network
python rag.py "How long do LFP batteries last?" --offline
```

To get a generated answer instead of just the grounded prompt:

```bash
export ANTHROPIC_API_KEY=sk-...
export CLAUDE_MODEL=claude-sonnet-4-5   # optional override
python rag.py "Why rerank only the top candidates?"
```

### Options

| Flag | Default | Meaning |
|---|---|---|
| `--docs PATH` | `./docs` | Folder of `.md` / `.txt` files (searched recursively) |
| `-k` | 10 | Candidates fetched from the vector store |
| `-n` | 3 | Chunks kept after re-ranking and sent to the LLM |
| `--offline` | off | Use hashing embeddings + BM25-style re-ranker |

## How it works

- **Chunking** (`chunk_text`): splits on blank lines first so paragraphs stay intact, then slides an 80-word window with 20-word overlap over long paragraphs.
- **Embeddings**: `STEmbedder` (sentence-transformers) or `HashingEmbedder`. Vectors are L2-normalised, so cosine similarity is just a dot product.
- **Vector store** (`VectorStore`): exact in-memory search with NumPy; `save()` / `load()` persist it to `.npz`.
- **Re-ranking**: `CrossEncoderReranker`, or `LexicalReranker` (BM25-style) offline.
- **Generation** (`RAG.answer`): the prompt tells the model to use only the supplied context, cite sources as `[1]`, and say so if the context is insufficient. Without an API key it prints the prompt instead.

## Offline mode: what it is and isn't

`--offline` exists so the pipeline runs anywhere and is easy to test. The hashing embedder matches overlapping words and bigrams and is **not semantic**: it won't connect "car" to "automobile". Use the default models for real retrieval quality.

## Using your own data

Drop `.md` or `.txt` files into `docs/` (or pass `--docs`). The three sample files (solar panels, home batteries, RAG) are just for the demo.

## Extending it

- **Bigger corpus**: replace `VectorStore` with FAISS, Qdrant, or pgvector. The interface is `add(chunks)` and `search(query, k)`.
- **Hybrid search**: combine dense scores with BM25 scores (for example reciprocal rank fusion) before re-ranking. This helps with exact terms such as part numbers.
- **More file types**: add PDF/HTML loaders in `load_corpus`.
- **Evaluation**: build a small set of question-to-expected-chunk pairs and track recall@K before and after re-ranking.

## Limitations

- Exact search is O(corpus size) per query.
- Chunk size and overlap are word-based, not token-based.
- No metadata filtering, no query rewriting, no citation verification.
- The sentence-transformers path has not been run in CI; offline mode has.
