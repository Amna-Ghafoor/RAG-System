"""
RAG system: chunking -> embeddings -> vector retrieval -> re-ranking -> answer.

Pipeline
  1. load + chunk documents (overlapping word windows, heading-aware)
  2. embed chunks into a normalised matrix  (the "vector store")
  3. retrieve top-K by cosine similarity     (fast, recall-oriented)
  4. re-rank the K candidates with a cross-encoder (slow, precision-oriented)
  5. build a grounded prompt and (optionally) call an LLM, with citations

Backends (auto-selected, override with flags):
  embedder : sentence-transformers  | hashing   (offline, no downloads)
  reranker : cross-encoder          | lexical   (offline)
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, re
from dataclasses import dataclass
from pathlib import Path
import numpy as np

TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("a an the of to and or is are in on for with as by it its this that be at from can how what".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


# ----------------------------------------------------------------- chunking
@dataclass
class Chunk:
    id: int
    source: str
    text: str


def chunk_text(text: str, source: str, start_id: int, size: int = 80, overlap: int = 20) -> list[Chunk]:
    """Split on blank lines first (keeps paragraphs intact), then window long paragraphs."""
    chunks, cid = [], start_id
    for para in re.split(r"\n\s*\n", text.strip()):
        words = para.split()
        if not words:
            continue
        step = max(size - overlap, 1)
        for i in range(0, len(words), step):
            chunks.append(Chunk(cid, source, " ".join(words[i:i + size])))
            cid += 1
            if i + size >= len(words):
                break
    return chunks


def load_corpus(folder: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    for p in sorted(Path(folder).glob("**/*")):
        if p.suffix.lower() in {".md", ".txt"}:
            chunks += chunk_text(p.read_text(encoding="utf-8"), p.name, len(chunks))
    return chunks


# --------------------------------------------------------------- embeddings
class HashingEmbedder:
    """Offline fallback: signed feature hashing of unigrams+bigrams. Not semantic, but deterministic."""
    def __init__(self, dim: int = 512):
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for r, t in enumerate(texts):
            toks = tokenize(t)
            feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
            for f in feats:
                h = int(hashlib.md5(f.encode()).hexdigest(), 16)
                out[r, h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        return _normalise(out)


class STEmbedder:
    def __init__(self, name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(name)

    def encode(self, texts: list[str]) -> np.ndarray:
        return _normalise(self.model.encode(texts, convert_to_numpy=True).astype(np.float32))


def _normalise(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.clip(n, 1e-9, None)


# ------------------------------------------------------------- vector store
class VectorStore:
    """In-memory exact cosine search. Swap for FAISS/pgvector/Qdrant when the corpus grows."""
    def __init__(self, embedder):
        self.embedder, self.chunks, self.matrix = embedder, [], None

    def add(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.matrix = self.embedder.encode([c.text for c in chunks])

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        q = self.embedder.encode([query])[0]
        scores = self.matrix @ q                      # cosine, since rows are unit length
        top = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in top]

    def save(self, path: str):
        np.savez(path, matrix=self.matrix, chunks=json.dumps([c.__dict__ for c in self.chunks]))

    def load(self, path: str):
        d = np.load(path, allow_pickle=False)
        self.matrix = d["matrix"]
        self.chunks = [Chunk(**c) for c in json.loads(str(d["chunks"]))]


# ----------------------------------------------------------------- reranker
class LexicalReranker:
    """Offline fallback: BM25-style score of query terms against each candidate."""
    def __init__(self, corpus: list[Chunk]):
        self.df: dict[str, int] = {}
        for c in corpus:
            for t in set(tokenize(c.text)):
                self.df[t] = self.df.get(t, 0) + 1
        self.n = len(corpus)
        self.avg = sum(len(tokenize(c.text)) for c in corpus) / max(self.n, 1)

    def score(self, query: str, pairs: list[Chunk]) -> list[float]:
        q, k1, b, out = tokenize(query), 1.5, 0.75, []
        for c in pairs:
            toks = tokenize(c.text)
            s = 0.0
            for t in set(q):
                tf = toks.count(t)
                if not tf:
                    continue
                idf = math.log(1 + (self.n - self.df.get(t, 0) + .5) / (self.df.get(t, 0) + .5))
                s += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(toks) / self.avg))
            out.append(s)
        return out


class CrossEncoderReranker:
    def __init__(self, name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(name)

    def score(self, query: str, pairs: list[Chunk]) -> list[float]:
        return [float(s) for s in self.model.predict([(query, c.text) for c in pairs])]


# ------------------------------------------------------------------ pipeline
@dataclass
class Hit:
    chunk: Chunk
    vector_score: float
    rerank_score: float
    vector_rank: int
    final_rank: int


class RAG:
    def __init__(self, corpus: list[Chunk], embedder, reranker):
        self.store, self.reranker = VectorStore(embedder), reranker
        self.store.add(corpus)

    def retrieve(self, query: str, k_retrieve: int = 10, k_final: int = 3) -> list[Hit]:
        cands = self.store.search(query, k_retrieve)                       # stage 1: recall
        scores = self.reranker.score(query, [c for c, _ in cands])         # stage 2: precision
        order = sorted(range(len(cands)), key=lambda i: -scores[i])[:k_final]
        return [Hit(cands[i][0], cands[i][1], scores[i], i + 1, r + 1) for r, i in enumerate(order)]

    def answer(self, query: str, hits: list[Hit]) -> str:
        context = "\n\n".join(f"[{i}] ({h.chunk.source}) {h.chunk.text}" for i, h in enumerate(hits, 1))
        prompt = ("Answer using ONLY the context. Cite sources like [1]. "
                  "If the context is insufficient, say so.\n\n"
                  f"Context:\n{context}\n\nQuestion: {query}")
        if os.getenv("ANTHROPIC_API_KEY"):
            import anthropic
            r = anthropic.Anthropic().messages.create(
                model=os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5"), max_tokens=500,
                messages=[{"role": "user", "content": prompt}])
            return r.content[0].text
        return "(no ANTHROPIC_API_KEY set - showing the grounded prompt that would be sent)\n\n" + prompt


def build(docs: str, offline: bool) -> RAG:
    corpus = load_corpus(docs)
    if offline:
        return RAG(corpus, HashingEmbedder(), LexicalReranker(corpus))
    return RAG(corpus, STEmbedder(), CrossEncoderReranker())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query")
    ap.add_argument("--docs", default=str(Path(__file__).parent / "docs"))
    ap.add_argument("--offline", action="store_true", help="hashing embeddings + lexical reranker, no model downloads")
    ap.add_argument("-k", type=int, default=10, help="candidates fetched from the vector store")
    ap.add_argument("-n", type=int, default=3, help="chunks kept after re-ranking")
    a = ap.parse_args()
    rag = build(a.docs, a.offline)
    hits = rag.retrieve(a.query, a.k, a.n)
    print(f"\nQuery: {a.query}\n")
    for h in hits:
        moved = h.vector_rank - h.final_rank
        arrow = f"(vector rank {h.vector_rank} -> {h.final_rank}" + (", promoted)" if moved > 0 else ")")
        print(f"#{h.final_rank} {h.chunk.source}  vec={h.vector_score:.3f} rerank={h.rerank_score:.3f} {arrow}")
        print(f"   {h.chunk.text[:160]}...\n")
    print(rag.answer(a.query, hits))


if __name__ == "__main__":
    main()
