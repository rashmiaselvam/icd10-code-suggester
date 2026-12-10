"""Search the codebook: keyword (BM25), meaning (dense embeddings), or both (hybrid).

Analogy:
  BM25   = a librarian who matches the exact words in your request.
  Dense  = a librarian who understands what you mean ("heart attack" ~ "myocardial infarction").
  Hybrid = ask both, merge their lists with reciprocal rank fusion (RRF).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from nltk.stem import PorterStemmer
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from .codebook import CodeEntry, load_codebook
from .normalize import expand, expand_for_search

_STEM = PorterStemmer()
_STOP = {
    "the", "of", "and", "or", "with", "without", "in", "on", "a", "an", "to", "for",
    "by", "due", "nos", "other", "unspecified", "patient", "pt", "c", "o",
}
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(text: str) -> list[str]:
    return [_STEM.stem(t) for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP]


# ---- exact-term matching (uses ICD-10-CM's own conventions) -----------------
# In the codebook, words in (parentheses) are "nonessential modifiers" and NOS means
# "not otherwise specified", i.e. the default code. So "hypertension (arterial)
# (benign) (essential)" under I10 really says: plain "hypertension" -> I10.
_PAREN_RE = re.compile(r"\([^)]*\)")
_UNSPEC_RE = re.compile(
    r",\s*(unspecified|site not specified|not elsewhere classified).*$"  # "Pneumonia, unspecified organism"
    r"|,?\s*(without complications|uncomplicated)$"                       # "Type 2 DM without complications"
    r"|\bNOS\b|^unspecified\s+",
    re.I,
)
_KEY_STOP = {"the", "of", "a", "an"}

# Defaults the official coding guidelines spell out but the tabular list doesn't
# attach to a single code. E.g. diabetes with type not documented -> E11 (type 2).
GUIDELINE_DEFAULTS = {
    "diabetes mellitus": ["E11.9"],
    "type 2 diabetes mellitus": ["E11.9"],
}


def term_key(text: str) -> frozenset[str]:
    text = _UNSPEC_RE.sub(" ", _PAREN_RE.sub(" ", text))
    return frozenset(_STEM.stem(t) for t in _TOKEN_RE.findall(text.lower()) if t not in _KEY_STOP)


@dataclass
class Hit:
    code: str
    description: str
    score: float


class BM25Retriever:
    """BM25 implemented on a sparse matrix, so scoring 74k codes takes milliseconds."""

    def __init__(self, codebook: dict[str, CodeEntry] | None = None, k1: float = 1.2, b: float = 0.75):
        self.codebook = codebook or load_codebook()
        self.codes = list(self.codebook)
        docs = [self.codebook[c].search_text() for c in self.codes]
        self.vec = CountVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None)
        tf = self.vec.fit_transform(docs).tocsc().astype(np.float32)

        n_docs = tf.shape[0]
        doc_len = np.asarray(tf.sum(axis=1)).ravel()
        avg_len = doc_len.mean()
        df = np.diff(tf.indptr)  # docs containing each term (CSC column counts)
        self.idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)

        # Precompute the BM25 term weight for every (doc, term) cell.
        tf = tf.tocoo()
        denom = tf.data + k1 * (1 - b + b * doc_len[tf.row] / avg_len)
        weights = tf.data * (k1 + 1) / denom
        self.matrix = sparse.csr_matrix((weights, (tf.row, tf.col)), shape=tf.shape).tocsc()

        # exact-term lookup: {token set: [row indices]}
        self.exact: dict[frozenset, list[int]] = {}
        for i, c in enumerate(self.codes):
            e = self.codebook[c]
            for term in [e.description, *e.synonyms]:
                key = term_key(term)
                if key:
                    self.exact.setdefault(key, []).append(i)
        row = {c: i for i, c in enumerate(self.codes)}
        for term, codes in GUIDELINE_DEFAULTS.items():
            self.exact.setdefault(term_key(term), []).extend(row[c] for c in codes if c in row)

    def search(self, query: str, k: int = 20, use_exact: bool = True) -> list[Hit]:
        q = self.vec.transform([expand_for_search(query)])
        if q.nnz == 0:
            return []
        cols = q.indices
        scores = np.asarray(self.matrix[:, cols] @ self.idf[cols]).ravel()
        # Boost codes whose core term is exactly what was asked for.
        boost = scores.max() + 1.0 if use_exact else 0.0
        for variant in {query, expand(query)}:
            for i in self.exact.get(term_key(variant), []):
                scores[i] += boost
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return [
            Hit(self.codes[i], self.codebook[self.codes[i]].description, float(scores[i]))
            for i in top
            if scores[i] > 0
        ]


class DenseRetriever:
    """Embedding search with sentence-transformers. Embeddings are cached to disk.

    Needs `pip install sentence-transformers` and internet the first time (model download).
    Embedding all ~74k codes takes ~1-2 min on a Colab GPU, ~10-15 min on CPU.
    """

    def __init__(
        self,
        codebook: dict[str, CodeEntry] | None = None,
        model_name: str = "BAAI/bge-small-en-v1.5",
        cache_dir: str | Path | None = None,
    ):
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.codebook = codebook or load_codebook()
        self.codes = list(self.codebook)
        self.model = SentenceTransformer(model_name)
        cache_dir = Path(cache_dir or Path(__file__).resolve().parents[2] / "data")
        cache = cache_dir / f"emb_{model_name.replace('/', '_')}.npy"
        if cache.exists():
            self.emb = np.load(cache)
        else:
            texts = [
                self.codebook[c].description + ". " + "; ".join(self.codebook[c].synonyms[:5])
                for c in self.codes
            ]
            self.emb = self.model.encode(
                texts, batch_size=256, normalize_embeddings=True, show_progress_bar=True
            ).astype(np.float32)
            cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(cache, self.emb)

    def search(self, query: str, k: int = 20) -> list[Hit]:
        q = self.model.encode([expand(query)], normalize_embeddings=True)[0]
        scores = self.emb @ q
        top = np.argpartition(-scores, k)[:k]
        top = top[np.argsort(-scores[top])]
        return [Hit(self.codes[i], self.codebook[self.codes[i]].description, float(scores[i])) for i in top]


class HybridRetriever:
    """Reciprocal rank fusion: score = sum over retrievers of 1 / (60 + rank)."""

    def __init__(self, retrievers: list, rrf_k: int = 60, pool: int = 50):
        self.retrievers = retrievers
        self.rrf_k = rrf_k
        self.pool = pool

    def search(self, query: str, k: int = 20) -> list[Hit]:
        fused: dict[str, float] = {}
        desc: dict[str, str] = {}
        for r in self.retrievers:
            for rank, h in enumerate(r.search(query, self.pool)):
                fused[h.code] = fused.get(h.code, 0.0) + 1.0 / (self.rrf_k + rank + 1)
                desc[h.code] = h.description
        ranked = sorted(fused.items(), key=lambda x: -x[1])[:k]
        return [Hit(c, desc[c], s) for c, s in ranked]


def make_retriever(kind: str = "hybrid", **kw):
    """kind: 'bm25' | 'dense' | 'hybrid'. Hybrid silently falls back to BM25 if
    sentence-transformers isn't installed, and says so."""
    codebook = load_codebook()
    if kind == "bm25":
        return BM25Retriever(codebook)
    if kind == "dense":
        return DenseRetriever(codebook, **kw)
    bm25 = BM25Retriever(codebook)
    try:
        dense = DenseRetriever(codebook, **kw)
    except Exception as e:  # missing package or no internet for the model
        print(f"[retrieval] dense search unavailable ({type(e).__name__}: {e}); using BM25 only")
        return bm25
    return HybridRetriever([bm25, dense])
