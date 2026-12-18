from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_CHUNK_SIZE = 800
DEFAULT_OVERLAP = 150
DEFAULT_TOP_K = 5
INDEX_VERSION = 3
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# I keep these settings together because changing them changes the index.

STOP_WORDS = {
    "a", "about", "after", "again", "all", "also", "am", "an", "and", "are", "as", "at", "be", "because",
    "been", "before", "being", "but", "by", "can", "could", "did", "do", "does", "for", "from", "get",
    "give", "had", "has", "have", "how", "i", "if", "in", "into", "is", "it", "its", "me", "my", "of",
    "on", "or", "our", "should", "so", "some", "tell", "that", "the", "their", "there", "these", "they",
    "this", "to", "us", "was", "we", "were", "what", "when", "where", "which", "who", "why", "will", "with",
    "would", "you", "your",
}


@dataclass(frozen=True)
class Chunk:
    source: str
    chunk_id: str
    text: str


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float
    overlap: float


def tokenize(text: str) -> list[str]:
    # Remove common question words before comparing the text.
    words = re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text.lower())
    terms: list[str] = []
    for word in words:
        if word in STOP_WORDS or len(word) <= 1:
            continue
        # This covers simple pairs such as basket and baskets.
        if word.endswith("ies") and len(word) > 4:
            word = word[:-3] + "y"
        elif word.endswith("ing") and len(word) > 5:
            word = word[:-3]
        elif word.endswith("es") and len(word) > 4:
            word = word[:-2]
        elif word.endswith("s") and len(word) > 3:
            word = word[:-1]
        terms.append(word)
    return terms


def chunk_text(text: str, size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP) -> list[str]:
    # If a fact crosses the boundary, the overlap gives it another chance.
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("chunk size must be positive and overlap must be smaller than size")
    clean = re.sub(r"\n{3,}", "\n\n", text.replace("\r\n", "\n")).strip()
    if not clean:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(clean):
        end = min(start + size, len(clean))
        if end < len(clean):
            boundary = clean.rfind(" ", start + size // 2, end)
            if boundary > start:
                end = boundary
        piece = clean[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(clean):
            break
        # Start the next chunk with the last part of this one.
        start = max(end - overlap, start + 1)
    return chunks


def load_chunks(documents_dir: Path, size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP) -> list[Chunk]:
    if not documents_dir.exists():
        raise FileNotFoundError(f"documents directory does not exist: {documents_dir}")
    chunks: list[Chunk] = []
    paths = sorted(path for path in documents_dir.rglob("*") if path.is_file() and path.suffix.lower() in {".md", ".txt"})
    if not paths:
        raise ValueError(f"no .md or .txt documents found in {documents_dir}")
    for path in paths:
        # Save the filename now because it is used later in the citation.
        relative = path.relative_to(documents_dir).as_posix()
        source_stem = Path(relative).with_suffix("").as_posix().replace("/", "-")
        text = path.read_text(encoding="utf-8")
        for number, piece in enumerate(chunk_text(text, size, overlap), start=1):
            chunks.append(Chunk(relative, f"{source_stem}-chunk-{number:03d}", piece))
    return chunks


def _corpus_signature(chunks: list[Chunk], size: int, overlap: int) -> str:
    digest = hashlib.sha256()
    digest.update(f"{INDEX_VERSION}:{size}:{overlap}".encode())
    for chunk in chunks:
        digest.update(chunk.source.encode())
        digest.update(chunk.chunk_id.encode())
        digest.update(chunk.text.encode())
    return digest.hexdigest()


class TfidfEmbedder:
    def __init__(self, vocabulary: list[str], idf: list[float]) -> None:
        self.vocabulary = vocabulary
        self.index = {term: position for position, term in enumerate(vocabulary)}
        self.idf = idf

    @classmethod
    def build(cls, chunks: list[Chunk]) -> tuple["TfidfEmbedder", list[list[float]]]:
        # This is only used if the MiniLM model is not available.
        document_terms = [set(tokenize(chunk.text)) for chunk in chunks]
        vocabulary = sorted({term for terms in document_terms for term in terms})
        document_count = max(len(chunks), 1)
        idf = [math.log((1 + document_count) / (1 + sum(term in terms for terms in document_terms))) + 1 for term in vocabulary]
        embedder = cls(vocabulary, idf)
        return embedder, [embedder.embed(chunk.text) for chunk in chunks]

    def embed(self, text: str) -> list[float]:
        counts: dict[str, int] = {}
        for term in tokenize(text):
            counts[term] = counts.get(term, 0) + 1
        vector = [0.0] * len(self.vocabulary)
        for term, count in counts.items():
            position = self.index.get(term)
            if position is not None:
                vector[position] = (1 + math.log(count)) * self.idf[position]
        length = math.sqrt(sum(value * value for value in vector))
        return [value / length for value in vector] if length else vector


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        from sentence_transformers import SentenceTransformer

        # Documents and questions have to use the same model.
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def embed(self, text: str) -> list[float]:
        vector = self.model.encode([text], normalize_embeddings=True, convert_to_numpy=True)[0]
        return vector.tolist()

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return vectors.tolist()


class RagIndex:
    def __init__(self, chunks: list[Chunk], embedder: TfidfEmbedder, vectors: list[list[float]]) -> None:
        self.chunks = chunks
        self.embedder = embedder
        self.vectors = vectors

    @classmethod
    def load_or_build(cls, documents_dir: Path, index_path: Path, size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP) -> "RagIndex":
        chunks = load_chunks(documents_dir, size, overlap)
        signature = _corpus_signature(chunks, size, overlap)
        requested_backend = os.getenv("RAG_EMBEDDING_BACKEND", "sentence-transformers").strip().lower()
        if requested_backend not in {"sentence-transformers", "tfidf"}:
            raise ValueError("RAG_EMBEDDING_BACKEND must be sentence-transformers or tfidf")
        if index_path.exists():
            try:
                saved = json.loads(index_path.read_text(encoding="utf-8"))
                backend_matches_request = saved.get("embedding_backend") == requested_backend
                if saved.get("signature") == signature and backend_matches_request:
                    # Nothing changed, so I can reuse the saved vectors.
                    if saved.get("embedding_backend") == "sentence-transformers":
                        embedder = SentenceTransformerEmbedder(saved.get("embedding_model", EMBEDDING_MODEL))
                    else:
                        embedder = TfidfEmbedder(saved["vocabulary"], saved["idf"])
                    saved_chunks = [Chunk(item["source"], item["chunk_id"], item["text"]) for item in saved["chunks"]]
                    return cls(saved_chunks, embedder, [item["vector"] for item in saved["chunks"]])
            except (OSError, ImportError, KeyError, TypeError, RuntimeError, ValueError, json.JSONDecodeError):
                pass
        if requested_backend == "sentence-transformers":
            try:
                embedder: Any = SentenceTransformerEmbedder()
                vectors = embedder.embed_many([chunk.text for chunk in chunks])
                backend = "sentence-transformers"
            except (ImportError, OSError, RuntimeError, ValueError):
                # If MiniLM cannot load, keep the command usable with TF-IDF.
                embedder, vectors = TfidfEmbedder.build(chunks)
                backend = "tfidf"
        else:
            embedder, vectors = TfidfEmbedder.build(chunks)
            backend = "tfidf"
        index_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": INDEX_VERSION,
            "signature": signature,
            "chunk_size": size,
            "overlap": overlap,
            "embedding_backend": backend,
            "embedding_model": getattr(embedder, "model_name", None),
            "vocabulary": getattr(embedder, "vocabulary", []),
            "idf": getattr(embedder, "idf", []),
            "chunks": [{"source": chunk.source, "chunk_id": chunk.chunk_id, "text": chunk.text, "vector": vector} for chunk, vector in zip(chunks, vectors)],
        }
        index_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return cls(chunks, embedder, vectors)

    def search(self, question: str, top_k: int = DEFAULT_TOP_K) -> list[SearchResult]:
        # The vectors are normalized, so the dot product is cosine similarity.
        query_vector = self.embedder.embed(question)
        query_terms = set(tokenize(question))
        if not query_terms:
            return []
        scored: list[SearchResult] = []
        for chunk, vector in zip(self.chunks, self.vectors):
            # Both embedding options return normalized vectors.
            score = sum(left * right for left, right in zip(query_vector, vector))
            chunk_terms = set(tokenize(chunk.text))
            overlap = len(query_terms & chunk_terms) / len(query_terms)
            scored.append(SearchResult(chunk, score, overlap))
        def ranking_key(result: SearchResult) -> tuple[float, float, float]:
            matched = query_terms & set(tokenize(result.chunk.text))
            if hasattr(self.embedder, "idf") and hasattr(self.embedder, "index"):
                weighted_overlap = sum(self.embedder.idf[self.embedder.index[term]] for term in matched)
                total_weight = sum(self.embedder.idf[self.embedder.index[term]] for term in query_terms if term in self.embedder.index)
                weighted_overlap = weighted_overlap / total_weight if total_weight else 0.0
            else:
                weighted_overlap = len(matched) / len(query_terms)
            return (result.score + 1.0 * weighted_overlap, result.score, result.overlap)

        scored.sort(key=ranking_key, reverse=True)
        return scored[:top_k]


def _supported(results: list[SearchResult]) -> bool:
    if not results:
        return False
    # A weak top result should become a refusal, not a guess.
    best = results[0]
    return best.score >= 0.12 and best.overlap >= 0.15


def _sentences(text: str) -> list[str]:
    clean = re.sub(r"(?m)^#+.*(?:\n|$)", "", text)
    return [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+|\n+", clean) if sentence.strip()]


def _local_answer(question: str, results: list[SearchResult]) -> dict[str, Any]:
    question_terms = set(tokenize(question))
    # I use the strongest chunk here so unrelated facts do not get mixed.
    evidence_results = results[:1]
    term_frequency = {
        term: sum(term in set(tokenize(result.chunk.text)) for result in evidence_results)
        for term in question_terms
    }
    evidence: list[tuple[float, SearchResult, str]] = []
    for result in evidence_results:
        for sentence in _sentences(result.chunk.text):
            matched = question_terms & set(tokenize(sentence))
            if matched:
                specificity = sum(2.0 if term_frequency[term] == 1 else 1.0 for term in matched)
                evidence.append((specificity + result.score, result, sentence))
    evidence.sort(key=lambda item: item[0], reverse=True)
    selected: list[tuple[SearchResult, str]] = []
    seen_sentences: set[str] = set()
    for _, result, sentence in evidence:
        if sentence in seen_sentences:
            continue
        selected.append((result, sentence))
        seen_sentences.add(sentence)
        if len(selected) == 2:
            break
    if not selected:
        selected = [(results[0], results[0].chunk.text)]
    citations: list[dict[str, str]] = []
    seen_chunks: set[str] = set()
    for result, _ in selected:
        if result.chunk.chunk_id not in seen_chunks:
            citations.append({"source": result.chunk.source, "chunk_id": result.chunk.chunk_id})
            seen_chunks.add(result.chunk.chunk_id)
    return {"answer": " ".join(sentence for _, sentence in selected), "citations": citations}


def _gemini_answer(question: str, results: list[SearchResult], api_key: str) -> dict[str, Any] | None:
    # Only the chunks found by search go into the model prompt.
    evidence = "\n\n".join(f"SOURCE: {result.chunk.source}\nCHUNK_ID: {result.chunk.chunk_id}\nTEXT:\n{result.chunk.text}" for result in results)
    prompt = (
        "Answer the question using only the evidence below. If the evidence does not support an answer, return exactly "
        "{\"answer\":\"I don't know based on the documents.\",\"citations\":[]} . Return JSON with answer and citations. "
        "Every citation must use an exact source and chunk_id from the evidence.\n\n"
        f"QUESTION: {question}\n\nEVIDENCE:\n{evidence}"
    )
    model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    body = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"responseMimeType": "application/json", "temperature": 0}}
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
        answer = json.loads(payload["candidates"][0]["content"]["parts"][0]["text"])
        allowed = {(result.chunk.source, result.chunk.chunk_id) for result in results}
        # Ignore any citation ID that was not in the retrieved list.
        citations = [{"source": item["source"], "chunk_id": item["chunk_id"]} for item in answer.get("citations", []) if (item.get("source"), item.get("chunk_id")) in allowed]
        if not isinstance(answer.get("answer"), str) or not answer["answer"].strip():
            return None
        if answer["answer"].lower().startswith("i don't know"):
            return {"answer": "I don't know based on the documents.", "citations": []}
        return {"answer": answer["answer"].strip(), "citations": citations}
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError):
        return None


def answer_question(index: RagIndex, question: str, top_k: int = DEFAULT_TOP_K) -> dict[str, Any]:
    # Search first. Answer generation only happens after retrieval.
    results = index.search(question, top_k)
    if not _supported(results):
        return {"answer": "I don't know based on the documents.", "citations": []}
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key:
        model_answer = _gemini_answer(question, results, api_key)
        if model_answer is not None and model_answer["citations"]:
            return model_answer
    return _local_answer(question, results)
