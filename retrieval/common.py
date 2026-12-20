"""Single-paper, CPU-only retrieval with per-paper embedding cache."""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter
from tempfile import NamedTemporaryFile

@dataclass(frozen=True)
class Chunk:
    paper: str
    page: int
    chunk_id: str
    text: str

def chunks_for(path, paper, cfg):
    import pymupdf
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg['chunk_size'], chunk_overlap=cfg['chunk_overlap'])
    with pymupdf.open(path) as doc:
        for page in doc:
            for position, text in enumerate(splitter.split_text(page.get_text())):
                key = json.dumps([paper, page.number + 1, position, text])
                yield Chunk(paper, page.number + 1, hashlib.sha256(key.encode()).hexdigest(), text)

def tokenize(text):
    return re.findall(r'\w+', text.casefold())

def minmax(scores):
    span = float(max(scores) - min(scores))
    return (scores - min(scores)) / span if span else scores * 0

class PaperIndex:
    def __init__(self, chunks, embedder, cfg, cache=None):
        import faiss
        import numpy as np
        from rank_bm25 import BM25Okapi
        self.chunks, self.embedder, self.cfg = list(chunks), embedder, cfg
        if not self.chunks or len({chunk.paper for chunk in self.chunks}) != 1:
            raise ValueError('Expected nonempty chunks from exactly one paper')
        self.lexical = BM25Okapi([tokenize(chunk.text) for chunk in self.chunks])
        key = hashlib.sha256(json.dumps([cfg['embedding'], cfg['embedding_revision'],
              cfg['dimension'], [c.chunk_id for c in self.chunks]]).encode()).hexdigest()
        path = Path(cache) / (key + '.npy') if cache and cfg['embedding_revision'] else None
        self.cache_hit = bool(path and path.exists())
        if self.cache_hit:
            vectors = np.load(path, allow_pickle=False)
        else:
            vectors = self.encode([chunk.text for chunk in self.chunks])
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
                    np.save(temp, vectors, allow_pickle=False)
                Path(temp.name).replace(path)
        if vectors.shape != (len(self.chunks), cfg['dimension']) or not np.isfinite(vectors).all():
            raise ValueError('Invalid embedding vectors')
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
            raise ValueError('Expected normalized embeddings')
        self.index = faiss.IndexFlatIP(cfg['dimension'])
        self.index.add(vectors)

    def encode(self, texts):
        import numpy as np
        return np.ascontiguousarray(self.embedder.encode(texts, normalize_embeddings=True,
            batch_size=self.cfg['batch']), dtype='float32')

    def retrieve(self, question, method, reranker=None):
        import numpy as np
        if method not in ('dense','hybrid','hybrid_reranking'):
            raise ValueError('Unknown retrieval method')
        start = perf_counter()
        scores, ids = self.index.search(self.encode([question]), len(self.chunks))
        aligned = np.empty(len(self.chunks))
        aligned[ids[0]] = scores[0]
        if method != 'dense':
            lexical = self.lexical.get_scores(tokenize(question))
            aligned = self.cfg['dense_weight'] * minmax(aligned) + self.cfg['bm25_weight'] * minmax(lexical)
        limit = self.cfg['candidates'] if method == 'hybrid_reranking' else self.cfg['k']
        ranked = sorted(range(len(aligned)), key=lambda i: (-aligned[i], i))[:limit]
        retrieval = perf_counter() - start
        reranking = 0.0
        if method == 'hybrid_reranking':
            if reranker is None:
                raise ValueError('Cross encoder is required')
            start = perf_counter()
            cross_scores = reranker.predict([(question, self.chunks[i].text) for i in ranked],
                                            batch_size=self.cfg['batch'])
            if len(cross_scores) != len(ranked) or not np.isfinite(cross_scores).all():
                raise ValueError('Invalid reranker scores')
            ranked = [i for i, _ in sorted(zip(ranked, cross_scores), key=lambda pair: -pair[1])]
            reranking = perf_counter() - start
        return [asdict(self.chunks[i]) for i in ranked[:self.cfg['k']]], {
            'retrieval_seconds':retrieval,'reranking_seconds':reranking,
            'candidates':min(limit,len(self.chunks)), 'embedding_cache_hit':self.cache_hit}

def local_embedder(cfg):
    from sentence_transformers import SentenceTransformer
    if not cfg['embedding_revision']:
        raise ValueError('Pin the embedding model commit before loading')
    return SentenceTransformer(cfg['embedding'], revision=cfg['embedding_revision'], device='cpu')

def local_reranker(cfg):
    from sentence_transformers import CrossEncoder
    if not cfg['reranker_revision']:
        raise ValueError('Pin the reranker model commit before loading')
    return CrossEncoder(cfg['reranker'], revision=cfg['reranker_revision'], device='cpu')
