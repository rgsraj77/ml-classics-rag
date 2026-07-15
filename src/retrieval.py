"""Hybrid retrieval for a corpus-agnostic RAG search system.

Ported unchanged from the evaluated coursework pipeline (originally built and
evaluated on a university policy corpus), with the synonym map adapted to
machine-learning vocabulary:
- Tokenisation with stopword filtering
- Controlled synonym query expansion
- BM25 (k1=1.2, b=0.5) with section-title boosting
- TF-IDF Vector Space Model (sublinear TF) with the same boosting
- Reciprocal Rank Fusion (k=60)
"""

import string

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

TOP_K = 10
SCORE_THRESHOLD = 0.01

STOP_WORDS = {
    'a', 'an', 'the', 'is', 'it', 'in', 'on', 'at', 'to', 'for', 'of', 'and', 'or',
    'be', 'by', 'as', 'are', 'was', 'were', 'with', 'this', 'that', 'from', 'have',
    'has', 'had', 'not', 'but', 'they', 'their', 'them', 'its', 'if', 'any', 'all',
    'may', 'shall', 'will', 'can', 'do', 'does', 'such', 'each', 'which', 'who',
    'also', 'into', 'than', 'then', 'when', 'where', 'there', 'been', 'more', 'one',
    'under', 'about', 'would', 'should', 'must', 'upon', 'within', 'without',
    'other', 'these', 'those', 'between', 'through', 'during', 'before', 'after',
}

SYNONYM_MAP = {
    'attention': ['self-attention', 'multi-head', 'transformer', 'query', 'key'],
    'transformer': ['attention', 'encoder', 'decoder', 'self-attention'],
    'embedding': ['representation', 'vector', 'encoding', 'embeddings'],
    'pretraining': ['pre-training', 'pretrained', 'unsupervised', 'finetuning'],
    'finetuning': ['fine-tuning', 'adaptation', 'transfer', 'downstream'],
    'training': ['optimisation', 'optimization', 'learning', 'convergence'],
    'optimizer': ['adam', 'sgd', 'gradient', 'momentum', 'optimiser'],
    'regularization': ['dropout', 'regularisation', 'overfitting', 'penalty'],
    'dropout': ['regularization', 'overfitting', 'co-adaptation'],
    'normalization': ['batchnorm', 'normalisation', 'layernorm', 'covariate'],
    'convolution': ['convolutional', 'cnn', 'filter', 'kernel'],
    'residual': ['skip', 'shortcut', 'identity', 'resnet'],
    'generative': ['generator', 'generation', 'sampling', 'synthesis'],
    'diffusion': ['denoising', 'noise', 'reverse', 'score'],
    'adversarial': ['discriminator', 'generator', 'gan', 'minimax'],
    'retrieval': ['retriever', 'search', 'ranking', 'relevance'],
    'rag': ['retrieval', 'augmented', 'generation', 'grounded'],
    'language': ['nlp', 'text', 'linguistic', 'tokens'],
    'translation': ['nmt', 'bleu', 'sequence', 'decoder'],
    'classification': ['classifier', 'accuracy', 'labels', 'softmax'],
    'segmentation': ['mask', 'pixel', 'unet', 'localization'],
    'reinforcement': ['reward', 'policy', 'agent', 'q-learning'],
    'reward': ['return', 'policy', 'agent', 'environment'],
    'prompting': ['prompt', 'few-shot', 'in-context', 'zero-shot'],
    'reasoning': ['chain-of-thought', 'rationale', 'steps', 'arithmetic'],
    'scaling': ['parameters', 'capacity', 'size', 'compute'],
    'benchmark': ['dataset', 'evaluation', 'sota', 'baseline'],
    'accuracy': ['performance', 'error', 'score', 'metric'],
    'loss': ['objective', 'cost', 'cross-entropy', 'likelihood'],
    'gradient': ['backpropagation', 'derivative', 'descent', 'update'],
    'learning': ['training', 'rate', 'schedule', 'warmup'],
    'image': ['visual', 'vision', 'pixel', 'imagenet'],
    'boosting': ['ensemble', 'trees', 'xgboost', 'gbm'],
    'overfitting': ['generalization', 'regularization', 'validation'],
    'architecture': ['model', 'network', 'design', 'layers'],
    'tokens': ['tokenization', 'subword', 'vocabulary', 'wordpiece'],
    'inference': ['prediction', 'decoding', 'generation', 'test'],
    'parameters': ['weights', 'trainable', 'capacity', 'size'],
}


def tokenise(text):
    text = text.lower().translate(str.maketrans('', '', string.punctuation))
    return [t for t in text.split() if t not in STOP_WORDS and len(t) > 1]


def expand_query(query):
    tokens = tokenise(query)
    expanded = set(tokens)
    for t in tokens:
        if t in SYNONYM_MAP:
            for syn in SYNONYM_MAP[t]:
                expanded.update(tokenise(syn))
    return list(expanded)


def load_chunks(csv_path):
    """Load the chunk corpus CSV and de-duplicate chunk ids."""
    df = pd.read_csv(csv_path)
    df = df.rename(columns={
        'chunk_text': 'text',
        'section_title': 'source_title',
    })
    seen = {}
    new_ids = []
    for cid in df['chunk_id']:
        if cid in seen:
            seen[cid] += 1
            new_ids.append(f'{cid}_s{seen[cid]}')
        else:
            seen[cid] = 0
            new_ids.append(cid)
    df['chunk_id'] = new_ids
    return df.to_dict(orient='records')


class HybridRetriever:
    """BM25 + VSM indexes over section-level chunks, fused with RRF."""

    def __init__(self, chunks):
        self.chunks = chunks
        # Section-title boosting: title prepended twice as a soft field boost.
        boosted = [
            c['source_title'] + ' ' + c['source_title'] + ' ' + c['text']
            for c in chunks
        ]
        self.bm25 = BM25Okapi([tokenise(t) for t in boosted], k1=1.2, b=0.5)
        self.vectorizer = TfidfVectorizer(
            tokenizer=tokenise, token_pattern=None, sublinear_tf=True,
        )
        self.vsm_matrix = self.vectorizer.fit_transform(boosted)

    def _bm25(self, query, top_k):
        scores = self.bm25.get_scores(expand_query(query))
        ranked = np.argsort(scores)[::-1][:top_k]
        return [{**self.chunks[i], 'score': float(scores[i]), 'rank': r + 1}
                for r, i in enumerate(ranked) if scores[i] > 0]

    def _vsm(self, query, top_k):
        q_vec = self.vectorizer.transform([' '.join(expand_query(query))])
        sims = cosine_similarity(q_vec, self.vsm_matrix).flatten()
        ranked = np.argsort(sims)[::-1][:top_k]
        return [{**self.chunks[i], 'score': float(sims[i]), 'rank': r + 1}
                for r, i in enumerate(ranked) if sims[i] > 0]

    @staticmethod
    def _rrf(bm25_results, vsm_results, k=60, top_k=TOP_K):
        scores, store = {}, {}
        for i, hit in enumerate(bm25_results):
            cid = hit['chunk_id']
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + i + 1)
            store[cid] = hit
        for i, hit in enumerate(vsm_results):
            cid = hit['chunk_id']
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + i + 1)
            store.setdefault(cid, hit)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [{**store[cid], 'score': s, 'rank': r + 1}
                for r, (cid, s) in enumerate(ranked)]

    def retrieve(self, query, model='rrf', top_k=TOP_K, threshold=SCORE_THRESHOLD):
        if model == 'bm25':
            results = self._bm25(query, top_k)
        elif model == 'vsm':
            results = self._vsm(query, top_k)
        elif model == 'rrf':
            results = self._rrf(self._bm25(query, top_k), self._vsm(query, top_k),
                                top_k=top_k)
        else:
            raise ValueError(f"Unknown model '{model}'. Choose: 'bm25', 'vsm', 'rrf'.")
        return [r for r in results if r['score'] >= threshold]
