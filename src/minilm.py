"""Sentence embeddings with all-MiniLM-L6-v2 (384 dimensions).

The original helper in the scratch environment was not kept; this file gives the same interface
(encode(list_of_texts) -> array of shape (n, 384)). The scripts scale the vectors to unit length.
"""
from sentence_transformers import SentenceTransformer

_model = None

def encode(texts):
    global _model
    if _model is None:
        _model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    return _model.encode([t if t else '' for t in texts], batch_size=64, show_progress_bar=False)
