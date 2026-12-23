"""Text embeddings with all-MiniLM-L6-v2.

Uses FastEmbed (ONNX) when installed, which fits a 512 MB server, and falls back
to sentence-transformers (PyTorch) otherwise. Rebuild the index if you switch.
"""

import logging
import os
import threading
from typing import Any, List

import numpy as np

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
logger = logging.getLogger(__name__)

_cached_model: Any = None
_lock = threading.Lock()


def get_model() -> Any:
    global _cached_model
    with _lock:
        if _cached_model is None:
            logger.info("Loading embedding model: %s", EMBED_MODEL_NAME)
            try:
                from fastembed import TextEmbedding
            except ImportError:
                from sentence_transformers import SentenceTransformer

                _cached_model = SentenceTransformer(EMBED_MODEL_NAME)
            else:
                threads = int(os.environ.get("EMBED_THREADS", "0")) or None
                _cached_model = TextEmbedding(EMBED_MODEL_NAME, threads=threads)
    return _cached_model


def encode_texts(texts: List[str], batch_size: int = 32) -> np.ndarray:
    model = get_model()
    if hasattr(model, "embed"):
        emb = np.array(list(model.embed(texts, batch_size=batch_size)))
    else:
        emb = model.encode(texts, batch_size=batch_size, convert_to_numpy=True)
    emb = emb.astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return emb / np.maximum(norms, 1e-12)
