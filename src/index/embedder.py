from typing import List

import logging
import numpy as np
from sentence_transformers import SentenceTransformer


EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
logger = logging.getLogger(__name__)

_cached_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    global _cached_model
    if _cached_model is None:
        logger.info("Loading embedding model: %s", EMBED_MODEL_NAME)
        _cached_model = SentenceTransformer(EMBED_MODEL_NAME)
    return _cached_model


def encode_texts(texts: List[str], batch_size: int = 64) -> np.ndarray:
    model = get_model()
    emb = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return emb.astype(np.float32)