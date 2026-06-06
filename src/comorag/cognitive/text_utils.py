import re
from difflib import SequenceMatcher
from typing import Iterable, List, Sequence

import numpy as np


_TOKEN_PATTERN = re.compile(r"[\w\u4e00-\u9fff]+", re.UNICODE)


def normalize_text(text: str) -> str:


    if text is None:
        return ""
    return " ".join(_TOKEN_PATTERN.findall(str(text).lower()))


def tokenize(text: str) -> List[str]:


    normalized = normalize_text(text)
    return normalized.split() if normalized else []


def lexical_similarity(left: str, right: str) -> float:


    left_tokens = set(tokenize(left))
    right_tokens = set(tokenize(right))
    if not left_tokens and not right_tokens:
        return 1.0
    if not left_tokens or not right_tokens:
        return 0.0
    overlap = len(left_tokens & right_tokens) / max(1, len(left_tokens | right_tokens))
    edit_ratio = SequenceMatcher(None, normalize_text(left), normalize_text(right)).ratio()
    return 0.65 * overlap + 0.35 * edit_ratio


def cosine_similarity(query_embedding: np.ndarray, candidate_embeddings: Sequence[np.ndarray]) -> List[float]:


    if query_embedding is None or len(candidate_embeddings) == 0:
        return []

    query_vec = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
    query_norm = np.linalg.norm(query_vec)
    if query_norm == 0:
        return [0.0 for _ in candidate_embeddings]

    scores = []
    for embedding in candidate_embeddings:
        candidate_vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        candidate_norm = np.linalg.norm(candidate_vec)
        if candidate_norm == 0 or candidate_vec.shape != query_vec.shape:
            scores.append(0.0)
        else:
            scores.append(float(np.dot(query_vec, candidate_vec) / (query_norm * candidate_norm)))
    return scores


def safe_join(items: Iterable[str], sep: str = "\n") -> str:

    return sep.join([item for item in items if item])
