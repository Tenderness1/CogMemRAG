import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from ..utils.misc_utils import compute_mdhash_id
from .text_utils import cosine_similarity, lexical_similarity, normalize_text


@dataclass
class BaseRecord:
    """可持久化记录的公共字段。"""

    query: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())


class JsonMemoryBase:

    def __init__(self, path: str, embedding_model: Any = None, lexical_weight: float = 0.3):
        self.path = path
        self.embedding_model = embedding_model
        self.lexical_weight = max(0.0, min(1.0, lexical_weight))
        self.records: List[Dict[str, Any]] = []
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._load()

    def _load(self) -> None:

        if not os.path.exists(self.path):
            return
        with open(self.path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    self.records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    def _append(self, record: Dict[str, Any]) -> None:
  

        self.records.append(record)
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _semantic_scores(self, query: str, candidates: Iterable[str]) -> List[float]:
        """用 embedding 计算语义相似度；不可用时返回空列表。

        该函数故意不抛错，因为 cognitive 模块应能在没有 embedding 服务时降级到词面检索。
        """

        if self.embedding_model is None:
            return []
        candidate_list = list(candidates)
        if not candidate_list:
            return []
        try:
            embeddings = self.embedding_model.batch_encode([query] + candidate_list)
            query_embedding = np.asarray(embeddings[0], dtype=np.float32)
            candidate_embeddings = [np.asarray(embedding, dtype=np.float32) for embedding in embeddings[1:]]
            return cosine_similarity(query_embedding, candidate_embeddings)
        except Exception:
            return []

    def _rank(self, query: str, records: List[Dict[str, Any]], top_k: int, content_key: str) -> List[Dict[str, Any]]:
        if top_k <= 0 or not records:
            return []

        contents = [record.get(content_key, "") for record in records]
        semantic_scores = self._semantic_scores(query, contents)
        ranked = []
        for idx, record in enumerate(records):
            lexical_score = lexical_similarity(query, record.get("query", "") + " " + record.get(content_key, ""))
            semantic_score = semantic_scores[idx] if idx < len(semantic_scores) else 0.0
            final_score = (
                (1.0 - self.lexical_weight) * semantic_score + self.lexical_weight * lexical_score
                if semantic_scores
                else lexical_score
            )
            enriched = dict(record)
            enriched["similarity_score"] = float(final_score)
            ranked.append(enriched)

        ranked.sort(key=lambda item: item["similarity_score"], reverse=True)
        return ranked[:top_k]


class KnowledgeBase(JsonMemoryBase):

    def add_texts(self, texts: Iterable[str], source: str = "corpus") -> None:
        existing_ids = {record["id"] for record in self.records}
        for text in texts:
            normalized = normalize_text(text)
            if not normalized:
                continue
            record_id = compute_mdhash_id(normalized, prefix="knowledge-")
            if record_id in existing_ids:
                continue
            self._append({
                "id": record_id,
                "query": normalized[:256],
                "content": text,
                "source": source,
                "created_at": datetime.utcnow().isoformat(),
            })
            existing_ids.add(record_id)

    def search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        return self._rank(query, self.records, top_k, "content")


class ExampleBase(JsonMemoryBase):

    def add_success(self, query: str, answer: str, quality_score: float, reasoning_trace: str) -> None:
        normalized = normalize_text(query + " " + answer)
        if not normalized:
            return
        record_id = compute_mdhash_id(normalized, prefix="example-")
        if any(record["id"] == record_id for record in self.records):
            return
        self._append({
            "id": record_id,
            "query": query,
            "answer": answer,
            "content": f"Question: {query}\nAnswer: {answer}\nTrace: {reasoning_trace}",
            "quality_score": float(quality_score),
            "created_at": datetime.utcnow().isoformat(),
        })

    def search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        return self._rank(query, self.records, top_k, "content")


class FailureBase(JsonMemoryBase):

    def add_failure(self, query: str, answer: str, reason: str, correction_hint: Optional[str] = None) -> None:
        normalized = normalize_text(query + " " + reason)
        if not normalized:
            return
        record_id = compute_mdhash_id(normalized, prefix="failure-")
        if any(record["id"] == record_id for record in self.records):
            return
        self._append({
            "id": record_id,
            "query": query,
            "answer": answer,
            "reason": reason,
            "correction_hint": correction_hint or "",
            "content": f"Question: {query}\nBad Answer: {answer}\nReason: {reason}\nHint: {correction_hint or ''}",
            "created_at": datetime.utcnow().isoformat(),
        })

    def search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        return self._rank(query, self.records, top_k, "content")
