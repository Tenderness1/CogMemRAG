from typing import Any, Dict

from .text_utils import tokenize


class PARMEvaluator:

    def __init__(self, config: Any):
        self.config = config

    def score(self, query: str, memory_stats: Dict[str, float], history_stats: Dict[str, float]) -> Dict[str, float]:
        q_score = self._query_score(query)
        m_coverage = self._memory_coverage(memory_stats)
        h_quality = self._history_quality(history_stats)
        potential = (
            self.config.parm_alpha * q_score
            + self.config.parm_beta * m_coverage
            + self.config.parm_gamma * h_quality
        )
        return {
            "q_score": float(q_score),
            "m_coverage": float(m_coverage),
            "h_quality": float(h_quality),
            "potential_score": float(max(0.0, min(1.0, potential))),
        }

    def _query_score(self, query: str) -> float:


        tokens = tokenize(query)
        if not tokens:
            return 0.0
        length_score = min(1.0, len(tokens) / 12.0)
        question_mark_bonus = 0.15 if "?" in query or "？" in query else 0.0
        multi_hop_bonus = 0.15 if any(word in query.lower() for word in ["why", "how", "compare", "relationship", "为什么", "如何", "关系", "比较"]) else 0.0
        return max(0.05, min(1.0, 0.55 * length_score + 0.3 + question_mark_bonus + multi_hop_bonus))

    def _memory_coverage(self, memory_stats: Dict[str, float]) -> float:
        """估计当前索引/记忆覆盖度。

        corpus_len 越大，基础覆盖越高；如果已有 VER/SEM/EPI 临时记忆，则进一步加分。
        """

        corpus_len = float(memory_stats.get("corpus_len", 0) or 0)
        indexed_score = min(1.0, corpus_len / 20.0) if corpus_len else 0.5
        memory_nodes = float(memory_stats.get("memory_nodes", 0) or 0)
        node_score = min(1.0, memory_nodes / 6.0)
        return max(0.0, min(1.0, 0.75 * indexed_score + 0.25 * node_score))

    def _history_quality(self, history_stats: Dict[str, float]) -> float:
        """估计历史示例质量。

        没有历史时给中性分，避免冷启动时 PARM 过度悲观。
        """

        if not history_stats:
            return 0.5
        count = float(history_stats.get("count", 0) or 0)
        avg_quality = float(history_stats.get("avg_quality", 0.5) or 0.5)
        confidence = min(1.0, count / 10.0)
        return max(0.0, min(1.0, 0.5 * (1.0 - confidence) + avg_quality * confidence))
