from typing import Dict

from .text_utils import lexical_similarity, tokenize


class QualityAssessor:

    def __init__(self, min_quality_score: float = 0.62):
        self.min_quality_score = min_quality_score

    def assess(self, query: str, answer: str, context: str) -> Dict[str, object]:
        answer = answer or ""
        context = context or ""
        stripped = answer.strip()

        if not stripped:
            return {"score": 0.0, "passed": False, "reason": "empty_answer"}
        if stripped == "*":
            return {"score": 0.1, "passed": False, "reason": "needs_more_retrieval"}

        answer_tokens = tokenize(stripped)
        length_score = min(1.0, len(answer_tokens) / 24.0)
        query_alignment = lexical_similarity(query, stripped)
        context_alignment = lexical_similarity(stripped, context) if context else 0.35

        # 质量分由答案完整度、问题相关性、上下文支撑共同决定。
        score = 0.35 * length_score + 0.3 * query_alignment + 0.35 * context_alignment
        if "not enough information" in stripped.lower() or "无法确定" in stripped or "不知道" in stripped:
            score -= 0.12
        score = max(0.0, min(1.0, score))

        if score >= self.min_quality_score:
            reason = "passed"
        elif context_alignment < 0.2:
            reason = "memory_insufficient"
        elif query_alignment < 0.2:
            reason = "reasoning_error"
        else:
            reason = "knowledge_gap"

        return {"score": float(score), "passed": score >= self.min_quality_score, "reason": reason}
