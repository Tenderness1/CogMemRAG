from typing import Any

from ..utils.memory_utils import MemoryPool, NodeType
from .quality_assessor import QualityAssessor
from .text_utils import safe_join
from .types import ExecuteResult, OutputResult, PlanResult, ProbeResult


class OutputModule:
    def __init__(self, config: Any, quality_assessor: QualityAssessor, example_base: Any, failure_base: Any):
        self.config = config
        self.quality_assessor = quality_assessor
        self.example_base = example_base
        self.failure_base = failure_base

    def finalize(
        self,
        query: str,
        plan_result: PlanResult,
        probe_result: ProbeResult,
        execute_result: ExecuteResult,
        memory_pool: MemoryPool,
    ) -> OutputResult:
        context = safe_join([
            execute_result.ver_context,
            execute_result.sem_context,
            execute_result.epi_context,
            execute_result.knowledge_context,
            execute_result.historical_information,
        ])
        assessment = self.quality_assessor.assess(query, execute_result.predicted_answer, context)
        stored_as_example = False
        stored_as_failure = False
        reasoning_trace = "\n".join([
            plan_result.reasoning_trace,
            probe_result.reasoning_trace,
            f"Execute steps={len(execute_result.steps)}",
        ])

        if assessment["passed"] and self.config.use_example_base:
            self.example_base.add_success(
                query=query,
                answer=execute_result.predicted_answer,
                quality_score=assessment["score"],
                reasoning_trace=reasoning_trace,
            )
            stored_as_example = True
        elif self.config.use_failure_base:
            self.failure_base.add_failure(
                query=query,
                answer=execute_result.predicted_answer,
                reason=str(assessment["reason"]),
                correction_hint=self._failure_hint(memory_pool),
            )
            stored_as_failure = True

        return OutputResult(
            answer=execute_result.predicted_answer,
            quality_score=float(assessment["score"]),
            quality_reason=str(assessment["reason"]),
            stored_as_example=stored_as_example,
            stored_as_failure=stored_as_failure,
            related_examples=probe_result.similar_examples,
        )

    def _failure_hint(self, memory_pool: MemoryPool) -> str:
        """从融合记忆里提取失败修正提示。"""

        fusion_nodes = memory_pool.get_temp_nodes_by_type(NodeType.FUSION) + memory_pool.get_nodes_by_type(NodeType.FUSION)
        if not fusion_nodes:
            return ""
        return "\n".join([node.cue for node in fusion_nodes if node.cue])
