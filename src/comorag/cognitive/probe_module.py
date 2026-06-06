from typing import Any, List

from ..utils import agents
from .parm_evaluator import PARMEvaluator
from .types import PlanResult, ProbeResult


class ProbeModule:


    def __init__(self, config: Any, parm_evaluator: PARMEvaluator, example_base: Any, failure_base: Any):
        self.config = config
        self.parm_evaluator = parm_evaluator
        self.example_base = example_base
        self.failure_base = failure_base
        self.probe_agent = agents.ProbeAgent(
            model=config.llm_name,
            llm_base_url=config.llm_base_url,
            llm_api_key=config.llm_api_key,
        )

    def probe(self, query: str, plan_result: PlanResult, initial_context: str = "") -> ProbeResult:
        similar_examples = self.example_base.search(query, self.config.example_top_k) if self.config.use_example_base else []
        similar_failures = self.failure_base.search(query, self.config.failure_top_k) if self.config.use_failure_base else []
        probes = self._generate_probes(query, plan_result, initial_context, similar_failures)
        adjusted_strategy = self._adjust_strategy(plan_result.strategy, similar_examples, similar_failures, probes)
        potential = min(1.0, plan_result.potential_score + 0.04 * len(probes) + 0.03 * len(similar_examples))
        trace = (
            f"Probe: probes={probes}; examples={len(similar_examples)}; "
            f"failures={len(similar_failures)}; adjusted_strategy={adjusted_strategy}; P={potential:.2f}"
        )
        return ProbeResult(
            probes=probes,
            similar_examples=similar_examples,
            similar_failures=similar_failures,
            adjusted_strategy=adjusted_strategy,
            potential_score=potential,
            reasoning_trace=trace,
        )

    def _generate_probes(self, query: str, plan_result: PlanResult, context: str, failures: List[dict]) -> List[str]:

        if plan_result.should_early_stop:
            return []
        if plan_result.degraded_mode:
            return plan_result.sub_tasks[:1]

        failure_notes = "\n".join([item.get("reason", "") for item in failures[:2]])
        try:
            probes = self.probe_agent.find_probes(
                query=query,
                context=(context or "") + "\n" + failure_notes,
                previous_probes="",
                max_completion_tokens=300,
            )
        except Exception:
            probes = []

        # 如果 LLM 探针生成失败，就用任务拆解结果作为确定性兜底。
        return probes[: self.config.max_probe_count] or plan_result.sub_tasks[: self.config.max_probe_count]

    def _adjust_strategy(self, strategy: str, examples: List[dict], failures: List[dict], probes: List[str]) -> str:

        if len(failures) >= 2:
            return "comprehensive"
        if examples and strategy == "balanced":
            return "balanced_with_examples"
        if probes and strategy == "simple":
            return "balanced"
        return strategy
