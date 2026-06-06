import re
from typing import Any, Dict, List

from .parm_evaluator import PARMEvaluator
from .types import PlanResult


class PlanModule:
    """Stage 1: Plan。

    该模块对应文档中的任务分解、策略选择、PARM 评估和早停决策。
    """

    def __init__(self, config: Any, parm_evaluator: PARMEvaluator):
        self.config = config
        self.parm_evaluator = parm_evaluator

    def plan(self, query: str, memory_stats: Dict[str, float], history_stats: Dict[str, float]) -> PlanResult:
        sub_tasks = self.decompose_task(query)
        strategy = self.select_strategy(query, sub_tasks)
        parm = self.parm_evaluator.score(query, memory_stats, history_stats)
        potential = parm["potential_score"]
        should_early_stop = potential < self.config.early_stop_threshold
        degraded_mode = self.config.early_stop_threshold <= potential < self.config.degraded_mode_threshold
        trace = (
            f"Plan: sub_tasks={sub_tasks}; strategy={strategy}; "
            f"Q={parm['q_score']:.2f}; M={parm['m_coverage']:.2f}; "
            f"H={parm['h_quality']:.2f}; P={potential:.2f}; "
            f"early_stop={should_early_stop}; degraded={degraded_mode}"
        )
        return PlanResult(
            sub_tasks=sub_tasks,
            strategy=strategy,
            potential_score=potential,
            should_early_stop=should_early_stop,
            degraded_mode=degraded_mode,
            reasoning_trace=trace,
        )

    def decompose_task(self, query: str) -> List[str]:


        parts = re.split(r"[?？;；。]|(?:\band\b)|(?:\bthen\b)|(?:\bwhy\b)|(?:以及)|(?:并且)", query)
        sub_tasks = [part.strip() for part in parts if part and part.strip()]
        return sub_tasks or [query.strip()]

    def select_strategy(self, query: str, sub_tasks: List[str]) -> str:


        lowered = query.lower()
        complex_markers = ["why", "how", "compare", "relationship", "timeline", "为什么", "如何", "关系", "比较", "时间线"]
        if len(sub_tasks) >= 3 or any(marker in lowered for marker in complex_markers):
            return "comprehensive"
        if len(sub_tasks) == 2 or len(query) > 80:
            return "balanced"
        return "simple"
