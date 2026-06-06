import json
import os
from typing import Any, Dict, Tuple

from ..utils.memory_utils import NodeType
from ..utils.misc_utils import QuerySolution
from .execute_module import ExecuteModule
from .memory_bases import ExampleBase, FailureBase, KnowledgeBase
from .output_module import OutputModule
from .parm_evaluator import PARMEvaluator
from .plan_module import PlanModule
from .probe_module import ProbeModule
from .quality_assessor import QualityAssessor
from .types import CognitiveResult


class CognitivePipeline:

    def __init__(self, owner: Any):
        self.owner = owner
        self.config = owner.global_config
        cognitive_dir = os.path.join(owner.working_dir, "cognitive")
        self.knowledge_base = KnowledgeBase(
            path=os.path.join(cognitive_dir, "knowledge.jsonl"),
            embedding_model=owner.embedding_model,
            lexical_weight=self.config.levenshtein_weight,
        )
        self.example_base = ExampleBase(
            path=os.path.join(cognitive_dir, "examples.jsonl"),
            embedding_model=owner.embedding_model,
            lexical_weight=self.config.levenshtein_weight,
        )
        self.failure_base = FailureBase(
            path=os.path.join(cognitive_dir, "failures.jsonl"),
            embedding_model=owner.embedding_model,
            lexical_weight=self.config.levenshtein_weight,
        )
        self.parm_evaluator = PARMEvaluator(self.config)
        self.quality_assessor = QualityAssessor(min_quality_score=self.config.min_quality_score)
        self.plan_module = PlanModule(self.config, self.parm_evaluator)
        self.probe_module = ProbeModule(self.config, self.parm_evaluator, self.example_base, self.failure_base)
        self.execute_module = ExecuteModule(owner, self.config, self.knowledge_base, self.quality_assessor)
        self.output_module = OutputModule(self.config, self.quality_assessor, self.example_base, self.failure_base)

    def index_knowledge(self, docs) -> None:
        """把语料同步写入领域知识库。"""

        if self.config.use_knowledge_base:
            self.knowledge_base.add_texts(docs, source="corpus")

    def run(self, q_idx: int, query: str) -> Tuple[int, QuerySolution, Dict[str, str]]:
        """执行完整四阶段推理，并返回与原 ``meta_control_loop`` 兼容的三元组。"""

        memory_stats = self._memory_stats()
        history_stats = self._history_stats()
        plan_result = self.plan_module.plan(query, memory_stats, history_stats)
        probe_result = self.probe_module.probe(query, plan_result)
        execute_result, memory_pool = self.execute_module.execute(query, plan_result, probe_result)
        output_result = self.output_module.finalize(query, plan_result, probe_result, execute_result, memory_pool)

        cognitive_result = CognitiveResult(
            plan=plan_result,
            probe=probe_result,
            execute=execute_result,
            output=output_result,
            metadata={
                "query_index": q_idx,
                "memory_stats": memory_stats,
                "history_stats": history_stats,
            },
        )
        self._write_details(q_idx, query, cognitive_result, memory_pool)

        solution = QuerySolution(
            question=query,
            docs=execute_result.ver_context,
            summary=execute_result.sem_context,
            timeline=execute_result.epi_context,
        )
        solution.answer = execute_result.response
        return q_idx, solution, execute_result.step_answers

    def _memory_stats(self) -> Dict[str, float]:
        """收集 PARM 需要的低成本记忆统计量。"""

        corpus_len = getattr(self.config, "corpus_len", None)
        if isinstance(corpus_len, tuple):
            corpus_len = corpus_len[0] if corpus_len else 0
        if corpus_len is None:
            try:
                corpus_len = len(self.owner.ver_embedding_store.get_all_ids())
            except Exception:
                corpus_len = 0
        return {
            "corpus_len": float(corpus_len or 0),
            "memory_nodes": 0.0,
        }

    def _history_stats(self) -> Dict[str, float]:
        """统计示例库历史质量，供 PARM 的 H_quality 使用。"""

        records = self.example_base.records
        if not records:
            return {"count": 0.0, "avg_quality": 0.5}
        scores = [float(record.get("quality_score", 0.5) or 0.5) for record in records]
        return {
            "count": float(len(scores)),
            "avg_quality": float(sum(scores) / max(1, len(scores))),
        }

    def _write_details(self, q_idx: int, query: str, result: CognitiveResult, memory_pool: Any) -> None:
        """写出可解释推理日志。

        日志采用 JSON，便于后续计算早停率、平均迭代次数、示例复用率等实验指标。
        """

        output_dir = os.path.join(self.config.output_dir, "details")
        os.makedirs(output_dir, exist_ok=True)
        payload = {
            "query": query,
            "plan": result.plan.__dict__,
            "probe": result.probe.__dict__,
            "execute": result.execute.__dict__,
            "output": result.output.__dict__,
            "metadata": result.metadata,
            "pool_info": {
                "total_nodes": len(memory_pool.pool),
                "total_chunks": len(memory_pool.get_nodes_by_type(NodeType.VER)),
                "total_summaries": len(memory_pool.get_nodes_by_type(NodeType.SEM)),
                "total_timelines": len(memory_pool.get_nodes_by_type(NodeType.EPI)),
                "total_probes": len(memory_pool.get_all_probes()),
                "probes": memory_pool.get_all_probes(),
            },
        }
        with open(os.path.join(output_dir, f"cognitive_qa_output_{q_idx}.json"), "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
