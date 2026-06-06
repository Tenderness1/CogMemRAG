from typing import Any, Dict, List, Tuple

from ..utils import agents
from ..utils.memory_utils import MemoryPool, NodeType
from .quality_assessor import QualityAssessor
from .text_utils import safe_join
from .types import ExecuteResult, PlanResult, ProbeResult


class ExecuteModule:

    def __init__(self, owner: Any, config: Any, knowledge_base: Any, quality_assessor: QualityAssessor):
        self.owner = owner
        self.config = config
        self.knowledge_base = knowledge_base
        self.quality_assessor = quality_assessor
        self.pool_agent = agents.PoolAgent(
            model=config.llm_name,
            llm_base_url=config.llm_base_url,
            llm_api_key=config.llm_api_key,
        )
        self.probe_agent = agents.ProbeAgent(
            model=config.llm_name,
            llm_base_url=config.llm_base_url,
            llm_api_key=config.llm_api_key,
        )

    def execute(self, query: str, plan_result: PlanResult, probe_result: ProbeResult) -> Tuple[ExecuteResult, MemoryPool]:
        memory_pool = MemoryPool(agent=self.pool_agent, embedding_model=self.owner.embedding_model)
        knowledge_items = self.knowledge_base.search(query, self.config.knowledge_top_k) if self.config.use_knowledge_base else []
        knowledge_context = self._format_knowledge(knowledge_items)
        all_steps: List[Dict[str, Any]] = []
        step_answers: Dict[str, str] = {}

        if plan_result.should_early_stop:
            response = self._answer_without_retrieval(query, knowledge_context, probe_result)
            pred_ans = self._extract_final_answer(response)
            execute_result = ExecuteResult(
                response=response,
                predicted_answer=pred_ans,
                ver_context="",
                sem_context="",
                epi_context="",
                knowledge_context=knowledge_context,
                historical_information="",
                steps=[{
                    "step": 1,
                    "stage": "early_stop",
                    "response": response,
                    "predicted_answer": pred_ans,
                    "reason": plan_result.reasoning_trace,
                }],
                step_answers={"step0": pred_ans},
            )
            return execute_result, memory_pool

        docs, nodes = self.owner.tri_retrieve(query, memory_pool, *self._top_k_by_strategy(probe_result.adjusted_strategy))
        memory_pool = self.owner.mem_encode(query=query, docs=docs, memory_pool=memory_pool)
        ver_context, sem_context, epi_context = self._contexts(memory_pool)
        historical_information = self._format_experience(probe_result)
        response = ""
        pred_ans = ""

        max_iterations = 1 if plan_result.degraded_mode else self.config.max_meta_loop_max_iterations + 1
        for iteration in range(max_iterations):
            prompt_user = self._build_prompt(
                query=query,
                ver_context=ver_context,
                sem_context=sem_context,
                epi_context=epi_context,
                knowledge_context=knowledge_context,
                historical_information=historical_information,
                probe_result=probe_result,
                correction_hint="",
            )
            response = self._infer_answer(prompt_user)
            pred_ans = self._extract_final_answer(response)
            combined_context = safe_join([ver_context, sem_context, epi_context, knowledge_context, historical_information])
            quality = self.quality_assessor.assess(query, pred_ans, combined_context)
            step_info = {
                "step": iteration + 1,
                "stage": "execute",
                "ver_context": ver_context,
                "sem_context": sem_context,
                "epi_context": epi_context,
                "knowledge_context": knowledge_context,
                "historical_information": historical_information,
                "retrieval_nodes": nodes,
                "response": response,
                "predicted_answer": pred_ans,
                "quality": quality,
            }
            all_steps.append(step_info)
            step_answers[f"step{iteration}"] = pred_ans

            if pred_ans.strip() == "*":
                ver_context, sem_context, epi_context, historical_information = self._expand_memory(query, prompt_user, memory_pool)
                continue
            if quality["passed"]:
                break
            if iteration >= self.config.max_correction_iterations - 1:
                break

            correction_hint = self._correction_hint(quality["reason"], probe_result)
            ver_context, sem_context, epi_context, historical_information = self._quality_driven_correction(
                query=query,
                prompt_user=prompt_user,
                memory_pool=memory_pool,
                correction_hint=correction_hint,
            )

        return ExecuteResult(
            response=response,
            predicted_answer=pred_ans,
            ver_context=ver_context,
            sem_context=sem_context,
            epi_context=epi_context,
            knowledge_context=knowledge_context,
            historical_information=historical_information,
            steps=all_steps,
            step_answers=step_answers,
        ), memory_pool

    def _top_k_by_strategy(self, strategy: str) -> Tuple[int, int, int]:
        """根据策略收缩或放大三层记忆检索规模。"""

        ver_top_k = self.config.qa_ver_top_k
        sem_top_k = self.config.qa_sem_top_k
        epi_top_k = self.config.qa_epi_top_k
        if strategy == "simple":
            return max(5, ver_top_k // 2), 0, 0
        if strategy in {"balanced", "balanced_with_examples"}:
            return ver_top_k, max(5, sem_top_k // 2), 0
        return ver_top_k, sem_top_k, epi_top_k

    def _format_knowledge(self, knowledge_items: List[Dict[str, Any]]) -> str:
        """将知识库检索结果格式化为 prompt 可读上下文。"""

        lines = []
        for idx, item in enumerate(knowledge_items, 1):
            score = item.get("similarity_score", 0.0)
            lines.append(f"[K{idx} score={score:.3f}] {item.get('content', '')}")
        return "\n".join(lines)

    def _format_experience(self, probe_result: ProbeResult) -> str:
        """把相似成功和失败经验转成推理提示。"""

        parts = []
        for idx, item in enumerate(probe_result.similar_examples, 1):
            parts.append(f"[Example {idx}] {item.get('content', '')}")
        for idx, item in enumerate(probe_result.similar_failures, 1):
            parts.append(f"[Failure {idx}] {item.get('content', '')}")
        return "\n".join(parts)

    def _build_prompt(
        self,
        query: str,
        ver_context: str,
        sem_context: str,
        epi_context: str,
        knowledge_context: str,
        historical_information: str,
        probe_result: ProbeResult,
        correction_hint: str,
    ) -> str:

        prompt_user = ""
        if self.config.use_ver and ver_context:
            prompt_user += f"### Detail Chunks\n{ver_context}\n\n"
        if self.config.use_sem and sem_context:
            prompt_user += f"### Semantic Summary\n{sem_context}\n\n"
        if self.config.use_epi and epi_context:
            prompt_user += f"### Timeline Summary\n{epi_context}\n\n"
        if knowledge_context:
            prompt_user += f"### Domain Knowledge\n{knowledge_context}\n\n"
        if historical_information:
            prompt_user += f"### Reusable Experience And Failure Warnings\n{historical_information}\n\n"
        if probe_result.probes:
            prompt_user += "### Probe Questions\n" + "\n".join([f"- {probe}" for probe in probe_result.probes]) + "\n\n"
        if correction_hint:
            prompt_user += f"### Correction Hint\n{correction_hint}\n\n"
        prompt_user += (
            "### Cognitive-LLaVA-CoT Instruction\n"
            "Follow four visible stages: Plan, Probe, Execute, Output. "
            "Use retrieved evidence first. If evidence is insufficient, output exactly * as the final answer.\n\n"
            f"Question: {query}\nThought: "
        )
        return prompt_user

    def _infer_answer(self, prompt_user: str) -> str:

        if self.config.is_mc:
            qa_message = self.owner.prompt_template_manager.render(name="rag_qa_mc", prompt_user=prompt_user)
        else:
            qa_message = self.owner.prompt_template_manager.render(name="rag_qa_narrativeqa", prompt_user=prompt_user)
        result = self.owner.llm_model.infer(qa_message)
        if result is None:
            return ""
        return result[0] if isinstance(result, (list, tuple)) else result

    def _answer_without_retrieval(self, query: str, knowledge_context: str, probe_result: ProbeResult) -> str:

        prompt_user = self._build_prompt(
            query=query,
            ver_context="",
            sem_context="",
            epi_context="",
            knowledge_context=knowledge_context,
            historical_information=self._format_experience(probe_result),
            probe_result=probe_result,
            correction_hint="PARM judged this query as low-potential; answer cautiously.",
        )
        return self._infer_answer(prompt_user)

    def _extract_final_answer(self, response: str) -> str:
        """兼容原模板的 ``### Final Answer`` 输出格式。"""

        if not response:
            return ""
        marker = "### Final Answer"
        if marker in response:
            return response.split(marker, 1)[1].strip()
        return response.strip()

    def _contexts(self, memory_pool: MemoryPool) -> Tuple[str, str, str]:
        """从临时记忆池中抽取 VER/SEM/EPI 上下文。"""

        ver_context = "\n".join([item for node in memory_pool.get_temp_nodes_by_type(NodeType.VER) for item in (node.original_content or [])])
        sem_context = "\n".join([item for node in memory_pool.get_temp_nodes_by_type(NodeType.SEM) for item in (node.original_content or [])])
        epi_context = "\n".join([item for node in memory_pool.get_temp_nodes_by_type(NodeType.EPI) for item in (node.original_content or [])])
        return ver_context, sem_context, epi_context

    def _expand_memory(self, query: str, prompt_user: str, memory_pool: MemoryPool) -> Tuple[str, str, str, str]:
        """当模型输出 ``*`` 时执行原 ComoRAG self-probe 扩展。"""

        memory_pool.merge_temp_to_main()
        previous_probes = "\n".join(memory_pool.get_all_probes())
        probes = self.probe_agent.find_probes(query=query, context=prompt_user, previous_probes=previous_probes)
        nodes = []
        for probe in probes:
            docs, nodes = self.owner.tri_retrieve(query=probe, memory_pool=memory_pool)
            memory_pool = self.owner.mem_encode(query=query + " " + probe, docs=docs, memory_pool=memory_pool, probe=probe)
        historical_information = memory_pool.create_fusion_content(probe=query, top_k_percent=0.5)
        memory_pool.add_fused_node(probe=query, fused_content=historical_information, source_nodes=nodes)
        return self._contexts_with_fusion(memory_pool)

    def _quality_driven_correction(
        self,
        query: str,
        prompt_user: str,
        memory_pool: MemoryPool,
        correction_hint: str,
    ) -> Tuple[str, str, str, str]:
        """质量不足时的修正循环。

        修正不是盲目重答，而是把质量评估原因转成新的 probe，再检索补充证据。
        """

        memory_pool.merge_temp_to_main()
        probe = f"{query} {correction_hint}"
        docs, nodes = self.owner.tri_retrieve(query=probe, memory_pool=memory_pool)
        memory_pool = self.owner.mem_encode(query=probe, docs=docs, memory_pool=memory_pool, probe=correction_hint)
        historical_information = memory_pool.create_fusion_content(probe=probe, top_k_percent=0.5)
        memory_pool.add_fused_node(probe=probe, fused_content=historical_information, source_nodes=nodes)
        return self._contexts_with_fusion(memory_pool)

    def _contexts_with_fusion(self, memory_pool: MemoryPool) -> Tuple[str, str, str, str]:
        ver_context, sem_context, epi_context = self._contexts(memory_pool)
        fusion_lines = []
        for node in memory_pool.get_temp_nodes_by_type(NodeType.FUSION) + memory_pool.get_nodes_by_type(NodeType.FUSION):
            fusion_lines.append(f"probe: {node.probe}\nFinding: {node.cue}")
        return ver_context, sem_context, epi_context, "\n".join(fusion_lines)

    def _correction_hint(self, reason: str, probe_result: ProbeResult) -> str:
        """把质量失败类型映射成可检索的修正提示。"""

        if reason == "knowledge_gap":
            return "Find missing domain knowledge and definitions needed to answer."
        if reason == "memory_insufficient":
            return "Retrieve more direct evidence from source chunks and timelines."
        if reason == "reasoning_error":
            return "Check the reasoning chain against similar examples and failure warnings."
        return "Verify the answer with additional evidence."
