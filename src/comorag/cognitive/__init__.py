"""Cognitive-LLaVA-CoT extension modules.

This package implements the design in ``Cognitive-LLaVA-CoT_Design.md``:
explicit four-stage reasoning, PARM early-stop scoring, domain knowledge
retrieval, example accumulation, failure accumulation, and quality-driven
correction.
"""

from .cognitive_pipeline import CognitivePipeline
from .memory_bases import ExampleBase, FailureBase, KnowledgeBase
from .parm_evaluator import PARMEvaluator
from .quality_assessor import QualityAssessor
from .types import CognitiveResult, ExecuteResult, OutputResult, PlanResult, ProbeResult

__all__ = [
    "CognitivePipeline",
    "CognitiveResult",
    "ExampleBase",
    "ExecuteResult",
    "FailureBase",
    "KnowledgeBase",
    "OutputResult",
    "PARMEvaluator",
    "PlanResult",
    "ProbeResult",
    "QualityAssessor",
]
