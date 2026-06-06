from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class PlanResult:


    sub_tasks: List[str]
    strategy: str
    potential_score: float
    should_early_stop: bool
    degraded_mode: bool
    reasoning_trace: str


@dataclass
class ProbeResult:

    probes: List[str]
    similar_examples: List[Dict[str, Any]]
    similar_failures: List[Dict[str, Any]]
    adjusted_strategy: str
    potential_score: float
    reasoning_trace: str


@dataclass
class ExecuteResult:

    response: str
    predicted_answer: str
    ver_context: str
    sem_context: str
    epi_context: str
    knowledge_context: str
    historical_information: str
    steps: List[Dict[str, Any]] = field(default_factory=list)
    step_answers: Dict[str, str] = field(default_factory=dict)


@dataclass
class OutputResult:


    answer: str
    quality_score: float
    quality_reason: str
    stored_as_example: bool
    stored_as_failure: bool
    related_examples: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class CognitiveResult:

    plan: PlanResult
    probe: ProbeResult
    execute: ExecuteResult
    output: OutputResult
    metadata: Optional[Dict[str, Any]] = None
