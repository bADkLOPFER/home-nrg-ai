"""Typed contracts for daily investigation evidence and model results."""

from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


@dataclass(frozen=True)
class EvidencePoint:
    time: str
    value: Any
    status: str


@dataclass(frozen=True)
class EvidenceSeries:
    reference: str
    entity_type: str
    entity_name: str
    sensor_name: str
    sensor_type: str
    role: str
    analysis_domains: tuple[str, ...]
    points: tuple[EvidencePoint, ...]


@dataclass(frozen=True)
class DailyEvidence:
    target_date: date
    timezone: str
    quality: dict[str, Any]
    features: dict[str, Any]
    series: tuple[EvidenceSeries, ...]


class EvidenceClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str = Field(min_length=1)
    evidence_refs: list[str] = Field(default_factory=list)


class Hypothesis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str = Field(min_length=1)
    evidence_refs: list[str] = Field(default_factory=list)
    alternatives: list[str] = Field(default_factory=list)
    proposed_test: str = Field(min_length=1)


class AnalystResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str = Field(min_length=1)
    observations: list[EvidenceClaim] = Field(default_factory=list)
    hypotheses: list[Hypothesis] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)


class ReviewerResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: Literal[
        "supported",
        "partially_supported",
        "unsupported",
        "insufficient_evidence",
    ]
    findings: list[EvidenceClaim] = Field(default_factory=list)
    counterarguments: list[str] = Field(default_factory=list)
    missing_data: list[str] = Field(default_factory=list)
    unknown_evidence_refs: list[str] = Field(default_factory=list)
