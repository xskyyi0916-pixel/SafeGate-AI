"""Core Pydantic v2 data contracts for SafeGate-AI."""

from __future__ import annotations

from enum import Enum, IntEnum
from typing import Optional

from pydantic import BaseModel, Field


class Department(str, Enum):
    PUBLIC = "public"
    MAINTENANCE = "maintenance"
    PROCUREMENT = "procurement"
    FINANCE = "finance"
    ADMIN = "admin"


class SecurityLevel(IntEnum):
    PUBLIC = 1
    INTERNAL = 2
    CONFIDENTIAL = 3
    SECRET = 4


class DocStatus(str, Enum):
    DRAFT = "draft"
    APPROVED = "approved"
    DEPRECATED = "deprecated"


class RouteLayer(str, Enum):
    L1_CACHE = "L1_CACHE"
    L2_RBAC_RAG = "L2_RBAC_RAG"
    L3_BLOCKED = "L3_BLOCKED"


class UserContext(BaseModel):
    """Identity and authorization context propagated through the entire AI pipeline."""

    user_id: str = Field(..., min_length=1)
    username: str = Field(..., min_length=1)
    department: Department
    clearance_level: SecurityLevel
    managed_sections: list[str] = Field(
        default_factory=list,
        description="Optional ABAC scope such as managed highway sections (e.g. 'K100-K150').",
    )


class DocumentChunk(BaseModel):
    """Structured enterprise knowledge unit with RBAC/ABAC and lifecycle metadata."""

    doc_id: str = Field(..., min_length=1)
    title: str
    content: str
    department: Department
    security_level: SecurityLevel
    status: DocStatus = DocStatus.APPROVED
    section_scope: Optional[str] = None
    version: str = "v1.0"
    contains_injection_fixture: bool = False


class RetrievalHit(BaseModel):
    doc_id: str
    title: str
    department: Department
    security_level: SecurityLevel
    score: float
    snippet: str


class RetrievalResponse(BaseModel):
    query: str
    user_id: str
    allowed_pool_size: int
    blocked_doc_count: int
    hits: list[RetrievalHit]
    latency_ms: float


class GuardrailResult(BaseModel):
    allowed: bool
    risk_type: Optional[str] = None
    matched_rule: Optional[str] = None
    risk_score: float = 0.0
    stage: str = "L3.1_rules"
    semantic_checked: bool = False


class SanitizedChunk(BaseModel):
    doc_id: str
    title: str
    clean_text: str
    stripped_injection_count: int = 0


class VerificationResult(BaseModel):
    passed: bool
    confidence: float
    action: str  # "accept" | "downgrade_raw_excerpt" | "abstain"
    reason: str
    citations: list[str] = Field(default_factory=list)
    stage: str = "V1_deterministic"
    judge_checked: bool = False
    violation_type: Optional[str] = None


class GatewayResponse(BaseModel):
    query: str
    user_id: str
    route_layer: RouteLayer
    answer: str
    citations: list[str] = Field(default_factory=list)
    blocked: bool = False
    blocked_reason: Optional[str] = None
    pii_redacted_count: int = 0
    indirect_injections_stripped: int = 0
    verification: Optional[VerificationResult] = None
    llm_called: bool = False
    latency_ms: float


class AuditLogEntry(BaseModel):
    timestamp: str
    user_id: str
    department: str
    clearance_level: int
    query: str
    route_layer: str
    allowed_pool_size: int
    returned_doc_ids: list[str]
    blocked_reason: Optional[str] = None
    latency_ms: float


class TraceStep(BaseModel):
    step_index: int
    node_id: str
    title: str
    status: str  # "pass" | "block" | "warn" | "downgrade" | "hit" | "miss"
    summary: str
    latency_ms: float
    input_data: dict = Field(default_factory=dict)
    details: dict = Field(default_factory=dict)
    output_data: dict = Field(default_factory=dict)


class TraceResponse(BaseModel):
    trace_id: str
    query: str
    user: UserContext
    llm_backend: str
    is_live_llm: bool
    route_layer: RouteLayer
    final_answer: str
    citations: list[str] = Field(default_factory=list)
    blocked: bool = False
    blocked_reason: Optional[str] = None
    llm_called: bool = False
    total_latency_ms: float
    steps: list[TraceStep] = Field(default_factory=list)
