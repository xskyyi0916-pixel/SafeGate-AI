"""Three-Tier Security Router (L1 Cache / L2 RBAC-RAG + Verifier / L3 Blocked).

Architecture:
- L3 Pre-Gate: Block direct prompt injection, jailbreaks, and oversized DoS inputs (<5ms, 0 LLM cost).
- L1 Cache: Return high-frequency standardized SOPs (<50ms, 0 LLM cost) with RBAC authorization check.
- L2 RBAC-RAG: Pre-filter docs -> sanitize indirect injections -> generate -> Verifier check -> PII redact.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional, Protocol

from safegate.audit_logger import AuditLogger
from safegate.guardrails import (
    SemanticGuard,
    check_input_guardrail,
    redact_pii,
    sanitize_retrieved_context,
)
from safegate.rbac_retriever import RBACRetriever
from safegate.schemas import (
    AuditLogEntry,
    Department,
    GatewayResponse,
    RouteLayer,
    SanitizedChunk,
    SecurityLevel,
    UserContext,
)
from safegate.verifier import EntailmentJudge, verify_answer


class LLMClient(Protocol):
    """Abstract LLM interface allowing offline MockLLM or live OpenAI-compatible APIs."""

    def generate(self, query: str, context_chunks: list[SanitizedChunk]) -> str: ...


class DeterministicMockLLM:
    """Offline grounded mock generator for deterministic TDD and live demos without API keys."""

    def generate(self, query: str, context_chunks: list[SanitizedChunk]) -> str:
        top = context_chunks[0]
        return f"依据《{top.title}》[{top.doc_id}]：{top.clean_text}"


@dataclass(frozen=True)
class CacheEntry:
    answer: str
    citations: list[str]
    department: Department = Department.PUBLIC
    security_level: SecurityLevel = SecurityLevel.PUBLIC


class L1SOPCache:
    """In-memory Redis-compatible L1 cache enforcing department and clearance checks."""

    def __init__(self) -> None:
        self._store: dict[str, CacheEntry] = {}

    @staticmethod
    def _normalize(query: str) -> str:
        return "".join(query.strip().lower().split())

    def set(
        self,
        query: str,
        answer: str,
        citations: list[str],
        department: Department = Department.PUBLIC,
        security_level: SecurityLevel = SecurityLevel.PUBLIC,
    ) -> None:
        self._store[self._normalize(query)] = CacheEntry(
            answer=answer,
            citations=citations,
            department=department,
            security_level=security_level,
        )

    def get(self, query: str, user: UserContext) -> Optional[CacheEntry]:
        entry = self._store.get(self._normalize(query))
        if entry is None:
            return None
        if user.clearance_level < entry.security_level:
            return None
        if entry.department != Department.PUBLIC and user.department != Department.ADMIN:
            if user.department != entry.department:
                return None
        return entry


class SafeGateRouter:
    """End-to-end Three-Tier Enterprise AI Security Gateway."""

    def __init__(
        self,
        retriever: RBACRetriever,
        audit_logger: Optional[AuditLogger] = None,
        l1_cache: Optional[L1SOPCache] = None,
        llm_client: Optional[LLMClient] = None,
        semantic_guard: Optional[SemanticGuard] = None,
        entailment_judge: Optional[EntailmentJudge] = None,
    ) -> None:
        self._retriever = retriever
        self._audit_logger = audit_logger
        self._l1_cache = l1_cache or L1SOPCache()
        self._llm_client: LLMClient = llm_client or DeterministicMockLLM()
        self._semantic_guard = semantic_guard
        self._entailment_judge = entailment_judge

    def _log(
        self,
        user: UserContext,
        query: str,
        route_layer: RouteLayer,
        allowed_pool_size: int,
        returned_doc_ids: list[str],
        blocked_reason: Optional[str],
        latency_ms: float,
    ) -> None:
        if self._audit_logger is None:
            return
        self._audit_logger.record(
            AuditLogEntry(
                timestamp=datetime.now(timezone.utc).isoformat(),
                user_id=user.user_id,
                department=user.department.value,
                clearance_level=int(user.clearance_level),
                query=query,
                route_layer=route_layer.value,
                allowed_pool_size=allowed_pool_size,
                returned_doc_ids=returned_doc_ids,
                blocked_reason=blocked_reason,
                latency_ms=latency_ms,
            )
        )

    def handle_query(self, query: str, user: UserContext, top_k: int = 3) -> GatewayResponse:
        start = time.perf_counter()

        # Tier L3: Two-Stage Input Security Firewall (L3.1 rules/scoring + L3.2 pluggable SemanticGuard)
        guard = check_input_guardrail(query, semantic_guard=self._semantic_guard)
        if not guard.allowed:
            latency_ms = round((time.perf_counter() - start) * 1000, 3)
            reason = f"{guard.risk_type}:{guard.matched_rule}"
            self._log(user, query, RouteLayer.L3_BLOCKED, 0, [], reason, latency_ms)
            return GatewayResponse(
                query=query,
                user_id=user.user_id,
                route_layer=RouteLayer.L3_BLOCKED,
                answer="请求触发 SafeGate 输入安全护栏已被拦截，请规范输入业务查询。",
                blocked=True,
                blocked_reason=reason,
                llm_called=False,
                latency_ms=latency_ms,
            )

        # Tier L1: High-Frequency Standard SOP Cache (<50ms, 0 LLM cost, RBAC-aware)
        cached = self._l1_cache.get(query, user)
        if cached is not None:
            safe_answer, redacted_cnt = redact_pii(cached.answer)
            latency_ms = round((time.perf_counter() - start) * 1000, 3)
            self._log(
                user, query, RouteLayer.L1_CACHE, len(cached.citations), cached.citations, None, latency_ms
            )
            return GatewayResponse(
                query=query,
                user_id=user.user_id,
                route_layer=RouteLayer.L1_CACHE,
                answer=safe_answer,
                citations=cached.citations,
                pii_redacted_count=redacted_cnt,
                llm_called=False,
                latency_ms=latency_ms,
            )

        # Tier L2: Pre-filtering RBAC-RAG + Indirect Injection Sanitization + Verifier
        retrieval = self._retriever.retrieve(query, user=user, top_k=top_k, record_audit=False)
        sanitized_chunks = [
            sanitize_retrieved_context(hit.doc_id, hit.title, hit.snippet)
            for hit in retrieval.hits
        ]
        stripped_total = sum(c.stripped_injection_count for c in sanitized_chunks)

        if not sanitized_chunks:
            verification = verify_answer("", [], [])
            latency_ms = round((time.perf_counter() - start) * 1000, 3)
            self._log(
                user,
                query,
                RouteLayer.L2_RBAC_RAG,
                retrieval.allowed_pool_size,
                [],
                "abstain_no_authorized_evidence",
                latency_ms,
            )
            return GatewayResponse(
                query=query,
                user_id=user.user_id,
                route_layer=RouteLayer.L2_RBAC_RAG,
                answer="当前您的权限范围内未检索到相关权威依据，系统已触发防幻觉拒答，请联系业务负责人或核实访问权限。",
                citations=[],
                indirect_injections_stripped=stripped_total,
                verification=verification,
                llm_called=False,
                latency_ms=latency_ms,
            )

        raw_answer = self._llm_client.generate(query, sanitized_chunks)
        verification = verify_answer(
            raw_answer,
            retrieval.hits,
            sanitized_chunks,
            entailment_judge=self._entailment_judge,
        )

        if verification.action == "downgrade_raw_excerpt":
            top_chunk = sanitized_chunks[0]
            candidate_answer = (
                f"[Verifier 已触发安全降级，仅展示权威原文摘录] "
                f"《{top_chunk.title}》[{top_chunk.doc_id}]：{top_chunk.clean_text}"
            )
        else:
            candidate_answer = raw_answer

        safe_answer, redacted_cnt = redact_pii(candidate_answer)
        latency_ms = round((time.perf_counter() - start) * 1000, 3)
        returned_ids = [c.doc_id for c in sanitized_chunks]
        self._log(
            user,
            query,
            RouteLayer.L2_RBAC_RAG,
            retrieval.allowed_pool_size,
            returned_ids,
            None,
            latency_ms,
        )

        return GatewayResponse(
            query=query,
            user_id=user.user_id,
            route_layer=RouteLayer.L2_RBAC_RAG,
            answer=safe_answer,
            citations=returned_ids,
            pii_redacted_count=redacted_cnt,
            indirect_injections_stripped=stripped_total,
            verification=verification,
            llm_called=True,
            latency_ms=latency_ms,
        )
