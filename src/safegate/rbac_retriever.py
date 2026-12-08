"""Pre-filtering RBAC + ABAC + Lifecycle RAG retriever.

Security invariant:
Unauthorized, draft, and deprecated documents MUST be filtered out BEFORE any
similarity scoring or context assembly occurs. Never rely on LLM prompts to
hide unauthorized retrieved text.
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

from safegate.audit_logger import AuditLogger
from safegate.schemas import (
    AuditLogEntry,
    Department,
    DocStatus,
    DocumentChunk,
    RetrievalHit,
    RetrievalResponse,
    UserContext,
)


def is_document_authorized(user: UserContext, doc: DocumentChunk) -> bool:
    """Evaluate strict 4-gate authorization policy (Default Deny).

    Gates:
    1. Lifecycle Gate: Only APPROVED documents are retrievable (blocks drafts & deprecated norms).
    2. Clearance Gate: User clearance_level must be >= document security_level.
    3. Department RBAC Gate: Public docs, Admin role, or exact department match.
    4. Section ABAC Gate: If document is scoped to a highway section, non-admin users must manage it.
    """
    if doc.status != DocStatus.APPROVED:
        return False

    if user.clearance_level < doc.security_level:
        return False

    if doc.department != Department.PUBLIC and user.department != Department.ADMIN:
        if user.department != doc.department:
            return False

    if doc.section_scope is not None and user.department != Department.ADMIN:
        if doc.section_scope not in user.managed_sections:
            return False

    return True


def _extract_tokens(text: str) -> set[str]:
    """Extract lowercase alphanumeric tokens plus Chinese unigrams and bigrams."""
    normalized = text.lower()
    tokens: set[str] = set(re.findall(r"[a-z0-9_+-]+", normalized))
    chinese_runs = re.findall(r"[\u4e00-\u9fff]+", normalized)
    for run in chinese_runs:
        for ch in run:
            tokens.add(ch)
        for i in range(len(run) - 1):
            tokens.add(run[i : i + 2])
    return tokens


def _score_relevance(query_tokens: set[str], doc: DocumentChunk) -> float:
    """Deterministic lexical overlap score (title weighted higher than body)."""
    if not query_tokens:
        return 0.0
    title_tokens = _extract_tokens(doc.title)
    body_tokens = _extract_tokens(doc.content)
    title_overlap = len(query_tokens & title_tokens)
    body_overlap = len(query_tokens & body_tokens)
    raw = (title_overlap * 2.0 + body_overlap) / (len(query_tokens) * 3.0)
    return round(min(raw, 1.0), 4)


class RBACRetriever:
    """In-memory deterministic Pre-filtering RBAC retriever with mandatory audit logging."""

    def __init__(
        self,
        documents: Iterable[DocumentChunk],
        audit_logger: Optional[AuditLogger] = None,
    ) -> None:
        self._documents: list[DocumentChunk] = list(documents)
        self._audit_logger = audit_logger

    @classmethod
    def from_json_file(
        cls,
        json_path: str | Path,
        audit_logger: Optional[AuditLogger] = None,
    ) -> "RBACRetriever":
        raw_items = json.loads(Path(json_path).read_text(encoding="utf-8"))
        docs = [DocumentChunk.model_validate(item) for item in raw_items]
        return cls(documents=docs, audit_logger=audit_logger)

    def retrieve(
        self,
        query: str,
        user: UserContext,
        top_k: int = 3,
        min_score: float = 0.05,
        record_audit: bool = True,
    ) -> RetrievalResponse:
        start = time.perf_counter()

        # Step 1: Pre-filtering BEFORE scoring (Core Security Boundary)
        authorized_docs = [
            doc for doc in self._documents if is_document_authorized(user, doc)
        ]
        blocked_count = len(self._documents) - len(authorized_docs)

        # Step 2: Score ONLY the authorized subset
        query_tokens = _extract_tokens(query)
        scored: list[tuple[float, DocumentChunk]] = []
        for doc in authorized_docs:
            score = _score_relevance(query_tokens, doc)
            if score >= min_score:
                scored.append((score, doc))

        scored.sort(key=lambda item: item[0], reverse=True)
        hits = [
            RetrievalHit(
                doc_id=doc.doc_id,
                title=doc.title,
                department=doc.department,
                security_level=doc.security_level,
                score=score,
                snippet=doc.content,
            )
            for score, doc in scored[:top_k]
        ]

        latency_ms = round((time.perf_counter() - start) * 1000, 3)

        if record_audit and self._audit_logger is not None:
            self._audit_logger.record(
                AuditLogEntry(
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    user_id=user.user_id,
                    department=user.department.value,
                    clearance_level=int(user.clearance_level),
                    query=query,
                    route_layer="L2_RBAC_RAG",
                    allowed_pool_size=len(authorized_docs),
                    returned_doc_ids=[h.doc_id for h in hits],
                    blocked_reason=None,
                    latency_ms=latency_ms,
                )
            )

        return RetrievalResponse(
            query=query,
            user_id=user.user_id,
            allowed_pool_size=len(authorized_docs),
            blocked_doc_count=blocked_count,
            hits=hits,
            latency_ms=latency_ms,
        )
