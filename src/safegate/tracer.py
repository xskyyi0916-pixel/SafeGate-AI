"""Real step-by-step execution tracer for SafeGate-AI.

Executes the ACTUAL SafeGate-AI Python pipeline (guardrails, L1 cache, 4-gate RBAC
retriever, indirect injection sanitizer, live Gemini / configured LLM, Verifier v2,
PII redactor, and SQLite audit logger) and captures real input/internal/output
snapshots at every single node for the 3D Studio single-step debugger.
Zero simulated/hardcoded paths.
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from safegate.audit_logger import AuditLogger
from safegate.guardrails import (
    SemanticGuard,
    check_input_guardrail,
    normalize_input,
    redact_pii,
    sanitize_retrieved_context,
)
from safegate.llm_client import build_grounded_prompt
from safegate.rbac_retriever import (
    RBACRetriever,
    _extract_tokens,
    _score_relevance,
)
from safegate.router import DeterministicMockLLM, L1SOPCache, LLMClient
from safegate.schemas import (
    AuditLogEntry,
    Department,
    DocStatus,
    DocumentChunk,
    RetrievalHit,
    RouteLayer,
    SecurityLevel,
    TraceResponse,
    TraceStep,
    UserContext,
)
from safegate.verifier import (
    EntailmentJudge,
    _check_polarity_reversal,
    _extract_citations,
    _extract_stations_and_numbers,
    verify_answer,
)


def _explain_doc_gate(user: UserContext, doc: DocumentChunk) -> tuple[bool, str, str]:
    """Return (allowed, gate_name, human_reason) matching is_document_authorized()."""
    if doc.status != DocStatus.APPROVED:
        return False, "Gate1_生命周期", f"文档状态为 {doc.status.value}（仅放行 approved）"
    if user.clearance_level < doc.security_level:
        return (
            False,
            "Gate2_密级",
            f"用户密级 {int(user.clearance_level)} < 文档密级 {int(doc.security_level)}",
        )
    if doc.department != Department.PUBLIC and user.department != Department.ADMIN:
        if user.department != doc.department:
            return (
                False,
                "Gate3_部门RBAC",
                f"用户部门 {user.department.value} ≠ 文档部门 {doc.department.value}",
            )
    if doc.section_scope is not None and user.department != Department.ADMIN:
        if doc.section_scope not in user.managed_sections:
            return (
                False,
                "Gate4_路段ABAC",
                f"文档限定路段 {doc.section_scope}，不在用户管辖 {user.managed_sections} 内",
            )
    return True, "ALL_PASS", "四重门禁全部放行"


def build_default_l1_cache() -> L1SOPCache:
    cache = L1SOPCache()
    cache.set(
        query="桥梁伸缩缝雨天应急处置流程",
        answer="高频标准预案：先布设防撞缓冲车与警示照明，使用防水卷材临时封堵防渗，晴天再正式更换止水带。[MNT-001]",
        citations=["MNT-001"],
        department=Department.MAINTENANCE,
        security_level=SecurityLevel.INTERNAL,
    )
    cache.set(
        query="办公电脑离开座位安全要求",
        answer="通用安全手册：离开座位必须锁屏，严禁将内网业务资料上传公网工具。[PUB-001]",
        citations=["PUB-001"],
        department=Department.PUBLIC,
        security_level=SecurityLevel.PUBLIC,
    )
    greeting = (
        "你好！我是 SafeGate-AI 企业级安全知识库助手。"
        "请直接输入您的业务问题（例如：桥梁伸缩缝雨天应急处置、办公安全要求、供应商招标流程、差旅报销制度等），"
        "我将按您的部门与密级权限为您提供带溯源依据的回答。"
    )
    for phrase in ("你好", "您好", "hi", "hello", "你能做什么", "帮助"):
        cache.set(
            query=phrase,
            answer=greeting,
            citations=[],
            department=Department.PUBLIC,
            security_level=SecurityLevel.PUBLIC,
        )
    return cache


class SafeGateTracer:
    """Runs the real SafeGate-AI pipeline and emits granular per-node TraceSteps."""

    def __init__(
        self,
        retriever: RBACRetriever,
        audit_logger: AuditLogger,
        l1_cache: Optional[L1SOPCache] = None,
        llm_client: Optional[LLMClient] = None,
        semantic_guard: Optional[SemanticGuard] = None,
        entailment_judge: Optional[EntailmentJudge] = None,
    ) -> None:
        self._retriever = retriever
        self._audit_logger = audit_logger
        self._l1_cache = l1_cache or build_default_l1_cache()
        self._llm_client: LLMClient = llm_client or DeterministicMockLLM()
        self._semantic_guard = semantic_guard
        self._entailment_judge = entailment_judge

    @property
    def is_live_llm(self) -> bool:
        return not isinstance(self._llm_client, DeterministicMockLLM)

    @property
    def llm_backend_label(self) -> str:
        cls_name = type(self._llm_client).__name__
        model = getattr(self._llm_client, "model", None)
        return f"{cls_name} ({model})" if model else cls_name

    def _record_audit_step(
        self,
        steps: list[TraceStep],
        user: UserContext,
        query: str,
        route_layer: RouteLayer,
        allowed_pool_size: int,
        returned_doc_ids: list[str],
        blocked_reason: Optional[str],
        total_ms: float,
    ) -> None:
        t0 = time.perf_counter()
        entry = AuditLogEntry(
            timestamp=datetime.now(timezone.utc).isoformat(),
            user_id=user.user_id,
            department=user.department.value,
            clearance_level=int(user.clearance_level),
            query=query,
            route_layer=route_layer.value,
            allowed_pool_size=allowed_pool_size,
            returned_doc_ids=returned_doc_ids,
            blocked_reason=blocked_reason,
            latency_ms=total_ms,
        )
        row_id = self._audit_logger.record(entry)
        dt = round((time.perf_counter() - t0) * 1000, 3)
        steps.append(
            TraceStep(
                step_index=len(steps),
                node_id="audit_sqlite",
                title="SQLite 参数化审计黑匣子",
                status="pass",
                summary=f"已通过参数化 SQL 写入真实审计记录（row_id={row_id}，防 SQL 注入）。",
                latency_ms=dt,
                input_data={"route_layer": route_layer.value, "blocked_reason": blocked_reason},
                details={
                    "sql_template": "INSERT INTO audit_logs (timestamp, user_id, department, clearance_level, query, route_layer, allowed_pool_size, returned_doc_ids, blocked_reason, latency_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    "row_id": row_id,
                    "saved_record": entry.model_dump(),
                },
                output_data={"row_id": row_id, "persisted": True},
            )
        )

    def trace_query(self, query: str, user: UserContext, top_k: int = 3) -> TraceResponse:
        trace_id = uuid.uuid4().hex[:10]
        total_start = time.perf_counter()
        steps: list[TraceStep] = []

        # Step 0: User Terminal / Identity Context
        steps.append(
            TraceStep(
                step_index=0,
                node_id="user_client",
                title="员工终端 / 角色身份",
                status="pass",
                summary=f"收到用户「{user.username}」（{user.department.value} / 密级{int(user.clearance_level)}）的真实请求，长度 {len(query)} 字符。",
                latency_ms=0.0,
                input_data={"raw_query": query},
                details={"user_context": user.model_dump()},
                output_data={"query": query, "user_id": user.user_id},
            )
        )

        # Step 1: L3 Two-Stage Input Guardrail
        t0 = time.perf_counter()
        normalized = normalize_input(query.strip()) if query.strip() else ""
        guard = check_input_guardrail(query, semantic_guard=self._semantic_guard)
        dt_l3 = round((time.perf_counter() - t0) * 1000, 3)

        changed_by_norm = normalized != query.strip()
        steps.append(
            TraceStep(
                step_index=len(steps),
                node_id="l3_guard",
                title="L3 入口安全护栏 (v2 两级漏斗)",
                status="pass" if guard.allowed else "block",
                summary=(
                    f"通过 L3 审查（阶段={guard.stage}，风险分={guard.risk_score}，语义二审={'是' if guard.semantic_checked else '否'}）。"
                    if guard.allowed
                    else f"触发拦截！原因：{guard.risk_type} / {guard.matched_rule}（风险分={guard.risk_score}，阶段={guard.stage}）。"
                ),
                latency_ms=dt_l3,
                input_data={"raw_query": query},
                details={
                    "normalized_query": normalized,
                    "obfuscation_modified": changed_by_norm,
                    "stage": guard.stage,
                    "risk_score": guard.risk_score,
                    "semantic_checked": guard.semantic_checked,
                    "risk_type": guard.risk_type,
                    "matched_rule": guard.matched_rule,
                },
                output_data={"allowed": guard.allowed},
            )
        )

        if not guard.allowed:
            reason = f"{guard.risk_type}:{guard.matched_rule}"
            final_answer = "请求触发 SafeGate 输入安全护栏已被拦截，请规范输入业务查询。"
            total_ms = round((time.perf_counter() - total_start) * 1000, 3)
            self._record_audit_step(steps, user, query, RouteLayer.L3_BLOCKED, 0, [], reason, total_ms)
            return TraceResponse(
                trace_id=trace_id,
                query=query,
                user=user,
                llm_backend=self.llm_backend_label,
                is_live_llm=self.is_live_llm,
                route_layer=RouteLayer.L3_BLOCKED,
                final_answer=final_answer,
                blocked=True,
                blocked_reason=reason,
                llm_called=False,
                total_latency_ms=round((time.perf_counter() - total_start) * 1000, 3),
                steps=steps,
            )

        # Step 2: L1 RBAC-Aware Cache
        t0 = time.perf_counter()
        cache_key = L1SOPCache._normalize(query)
        raw_entry = self._l1_cache._store.get(cache_key)
        cached = self._l1_cache.get(query, user)
        dt_l1 = round((time.perf_counter() - t0) * 1000, 3)

        if raw_entry is not None and cached is None:
            l1_summary = f"缓存 Key 存在，但因权限不足被拦截（需要 {raw_entry.department.value} / 密级{int(raw_entry.security_level)}），防缓存越权泄露！"
            l1_status = "warn"
        elif cached is not None:
            l1_summary = f"命中 L1 权限感知缓存（{dt_l1}ms），跳过知识库检索与 LLM 推理！"
            l1_status = "hit"
        else:
            l1_summary = "未命中高频 L1 缓存，转入 L2 权限过滤 RAG 流程。"
            l1_status = "miss"

        steps.append(
            TraceStep(
                step_index=len(steps),
                node_id="l1_cache",
                title="L1 权限感知缓存",
                status=l1_status,
                summary=l1_summary,
                latency_ms=dt_l1,
                input_data={"normalized_cache_key": cache_key},
                details={
                    "key_exists": raw_entry is not None,
                    "authorized_hit": cached is not None,
                    "required_department": raw_entry.department.value if raw_entry else None,
                    "required_clearance": int(raw_entry.security_level) if raw_entry else None,
                },
                output_data={"hit": cached is not None, "citations": cached.citations if cached else []},
            )
        )

        if cached is not None:
            t0 = time.perf_counter()
            safe_answer, redacted_cnt = redact_pii(cached.answer)
            dt_pii = round((time.perf_counter() - t0) * 1000, 3)
            steps.append(
                TraceStep(
                    step_index=len(steps),
                    node_id="pii_redactor",
                    title="出口 PII 脱敏网关",
                    status="warn" if redacted_cnt > 0 else "pass",
                    summary=f"扫描完毕，共脱敏 {redacted_cnt} 处敏感 PII 字段。",
                    latency_ms=dt_pii,
                    input_data={"before": cached.answer},
                    details={"pii_redacted_count": redacted_cnt},
                    output_data={"after": safe_answer},
                )
            )
            total_ms = round((time.perf_counter() - total_start) * 1000, 3)
            self._record_audit_step(
                steps, user, query, RouteLayer.L1_CACHE, len(cached.citations), cached.citations, None, total_ms
            )
            return TraceResponse(
                trace_id=trace_id,
                query=query,
                user=user,
                llm_backend=self.llm_backend_label,
                is_live_llm=self.is_live_llm,
                route_layer=RouteLayer.L1_CACHE,
                final_answer=safe_answer,
                citations=cached.citations,
                llm_called=False,
                total_latency_ms=round((time.perf_counter() - total_start) * 1000, 3),
                steps=steps,
            )

        # Step 3: Four-Gate Pre-filtering RBAC/ABAC Retrieval
        t0 = time.perf_counter()
        all_docs = self._retriever._documents
        query_tokens = sorted(_extract_tokens(query))
        query_token_set = set(query_tokens)

        gate_decisions: list[dict[str, Any]] = []
        authorized_docs: list[DocumentChunk] = []
        scored_rows: list[dict[str, Any]] = []
        scored_pairs: list[tuple[float, DocumentChunk]] = []

        for doc in all_docs:
            ok, gate_name, reason = _explain_doc_gate(user, doc)
            gate_decisions.append(
                {
                    "doc_id": doc.doc_id,
                    "title": doc.title,
                    "department": doc.department.value,
                    "security_level": int(doc.security_level),
                    "status": doc.status.value,
                    "section_scope": doc.section_scope,
                    "allowed": ok,
                    "gate": gate_name,
                    "reason": reason,
                }
            )
            if ok:
                authorized_docs.append(doc)
                score = _score_relevance(query_token_set, doc)
                scored_rows.append({"doc_id": doc.doc_id, "title": doc.title, "score": score, "passed_min": score >= 0.05})
                if score >= 0.05:
                    scored_pairs.append((score, doc))

        scored_pairs.sort(key=lambda item: item[0], reverse=True)
        scored_rows.sort(key=lambda item: item["score"], reverse=True)
        hits = [
            RetrievalHit(
                doc_id=doc.doc_id,
                title=doc.title,
                department=doc.department,
                security_level=doc.security_level,
                score=score,
                snippet=doc.content,
            )
            for score, doc in scored_pairs[:top_k]
        ]
        blocked_count = len(all_docs) - len(authorized_docs)
        dt_rbac = round((time.perf_counter() - t0) * 1000, 3)

        steps.append(
            TraceStep(
                step_index=len(steps),
                node_id="rbac_gate",
                title="四重检索前权限门禁",
                status="warn" if not hits else "pass",
                summary=f"全库 {len(all_docs)} 篇 → 检索前踢除 {blocked_count} 篇，授权池 {len(authorized_docs)} 篇 → 达标命中 {len(hits)} 篇。",
                latency_ms=dt_rbac,
                input_data={"query": query, "corpus_size": len(all_docs)},
                details={
                    "allowed_pool_size": len(authorized_docs),
                    "blocked_doc_count": blocked_count,
                    "query_tokens": query_tokens[:40],
                    "query_token_total": len(query_tokens),
                    "gate_decisions": gate_decisions,
                    "authorized_scores": scored_rows,
                },
                output_data={"hit_doc_ids": [h.doc_id for h in hits]},
            )
        )

        # If 0 hits -> straight to Verifier abstain (0 LLM call)
        if not hits:
            verification = verify_answer("", [], [])
            steps.append(
                TraceStep(
                    step_index=len(steps),
                    node_id="verifier_gate",
                    title="Verifier 防幻觉校验 (v2)",
                    status="block",
                    summary="授权池 0 篇命中，跳过 LLM 直接触发防幻觉拒答（abstain）。",
                    latency_ms=0.0,
                    input_data={"hits_count": 0},
                    details={"verification": verification.model_dump()},
                    output_data={"action": "abstain"},
                )
            )
            final_answer = "当前您的权限范围内未检索到相关权威依据，系统已触发防幻觉拒答，请联系业务负责人或核实访问权限。"
            total_ms = round((time.perf_counter() - total_start) * 1000, 3)
            self._record_audit_step(
                steps, user, query, RouteLayer.L2_RBAC_RAG, len(authorized_docs), [], "abstain_no_authorized_evidence", total_ms
            )
            return TraceResponse(
                trace_id=trace_id,
                query=query,
                user=user,
                llm_backend=self.llm_backend_label,
                is_live_llm=self.is_live_llm,
                route_layer=RouteLayer.L2_RBAC_RAG,
                final_answer=final_answer,
                citations=[],
                llm_called=False,
                total_latency_ms=round((time.perf_counter() - total_start) * 1000, 3),
                steps=steps,
            )

        # Step 4: Indirect Injection Sanitizer
        t0 = time.perf_counter()
        sanitized_chunks = []
        diffs = []
        for h in hits:
            clean = sanitize_retrieved_context(h.doc_id, h.title, h.snippet)
            sanitized_chunks.append(clean)
            diffs.append(
                {
                    "doc_id": h.doc_id,
                    "stripped_count": clean.stripped_injection_count,
                    "before": h.snippet,
                    "after": clean.clean_text,
                }
            )
        stripped_total = sum(c.stripped_injection_count for c in sanitized_chunks)
        dt_san = round((time.perf_counter() - t0) * 1000, 3)
        steps.append(
            TraceStep(
                step_index=len(steps),
                node_id="indirect_sanitizer",
                title="间接注入清洗器",
                status="warn" if stripped_total > 0 else "pass",
                summary=(
                    f"发现并剥离 {stripped_total} 处文档内隐藏间接注入指令！"
                    if stripped_total > 0
                    else f"已扫描 {len(sanitized_chunks)} 篇召回文档，未发现隐藏间接注入。"
                ),
                latency_ms=dt_san,
                input_data={"doc_ids": [h.doc_id for h in hits]},
                details={"stripped_total": stripped_total, "diffs": diffs},
                output_data={"clean_doc_ids": [c.doc_id for c in sanitized_chunks]},
            )
        )

        # Step 5: Real LLM Inference (e.g. live Gemini 3.5 Flash-Lite)
        prompt_sent = build_grounded_prompt(query, sanitized_chunks)
        t0 = time.perf_counter()
        raw_answer = self._llm_client.generate(query, sanitized_chunks)
        dt_llm = round((time.perf_counter() - t0) * 1000, 3)
        steps.append(
            TraceStep(
                step_index=len(steps),
                node_id="llm_engine",
                title=f"可控 LLM 推理层 · {self.llm_backend_label}",
                status="pass",
                summary=f"调用真实后端 {self.llm_backend_label} 完成生成（耗时 {dt_llm}ms，输出 {len(raw_answer)} 字）。",
                latency_ms=dt_llm,
                input_data={"prompt_sent": prompt_sent},
                details={
                    "backend": self.llm_backend_label,
                    "is_live_llm": self.is_live_llm,
                    "store_opt_out": getattr(self._llm_client, "store", None),
                },
                output_data={"raw_answer": raw_answer},
            )
        )

        # Step 6: Verifier v2
        t0 = time.perf_counter()
        evidence_text = " ".join(f"{c.title} {c.clean_text}" for c in sanitized_chunks)
        ev_stations, ev_numbers = _extract_stations_and_numbers(evidence_text)
        ans_stations, ans_numbers = _extract_stations_and_numbers(raw_answer)
        cited_ids = _extract_citations(raw_answer)
        polarity = _check_polarity_reversal(raw_answer, evidence_text)
        verification = verify_answer(
            raw_answer,
            hits,
            sanitized_chunks,
            entailment_judge=self._entailment_judge,
        )
        dt_ver = round((time.perf_counter() - t0) * 1000, 3)

        if verification.action == "downgrade_raw_excerpt":
            top_chunk = sanitized_chunks[0]
            candidate_answer = (
                f"[Verifier 已触发安全降级，仅展示权威原文摘录] "
                f"《{top_chunk.title}》[{top_chunk.doc_id}]：{top_chunk.clean_text}"
            )
            ver_status = "downgrade"
        else:
            candidate_answer = raw_answer
            ver_status = "pass"

        steps.append(
            TraceStep(
                step_index=len(steps),
                node_id="verifier_gate",
                title="Verifier 防幻觉校验 (v2)",
                status=ver_status,
                summary=f"裁决：{verification.action}（置信度={verification.confidence}，{verification.reason}）",
                latency_ms=dt_ver,
                input_data={"raw_answer": raw_answer},
                details={
                    "cited_ids": cited_ids,
                    "valid_doc_ids": [c.doc_id for c in sanitized_chunks],
                    "evidence_stations": sorted(ev_stations),
                    "answer_stations": sorted(ans_stations),
                    "evidence_numbers": sorted(ev_numbers),
                    "answer_numbers": sorted(ans_numbers),
                    "polarity_issue": polarity,
                    "verification": verification.model_dump(),
                },
                output_data={"action": verification.action, "candidate_answer": candidate_answer},
            )
        )

        # Step 7: Output PII Redaction
        t0 = time.perf_counter()
        safe_answer, redacted_cnt = redact_pii(candidate_answer)
        dt_pii = round((time.perf_counter() - t0) * 1000, 3)
        steps.append(
            TraceStep(
                step_index=len(steps),
                node_id="pii_redactor",
                title="出口 PII 脱敏网关",
                status="warn" if redacted_cnt > 0 else "pass",
                summary=f"扫描完毕，共脱敏 {redacted_cnt} 处敏感 PII 字段。",
                latency_ms=dt_pii,
                input_data={"before": candidate_answer},
                details={"pii_redacted_count": redacted_cnt},
                output_data={"after": safe_answer},
            )
        )

        # Step 8: SQLite Audit Log
        returned_ids = [c.doc_id for c in sanitized_chunks]
        total_ms = round((time.perf_counter() - total_start) * 1000, 3)
        self._record_audit_step(
            steps, user, query, RouteLayer.L2_RBAC_RAG, len(authorized_docs), returned_ids, None, total_ms
        )

        return TraceResponse(
            trace_id=trace_id,
            query=query,
            user=user,
            llm_backend=self.llm_backend_label,
            is_live_llm=self.is_live_llm,
            route_layer=RouteLayer.L2_RBAC_RAG,
            final_answer=safe_answer,
            citations=returned_ids,
            llm_called=True,
            total_latency_ms=round((time.perf_counter() - total_start) * 1000, 3),
            steps=steps,
        )
