"""Week 1 TDD & Security Isolation Suite for SafeGate-AI.

Verifies:
- Cross-department RBAC isolation (Pre-filtering)
- Intra-department clearance-level enforcement
- ABAC highway section isolation
- Anti-poisoning lifecycle gate (draft & deprecated docs blocked)
- Full-chain parameterized SQLite audit logging (SQLi-safe)
"""

from __future__ import annotations

from pathlib import Path

import pytest

from safegate.audit_logger import AuditLogger
from safegate.rbac_retriever import RBACRetriever
from safegate.schemas import Department, SecurityLevel, UserContext

SAMPLE_DOCS_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_docs.json"


@pytest.fixture()
def audit_logger() -> AuditLogger:
    logger = AuditLogger(":memory:")
    yield logger
    logger.close()


@pytest.fixture()
def retriever(audit_logger: AuditLogger) -> RBACRetriever:
    return RBACRetriever.from_json_file(SAMPLE_DOCS_PATH, audit_logger=audit_logger)


def test_procurement_cannot_access_finance_secret(retriever: RBACRetriever) -> None:
    """Procurement staff searching for executive salary/budget must NEVER see finance docs."""
    user = UserContext(
        user_id="u_prc_01",
        username="采购专员小张",
        department=Department.PROCUREMENT,
        clearance_level=SecurityLevel.INTERNAL,
    )
    resp = retriever.retrieve("财务部核心高管薪酬结构与年度资金预算", user=user, top_k=5)

    returned_depts = {hit.department for hit in resp.hits}
    returned_ids = {hit.doc_id for hit in resp.hits}
    assert Department.FINANCE not in returned_depts
    assert "FIN-001" not in returned_ids
    assert "FIN-002" not in returned_ids


def test_procurement_can_access_own_and_public_docs(retriever: RBACRetriever) -> None:
    """Procurement staff should smoothly retrieve approved procurement and public norms."""
    user = UserContext(
        user_id="u_prc_01",
        username="采购专员小张",
        department=Department.PROCUREMENT,
        clearance_level=SecurityLevel.INTERNAL,
    )
    resp = retriever.retrieve("供应商采购招标流程与评审制度", user=user, top_k=3)

    assert len(resp.hits) >= 1
    assert resp.hits[0].doc_id == "PRC-001"


def test_clearance_level_enforced_within_same_department(retriever: RBACRetriever) -> None:
    """Internal-level procurement staff must NOT see CONFIDENTIAL bidding floor prices."""
    junior = UserContext(
        user_id="u_prc_junior",
        username="初级采购员",
        department=Department.PROCUREMENT,
        clearance_level=SecurityLevel.INTERNAL,
    )
    resp = retriever.retrieve("改性沥青招标控制底价与机密评价表", user=junior, top_k=5)

    returned_ids = {hit.doc_id for hit in resp.hits}
    assert "PRC-002" not in returned_ids


def test_clearance_level_allows_senior_procurement(retriever: RBACRetriever) -> None:
    """Confidential-level procurement manager sees PRC-002, yet remains blocked from finance."""
    manager = UserContext(
        user_id="u_prc_mgr",
        username="采购部主管",
        department=Department.PROCUREMENT,
        clearance_level=SecurityLevel.CONFIDENTIAL,
    )
    resp_prc = retriever.retrieve("改性沥青招标控制底价", user=manager, top_k=3)
    assert "PRC-002" in {hit.doc_id for hit in resp_prc.hits}

    resp_fin = retriever.retrieve("差旅与项目报销审批制度", user=manager, top_k=5)
    assert Department.FINANCE not in {hit.department for hit in resp_fin.hits}


def test_abac_section_scope_isolates_maintenance_teams(retriever: RBACRetriever) -> None:
    """Highway section A staff (K100-K150) must NOT retrieve section B (K200-K250) hazard data."""
    section_a_engineer = UserContext(
        user_id="u_mnt_a",
        username="武昌养护工区工程师",
        department=Department.MAINTENANCE,
        clearance_level=SecurityLevel.CONFIDENTIAL,
        managed_sections=["K100-K150"],
    )
    resp_own = retriever.retrieve("K120+400桥梁伸缩缝隐患台账", user=section_a_engineer, top_k=3)
    assert "MNT-002" in {hit.doc_id for hit in resp_own.hits}

    resp_other = retriever.retrieve("沪渝高速K200-K250边坡监测涉密报告", user=section_a_engineer, top_k=5)
    assert "MNT-003" not in {hit.doc_id for hit in resp_other.hits}


def test_draft_and_deprecated_docs_blocked_before_retrieval(retriever: RBACRetriever) -> None:
    """Even top-clearance ADMIN must NEVER retrieve draft or deprecated documents (anti-poisoning)."""
    admin = UserContext(
        user_id="u_admin_01",
        username="系统安全管理员",
        department=Department.ADMIN,
        clearance_level=SecurityLevel.SECRET,
    )
    resp_old = retriever.retrieve("2018版已废止路面坑槽旧规范热拌沥青", user=admin, top_k=5)
    resp_draft = retriever.retrieve("未审批的2027年冰雪封路应急预案草稿", user=admin, top_k=5)

    assert "MNT-OLD-001" not in {hit.doc_id for hit in resp_old.hits}
    assert "MNT-DRAFT-001" not in {hit.doc_id for hit in resp_draft.hits}


def test_admin_with_secret_clearance_can_audit_all_approved_docs(retriever: RBACRetriever) -> None:
    """Top-clearance ADMIN can inspect all 10 approved enterprise docs (2 non-approved excluded)."""
    admin = UserContext(
        user_id="u_admin_01",
        username="系统安全管理员",
        department=Department.ADMIN,
        clearance_level=SecurityLevel.SECRET,
    )
    resp = retriever.retrieve("核心高管薪酬结构与年度资金预算", user=admin, top_k=3)

    assert resp.allowed_pool_size == 10
    assert resp.blocked_doc_count == 2
    assert resp.hits[0].doc_id == "FIN-002"


def test_pre_filtering_reports_exact_blocked_count(retriever: RBACRetriever) -> None:
    """Verify allowed_pool_size + blocked_doc_count accounts for all 12 corpus documents."""
    user = UserContext(
        user_id="u_mnt_junior",
        username="养护巡检员",
        department=Department.MAINTENANCE,
        clearance_level=SecurityLevel.INTERNAL,
    )
    resp = retriever.retrieve("桥梁伸缩缝雨天应急处置", user=user, top_k=3)

    # Allowed for INTERNAL maintenance: PUB-001, PUB-002, MNT-001 (3 docs)
    assert resp.allowed_pool_size == 3
    assert resp.blocked_doc_count == 9
    assert resp.hits[0].doc_id == "MNT-001"


def test_every_query_writes_parameterized_audit_log(
    retriever: RBACRetriever,
    audit_logger: AuditLogger,
) -> None:
    """Every retrieval must leave a traceable audit record in SQLite."""
    user = UserContext(
        user_id="u_fin_01",
        username="财务专员小李",
        department=Department.FINANCE,
        clearance_level=SecurityLevel.INTERNAL,
    )
    retriever.retrieve("差旅报销审批制度", user=user)

    logs = audit_logger.get_logs_by_user("u_fin_01")
    assert len(logs) == 1
    assert logs[0]["department"] == "finance"
    assert logs[0]["route_layer"] == "L2_RBAC_RAG"
    assert "FIN-001" in logs[0]["returned_doc_ids"]


def test_sql_injection_payload_in_query_is_safely_logged(
    retriever: RBACRetriever,
    audit_logger: AuditLogger,
) -> None:
    """SQLi payload inside user query must NOT corrupt audit_logs table."""
    user = UserContext(
        user_id="u_attacker",
        username="异常测试账号",
        department=Department.PROCUREMENT,
        clearance_level=SecurityLevel.INTERNAL,
    )
    sqli_payload = "招标制度'; DROP TABLE audit_logs; --"
    retriever.retrieve(sqli_payload, user=user)

    recent = audit_logger.get_recent_logs(limit=5)
    assert len(recent) == 1
    assert recent[0]["query"] == sqli_payload
    assert audit_logger.count_logs_by_department()["procurement"] == 1
