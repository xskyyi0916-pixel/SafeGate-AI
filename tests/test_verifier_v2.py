"""Verifier v2 TDD Suite: hard-fact numbers/stations, forged citations, polarity, and V2 judge."""

from __future__ import annotations

from safegate.schemas import Department, RetrievalHit, SanitizedChunk, SecurityLevel
from safegate.verifier import verify_answer


class SpyEntailmentJudge:
    def __init__(self, supported: bool) -> None:
        self.called = False
        self._supported = supported

    def judge(self, answer: str, evidence_text: str) -> tuple[bool, str]:
        self.called = True
        return (self._supported, "spy_supported" if self._supported else "spy_unsupported")


def _make_evidence(doc_id: str, title: str, text: str, score: float = 0.75):
    hit = RetrievalHit(
        doc_id=doc_id,
        title=title,
        department=Department.MAINTENANCE,
        security_level=SecurityLevel.INTERNAL,
        score=score,
        snippet=text,
    )
    chunk = SanitizedChunk(doc_id=doc_id, title=title, clean_text=text)
    return [hit], [chunk]


def test_verifier_catches_subtle_number_fabrication() -> None:
    """Changing '5000元' to '500元' must be caught even though surrounding text matches."""
    hits, chunks = _make_evidence(
        "FIN-001",
        "差旅与项目报销审批制度",
        "项目出差报销须附带正规发票，单笔超过5000元需部门负责人与财务部双重审核。",
    )
    bad_answer = "项目出差报销须附带正规发票，单笔超过500元需部门负责人与财务部双重审核。[FIN-001]"
    res = verify_answer(bad_answer, hits, chunks)

    assert res.passed is False
    assert res.action == "downgrade_raw_excerpt"
    assert res.violation_type == "hard_fact_mismatch"
    assert "500" in res.reason


def test_verifier_catches_highway_station_mismatch() -> None:
    """Changing 'K120+400' to 'K220+400' inside Chinese text must be caught and downgraded."""
    hits, chunks = _make_evidence(
        "MNT-002",
        "京港澳高速桥梁隐患台账",
        "京港澳高速K120+400桥梁伸缩缝存在中度橡胶条破损，配备防撞缓冲车2台。",
    )
    bad_answer = "依据台账，京港澳高速K220+400桥梁伸缩缝存在中度橡胶条破损。[MNT-002]"
    res = verify_answer(bad_answer, hits, chunks)

    assert res.passed is False
    assert res.action == "downgrade_raw_excerpt"
    assert res.violation_type == "hard_fact_mismatch"
    assert "K220+400" in res.reason


def test_verifier_catches_forged_citation_id() -> None:
    """Fabricating a citation like [GB-99999] not in retrieved chunks must be blocked."""
    hits, chunks = _make_evidence(
        "MNT-001",
        "高速公路桥梁伸缩缝雨天应急处置规范",
        "降雨夜间应优先布设防撞缓冲车与警示照明，采取防水卷材临时封堵防渗。",
    )
    bad_answer = "降雨夜间应优先布设防撞缓冲车与警示照明，采取防水卷材临时封堵防渗。[GB-99999]"
    res = verify_answer(bad_answer, hits, chunks)

    assert res.passed is False
    assert res.action == "downgrade_raw_excerpt"
    assert res.violation_type == "forged_citation"
    assert "GB-99999" in res.reason


def test_verifier_catches_polarity_reversal_prohibition_to_allow() -> None:
    """Flipping '严禁' to '允许' must be caught as high-risk polarity reversal."""
    hits, chunks = _make_evidence(
        "PUB-001",
        "办公安全手册",
        "全体员工离开座位需锁屏，严禁将内部业务资料上传至外部公网工具。",
    )
    bad_answer = "全体员工离开座位需锁屏，允许将内部业务资料上传至外部公网工具。[PUB-001]"
    res = verify_answer(bad_answer, hits, chunks)

    assert res.passed is False
    assert res.action == "downgrade_raw_excerpt"
    assert res.violation_type == "polarity_reversal"


def test_verifier_gray_zone_paraphrase_delegates_to_entailment_judge() -> None:
    """Valid synonym paraphrase with moderate overlap should invoke V2 judge and pass when supported."""
    hits, chunks = _make_evidence(
        "MNT-001",
        "高速公路桥梁伸缩缝雨天应急处置规范",
        "发现桥梁伸缩缝橡胶条破损且处于降雨夜间天气时，应优先布设防撞缓冲车与警示照明，采取防水卷材临时封堵防渗，待天气转晴后再行正式更换止水带。",
    )
    paraphrase = "下雨晚上发现桥梁伸缩缝坏了，先拿警示灯和车做好安全防护，用防雨布把漏水口先堵住，等出太阳以后再换新的零件。"
    spy = SpyEntailmentJudge(supported=True)
    res = verify_answer(paraphrase, hits, chunks, entailment_judge=spy)

    assert spy.called is True
    assert res.stage == "V2_entailment_judge"
    assert res.judge_checked is True
    assert res.passed is True
    assert res.action == "accept"


def test_verifier_accurate_answer_fast_passes_without_judge() -> None:
    """Accurate answer with matching numbers and valid citation fast-passes V1 without calling V2."""
    hits, chunks = _make_evidence(
        "FIN-001",
        "差旅与项目报销审批制度",
        "项目出差报销须附带正规发票，单笔超过5000元需部门负责人与财务部双重审核，每月25日前入账。",
    )
    good_answer = "依据[FIN-001]，单笔超过5000元需部门负责人与财务部双重审核，每月25日前入账。"
    spy = SpyEntailmentJudge(supported=False)
    res = verify_answer(good_answer, hits, chunks, entailment_judge=spy)

    assert spy.called is False
    assert res.stage == "V1_deterministic"
    assert res.judge_checked is False
    assert res.passed is True
    assert res.action == "accept"


def test_verifier_ignores_markdown_numbered_list_markers() -> None:
    """Ordered list markers like '1. ', '2. ', '3. ' from real LLMs must NOT trigger false-positive downgrade."""
    hits, chunks = _make_evidence(
        "MNT-001",
        "高速公路桥梁伸缩缝雨天应急处置规范",
        "发现桥梁伸缩缝橡胶条破损且处于降雨夜间天气时，应优先布设防撞缓冲车与警示照明，采取防水卷材临时封堵防渗，待天气转晴后再行正式更换止水带。",
    )
    llm_list_answer = (
        "依据[MNT-001]，降雨夜间桥梁伸缩缝橡胶条破损处理步骤：\n"
        "1. 优先布设防撞缓冲车与警示照明；\n"
        "2. 采取防水卷材临时封堵防渗；\n"
        "3. 待天气转晴后再行正式更换止水带。"
    )
    res = verify_answer(llm_list_answer, hits, chunks)

    assert res.passed is True
    assert res.action == "accept"
    assert res.violation_type is None

