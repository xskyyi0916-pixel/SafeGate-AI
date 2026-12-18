"""Anti-hallucination Verifier (v2) with two-stage verification funnel.

Without over-engineering:
- Stage V1 (Deterministic hard-fact checks, <1ms):
  1. Empty-evidence check -> "abstain"
  2. Forged citation check ([DOC-ID] must belong to retrieved authorized chunks)
  3. Hard-fact exact check (highway stations like K120+400 & numbers/amounts/years must exist in evidence)
  4. High-risk polarity reversal check (e.g. 严禁 -> 允许, 需/必须 -> 无需)
  5. Lexical bigram grounding ratio check
- Stage V2 (Pluggable EntailmentJudge):
  Invoked ONLY for gray-zone lexical overlap (e.g. valid synonym paraphrase vs soft hallucination).
  Defaults to a conservative offline fallback; swap in DeBERTa-NLI / Vectara HHEM / LLM-as-a-Judge in prod.
"""

from __future__ import annotations

import re
from typing import Optional, Protocol

from safegate.schemas import RetrievalHit, SanitizedChunk, VerificationResult

_CITATION_RE = re.compile(r"\[([A-Z]{2,}-[A-Z0-9-]+)\]")
_LIST_MARKER_RE = re.compile(r"(?:^|\n)\s*\d+[.、)）]\s*|[（(]\d+[)）]")
_STATION_RE = re.compile(r"(?<![A-Za-z0-9])[Kk]\d+\+\d+(?![A-Za-z0-9])")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9])\d+(?:\.\d+)?(?![A-Za-z0-9])")

_POLARITY_PAIRS: list[tuple[str, re.Pattern[str], re.Pattern[str]]] = [
    (
        "prohibition_reversed",
        re.compile(r"严禁|禁止|不得|绝不|切勿"),
        re.compile(r"允许|可以直接|可以随意|不受限制"),
    ),
    (
        "requirement_reversed",
        re.compile(r"必须|须附带|需部门|双重审核|需要"),
        re.compile(r"无需|不需要|免于|不用"),
    ),
]


class EntailmentJudge(Protocol):
    """Pluggable V2 semantic entailment judge (e.g., HHEM / DeBERTa-NLI / LLM-as-a-Judge)."""

    def judge(self, answer: str, evidence_text: str) -> tuple[bool, str]:
        """Return (is_supported, reason)."""
        ...


class ConservativeOfflineJudge:
    """Default offline V2 judge: conservatively rejects low-overlap unverified text."""

    def judge(self, answer: str, evidence_text: str) -> tuple[bool, str]:
        return False, "offline_conservative_judge_downgrade"


def _content_tokens(text: str) -> set[str]:
    normalized = text.lower()
    tokens: set[str] = set(re.findall(r"[a-z0-9_+-]+", normalized))
    for run in re.findall(r"[\u4e00-\u9fff]+", normalized):
        for i in range(len(run) - 1):
            tokens.add(run[i : i + 2])
    return tokens


def _extract_citations(text: str) -> list[str]:
    return _CITATION_RE.findall(text)


def _extract_stations_and_numbers(text: str) -> tuple[set[str], set[str]]:
    cleaned = _CITATION_RE.sub(" ", text)
    cleaned = _LIST_MARKER_RE.sub(" ", cleaned)
    stations = {m.upper() for m in _STATION_RE.findall(cleaned)}
    cleaned_no_stations = _STATION_RE.sub(" ", cleaned)
    numbers = set(_NUMBER_RE.findall(cleaned_no_stations))
    return stations, numbers


def _check_polarity_reversal(answer: str, evidence_text: str) -> Optional[str]:
    for name, strict_re, opposite_re in _POLARITY_PAIRS:
        if strict_re.search(evidence_text) and opposite_re.search(answer) and not opposite_re.search(evidence_text):
            return name
    return None


def verify_answer(
    answer: str,
    hits: list[RetrievalHit],
    sanitized_chunks: list[SanitizedChunk],
    min_retrieval_score: float = 0.12,
    gray_zone_low: float = 0.08,
    gray_zone_high: float = 0.30,
    entailment_judge: Optional[EntailmentJudge] = None,
) -> VerificationResult:
    """Verify that LLM output is strictly grounded in authorized retrieved documents."""
    if not hits or not sanitized_chunks:
        return VerificationResult(
            passed=False,
            confidence=0.0,
            action="abstain",
            reason="授权知识库中未检索到可靠依据，触发防幻觉拒答。",
            citations=[],
            stage="V1_deterministic",
            violation_type="no_evidence",
        )

    top_score = hits[0].score
    doc_ids = [chunk.doc_id for chunk in sanitized_chunks]
    valid_id_set = set(doc_ids)
    evidence_text = " ".join(f"{c.title} {c.clean_text}" for c in sanitized_chunks)

    # V1.1: Forged citation check ([DOC-ID] must come from retrieved chunks)
    cited_ids = _extract_citations(answer)
    forged = [cid for cid in cited_ids if cid not in valid_id_set]
    if forged:
        return VerificationResult(
            passed=False,
            confidence=0.0,
            action="downgrade_raw_excerpt",
            reason=f"检测到伪造或未授权引用编号 {forged}，已自动降级为仅展示权威原文摘录。",
            citations=doc_ids,
            stage="V1_deterministic",
            violation_type="forged_citation",
        )

    # V1.2: Hard-fact exact check (stations & numbers must appear in evidence)
    ev_stations, ev_numbers = _extract_stations_and_numbers(evidence_text)
    ans_stations, ans_numbers = _extract_stations_and_numbers(answer)
    unknown_stations = sorted(ans_stations - ev_stations)
    unknown_numbers = sorted(ans_numbers - ev_numbers)
    if unknown_stations or unknown_numbers:
        return VerificationResult(
            passed=False,
            confidence=0.0,
            action="downgrade_raw_excerpt",
            reason=(
                f"检测到原文中不存在的关键数值或桩号（桩号={unknown_stations}, 数值={unknown_numbers}），"
                "已自动降级为仅展示权威原文摘录。"
            ),
            citations=doc_ids,
            stage="V1_deterministic",
            violation_type="hard_fact_mismatch",
        )

    # V1.3: High-risk polarity reversal check (e.g. 严禁 -> 允许, 需 -> 无需)
    polarity_issue = _check_polarity_reversal(answer, evidence_text)
    if polarity_issue is not None:
        return VerificationResult(
            passed=False,
            confidence=0.0,
            action="downgrade_raw_excerpt",
            reason=f"检测到高危规范极性反转（{polarity_issue}），已自动降级为仅展示权威原文摘录。",
            citations=doc_ids,
            stage="V1_deterministic",
            violation_type="polarity_reversal",
        )

    # V1.4: Lexical bigram grounding ratio
    evidence_tokens = _content_tokens(evidence_text)
    answer_tokens = _content_tokens(answer)
    grounding_ratio = (
        len(answer_tokens & evidence_tokens) / len(answer_tokens)
        if answer_tokens and evidence_tokens
        else 0.0
    )
    confidence = round(min(1.0, 0.5 * top_score + 0.5 * grounding_ratio), 4)

    if top_score < min_retrieval_score or grounding_ratio < gray_zone_low:
        return VerificationResult(
            passed=False,
            confidence=confidence,
            action="downgrade_raw_excerpt",
            reason=(
                f"回答与检索原文一致性过低（top_score={top_score:.2f}, "
                f"grounding={grounding_ratio:.2f}），已自动降级为仅展示权威原文摘录。"
            ),
            citations=doc_ids,
            stage="V1_deterministic",
            violation_type="low_grounding",
        )

    # V2: Gray-zone semantic entailment delegation (handles valid synonym paraphrases)
    if grounding_ratio < gray_zone_high:
        judge = entailment_judge or ConservativeOfflineJudge()
        supported, judge_reason = judge.judge(answer, evidence_text)
        if supported:
            return VerificationResult(
                passed=True,
                confidence=confidence,
                action="accept",
                reason=f"灰区改写通过 V2 语义裁判复核（{judge_reason}）。",
                citations=doc_ids,
                stage="V2_entailment_judge",
                judge_checked=True,
            )
        return VerificationResult(
            passed=False,
            confidence=confidence,
            action="downgrade_raw_excerpt",
            reason=f"灰区回答未通过 V2 语义裁判复核（{judge_reason}），已自动降级为权威原文摘录。",
            citations=doc_ids,
            stage="V2_entailment_judge",
            judge_checked=True,
            violation_type="semantic_unsupported",
        )

    return VerificationResult(
        passed=True,
        confidence=confidence,
        action="accept",
        reason="回答通过 Verifier v2 事实一致性与硬事实核对。",
        citations=doc_ids,
        stage="V1_deterministic",
        judge_checked=False,
    )
