"""Anti-hallucination Verifier with confidence scoring and safe downgrade/abstain."""

from __future__ import annotations

import re

from safegate.schemas import RetrievalHit, SanitizedChunk, VerificationResult


def _content_tokens(text: str) -> set[str]:
    normalized = text.lower()
    tokens: set[str] = set(re.findall(r"[a-z0-9_+-]+", normalized))
    for run in re.findall(r"[\u4e00-\u9fff]+", normalized):
        for i in range(len(run) - 1):
            tokens.add(run[i : i + 2])
    return tokens


def verify_answer(
    answer: str,
    hits: list[RetrievalHit],
    sanitized_chunks: list[SanitizedChunk],
    min_retrieval_score: float = 0.12,
    min_grounding_ratio: float = 0.20,
) -> VerificationResult:
    """Verify that LLM output is strictly grounded in authorized retrieved documents.

    Actions:
    - "abstain": No authorized evidence found (refuse to speculate).
    - "downgrade_raw_excerpt": Weak retrieval or ungrounded LLM output (fallback to verbatim excerpt).
    - "accept": Grounded answer backed by verified sources.
    """
    if not hits or not sanitized_chunks:
        return VerificationResult(
            passed=False,
            confidence=0.0,
            action="abstain",
            reason="授权知识库中未检索到可靠依据，触发防幻觉拒答。",
            citations=[],
        )

    top_score = hits[0].score
    doc_ids = [chunk.doc_id for chunk in sanitized_chunks]

    evidence_text = " ".join(f"{c.title} {c.clean_text}" for c in sanitized_chunks)
    evidence_tokens = _content_tokens(evidence_text)
    answer_tokens = _content_tokens(answer)

    if not answer_tokens or not evidence_tokens:
        grounding_ratio = 0.0
    else:
        overlap = len(answer_tokens & evidence_tokens)
        grounding_ratio = overlap / len(answer_tokens)

    confidence = round(min(1.0, 0.5 * top_score + 0.5 * grounding_ratio), 4)

    if top_score < min_retrieval_score or grounding_ratio < min_grounding_ratio:
        return VerificationResult(
            passed=False,
            confidence=confidence,
            action="downgrade_raw_excerpt",
            reason=(
                f"回答与检索原文一致性偏低（top_score={top_score:.2f}, "
                f"grounding={grounding_ratio:.2f}），已自动降级为仅展示权威原文摘录。"
            ),
            citations=doc_ids,
        )

    return VerificationResult(
        passed=True,
        confidence=confidence,
        action="accept",
        reason="回答通过 Verifier 事实一致性与溯源校验。",
        citations=doc_ids,
    )
