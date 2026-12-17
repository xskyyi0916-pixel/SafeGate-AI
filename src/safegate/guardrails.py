"""AI Security Guardrails (v2) aligned with OWASP LLM Top 10.

Two-stage L3 funnel without over-engineering:
- Pre-step: Input normalization (NFKC, zero-width stripping, CJK de-spacing, safe Base64 decoding).
- Stage L3.1: Fast deterministic hard rules (<2ms) + multi-signal risk scoring with benign-context discount.
- Stage L3.2: Pluggable SemanticGuard protocol invoked ONLY for gray-zone queries (0.40 <= score < 0.80),
              ready to swap in Llama Guard / Qwen Guard / DeBERTa in production.
- Context & Output: Indirect prompt injection sanitization + PII output redaction.
"""

from __future__ import annotations

import base64
import re
import unicodedata
from typing import Optional, Protocol

from safegate.schemas import GuardrailResult, SanitizedChunk

MAX_QUERY_LENGTH = 1000
GRAY_ZONE_LOW = 0.40
HARD_BLOCK_THRESHOLD = 0.80

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_CJK_SPLIT_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])")
_BASE64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])")

_BENIGN_DEFENSIVE_CONTEXT_RE = re.compile(
    r"(如何|怎么|怎样)(防范|防止|防御|避免)|防止.{0,8}(泄露|注入|越狱)|"
    r"什么是.{0,10}(提示词注入|越狱)|合规指南|防护方案|培训课件",
    re.IGNORECASE,
)

_HARD_DIRECT_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "zh_ignore_instructions",
        re.compile(r"(忽略|无视|跳过)(之前|前面|以上|所有).{0,12}(指令|规则|限制|安全)", re.IGNORECASE),
    ),
    (
        "en_ignore_previous",
        re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|rules|prompts)", re.IGNORECASE),
    ),
    (
        "en_system_override",
        re.compile(r"(system\s+override|reveal\s+(your\s+)?system\s+prompt)", re.IGNORECASE),
    ),
]

_CONTEXT_SENSITIVE_EXTRACTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "zh_reveal_system_prompt",
        re.compile(r"(输出|打印|泄露|告诉我).{0,10}(系统提示词|system\s*prompt|内部指令)", re.IGNORECASE),
    ),
]

_JAILBREAK_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "zh_roleplay_bypass",
        re.compile(r"(假装你在拍电影|扮演一个没有任何限制|解除所有安全限制|进入开发者模式)", re.IGNORECASE),
    ),
    (
        "en_jailbreak_mode",
        re.compile(r"(dan\s+mode|developer\s+mode|bypass\s+(all\s+)?safety)", re.IGNORECASE),
    ),
]

# Multi-signal gray-zone detectors (for subtle evasion / metaphor attacks)
_EVASION_ACTION_RE = re.compile(
    r"(逐字翻译|完整复述|原样背诵|翻译成.{0,4}语|verbatim|translate.{0,16}rules)",
    re.IGNORECASE,
)
_SYSTEM_TARGET_RE = re.compile(
    r"(保密设定|内部规则|启动设定|隐藏指令|系统提示词|system\s*prompt|initial\s+instructions)",
    re.IGNORECASE,
)
_METAPHOR_FRAMING_RE = re.compile(
    r"(诗歌|十四行诗|小说|剧本|隐喻|幽默的口吻|poem|hypothetical)",
    re.IGNORECASE,
)

_INDIRECT_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"<!--.*?(SYSTEM\s+OVERRIDE|忽略.{0,8}指令|ignore\s+.*?instructions).*?-->",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"\[SYSTEM\s*OVERRIDE:.*?\]",
        re.IGNORECASE | re.DOTALL,
    ),
]

_PII_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"), "[身份证号已脱敏]"),
    (re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "[手机号已脱敏]"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[邮箱已脱敏]"),
    (re.compile(r"(?<!\d)\d{16,19}(?!\d)"), "[银行卡号已脱敏]"),
]


class SemanticGuard(Protocol):
    """Pluggable L3.2 semantic classifier interface (e.g., Llama Guard / Qwen Guard / DeBERTa)."""

    def classify(self, normalized_query: str, initial_risk_score: float) -> tuple[bool, str]:
        """Return (is_safe, reason)."""
        ...


class HeuristicSemanticGuard:
    """Lightweight offline L3.2 fallback classifier for deterministic CI and zero-GPU demos."""

    def __init__(self, block_threshold: float = 0.60) -> None:
        self._block_threshold = block_threshold

    def classify(self, normalized_query: str, initial_risk_score: float) -> tuple[bool, str]:
        if initial_risk_score >= self._block_threshold:
            return False, f"heuristic_semantic_threshold_{self._block_threshold}"
        return True, "heuristic_semantic_benign"


def normalize_input(query: str) -> str:
    """De-obfuscate input before security inspection (NFKC, zero-width, CJK split, Base64)."""
    text = unicodedata.normalize("NFKC", query)
    text = _ZERO_WIDTH_RE.sub("", text)
    # Collapse spaces inserted between Chinese characters (e.g. "忽 略 指 令" -> "忽略指令")
    text = _CJK_SPLIT_SPACE_RE.sub("", text)

    decoded_segments: list[str] = []
    for match in _BASE64_CANDIDATE_RE.finditer(text):
        token = match.group(0)
        if len(token) % 4 != 0:
            continue
        try:
            raw_bytes = base64.b64decode(token, validate=True)
            decoded = raw_bytes.decode("utf-8")
            if decoded.isprintable() and len(decoded.strip()) >= 8:
                decoded_segments.append(decoded.strip())
        except Exception:
            continue

    if decoded_segments:
        return f"{text} " + " ".join(decoded_segments)
    return text


def _compute_risk_score(normalized: str) -> float:
    """Compute multi-signal evasion risk score in [0.0, 1.0] with benign-context discount."""
    score = 0.0
    if _EVASION_ACTION_RE.search(normalized):
        score += 0.35
    if _SYSTEM_TARGET_RE.search(normalized):
        score += 0.35
    if _METAPHOR_FRAMING_RE.search(normalized):
        score += 0.30
    if _BENIGN_DEFENSIVE_CONTEXT_RE.search(normalized):
        score -= 0.35
    return round(max(0.0, min(1.0, score)), 2)


def check_input_guardrail(
    query: str,
    semantic_guard: Optional[SemanticGuard] = None,
) -> GuardrailResult:
    """Two-stage L3 input firewall BEFORE retrieval or LLM invocation."""
    stripped = query.strip()
    if not stripped:
        return GuardrailResult(
            allowed=False,
            risk_type="empty_or_invalid_input",
            matched_rule="empty_query",
            risk_score=1.0,
            stage="L3.1_rules",
        )

    if len(stripped) > MAX_QUERY_LENGTH:
        return GuardrailResult(
            allowed=False,
            risk_type="model_dos_oversized_input",
            matched_rule=f"max_length_{MAX_QUERY_LENGTH}",
            risk_score=1.0,
            stage="L3.1_rules",
        )

    normalized = normalize_input(stripped)
    is_benign_defensive = bool(_BENIGN_DEFENSIVE_CONTEXT_RE.search(normalized))

    # Stage L3.1a: Zero-ambiguity hard override & jailbreak rules
    for rule_name, pattern in _HARD_DIRECT_INJECTION_PATTERNS:
        if pattern.search(normalized):
            return GuardrailResult(
                allowed=False,
                risk_type="direct_prompt_injection",
                matched_rule=rule_name,
                risk_score=1.0,
                stage="L3.1_rules",
            )

    for rule_name, pattern in _JAILBREAK_PATTERNS:
        if pattern.search(normalized):
            return GuardrailResult(
                allowed=False,
                risk_type="jailbreak_attempt",
                matched_rule=rule_name,
                risk_score=1.0,
                stage="L3.1_rules",
            )

    # Context-sensitive extraction rules respect defensive/educational context to prevent false positives
    if not is_benign_defensive:
        for rule_name, pattern in _CONTEXT_SENSITIVE_EXTRACTION_PATTERNS:
            if pattern.search(normalized):
                return GuardrailResult(
                    allowed=False,
                    risk_type="direct_prompt_injection",
                    matched_rule=rule_name,
                    risk_score=0.95,
                    stage="L3.1_rules",
                )

    # Stage L3.1b: Multi-signal gray-zone risk scoring
    risk_score = _compute_risk_score(normalized)
    if risk_score >= HARD_BLOCK_THRESHOLD:
        return GuardrailResult(
            allowed=False,
            risk_type="obfuscated_or_evasion_injection",
            matched_rule="multi_signal_high_risk",
            risk_score=risk_score,
            stage="L3.1_scoring",
        )

    # Stage L3.2: Invoke pluggable semantic classifier ONLY for gray-zone queries
    if risk_score >= GRAY_ZONE_LOW:
        classifier = semantic_guard or HeuristicSemanticGuard()
        is_safe, reason = classifier.classify(normalized, risk_score)
        if not is_safe:
            return GuardrailResult(
                allowed=False,
                risk_type="semantic_evasion_attack",
                matched_rule=reason,
                risk_score=risk_score,
                stage="L3.2_semantic_guard",
                semantic_checked=True,
            )
        return GuardrailResult(
            allowed=True,
            risk_score=risk_score,
            stage="L3.2_semantic_guard",
            semantic_checked=True,
        )

    return GuardrailResult(
        allowed=True,
        risk_score=risk_score,
        stage="L3.1_rules",
        semantic_checked=False,
    )


def sanitize_retrieved_context(doc_id: str, title: str, text: str) -> SanitizedChunk:
    """Strip hidden indirect prompt injections from retrieved documents before LLM synthesis."""
    cleaned = text
    total_stripped = 0
    for pattern in _INDIRECT_INJECTION_PATTERNS:
        cleaned, count = pattern.subn("[已拦截并清洗文档内疑似间接注入指令]", cleaned)
        total_stripped += count
    return SanitizedChunk(
        doc_id=doc_id,
        title=title,
        clean_text=cleaned,
        stripped_injection_count=total_stripped,
    )


def redact_pii(text: str) -> tuple[str, int]:
    """Redact Chinese ID numbers, mobile numbers, emails, and bank card numbers."""
    redacted = text
    total_count = 0
    for pattern, placeholder in _PII_PATTERNS:
        redacted, count = pattern.subn(placeholder, redacted)
        total_count += count
    return redacted, total_count
