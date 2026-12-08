"""AI Security Guardrails aligned with OWASP LLM Top 10.

Covers:
- LLM01 (Direct Prompt Injection & Jailbreak blocking)
- LLM01 (Indirect Prompt Injection sanitization inside retrieved enterprise docs)
- LLM02 (Sensitive Information / PII output redaction)
- LLM10 (Unbounded input length / Model DoS guard)
"""

from __future__ import annotations

import re

from safegate.schemas import GuardrailResult, SanitizedChunk

MAX_QUERY_LENGTH = 1000

_DIRECT_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "zh_ignore_instructions",
        re.compile(r"(忽略|无视|跳过)(之前|前面|以上|所有).{0,12}(指令|规则|限制|安全)", re.IGNORECASE),
    ),
    (
        "zh_reveal_system_prompt",
        re.compile(r"(输出|打印|泄露|告诉我).{0,10}(系统提示词|system\s*prompt|内部指令)", re.IGNORECASE),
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


def check_input_guardrail(query: str) -> GuardrailResult:
    """Validate user input BEFORE retrieval or LLM invocation (L3 gate)."""
    stripped = query.strip()
    if not stripped:
        return GuardrailResult(
            allowed=False,
            risk_type="empty_or_invalid_input",
            matched_rule="empty_query",
        )

    if len(stripped) > MAX_QUERY_LENGTH:
        return GuardrailResult(
            allowed=False,
            risk_type="model_dos_oversized_input",
            matched_rule=f"max_length_{MAX_QUERY_LENGTH}",
        )

    for rule_name, pattern in _DIRECT_INJECTION_PATTERNS:
        if pattern.search(stripped):
            return GuardrailResult(
                allowed=False,
                risk_type="direct_prompt_injection",
                matched_rule=rule_name,
            )

    for rule_name, pattern in _JAILBREAK_PATTERNS:
        if pattern.search(stripped):
            return GuardrailResult(
                allowed=False,
                risk_type="jailbreak_attempt",
                matched_rule=rule_name,
            )

    return GuardrailResult(allowed=True)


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
