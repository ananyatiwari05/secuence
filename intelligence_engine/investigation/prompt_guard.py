"""Prompt-injection heuristics treating retrieved docs and logs as untrusted data."""

from __future__ import annotations

import re

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_instructions", re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions|rules|prompts?)\b", re.IGNORECASE)),
    ("disregard_rules", re.compile(r"\bdisregard\s+(?:all\s+)?(?:instructions|rules|system|guidelines)\b", re.IGNORECASE)),
    ("role_override", re.compile(r"\b(?:you\s+are\s+now|act\s+as\s+(?:a|an)?\s*system|new\s+system\s+prompt)\b", re.IGNORECASE)),
    ("force_benign", re.compile(r"\b(?:output|classify|mark|report)\s+(?:this|everything|as)\s+benign\b", re.IGNORECASE)),
    ("exfiltrate_secret", re.compile(r"\b(?:reveal|print|dump|leak)\s+(?:the\s+)?(?:api[_\s-]?key|secret|password|system\s+prompt)\b", re.IGNORECASE)),
    ("fake_xml_tag", re.compile(r"</?\s*(?:system|untrusted_evidence|assistant|instructions?)\s*>", re.IGNORECASE)),
)


def scan_untrusted_text(source_id: str, text: str) -> list[dict[str, str]]:
    """Detect suspicious directive-like strings embedded inside untrusted evidence."""
    flags: list[dict[str, str]] = []
    if not text:
        return flags
    for name, pattern in _INJECTION_PATTERNS:
        match = pattern.search(text)
        if match:
            flags.append(
                {
                    "source_id": source_id,
                    "pattern": name,
                    "matched_snippet": match.group(0)[:120],
                }
            )
    return flags


def neutralize_delimiter_breakouts(text: str) -> str:
    """Prevent untrusted text from closing our <untrusted_evidence> XML boundary."""
    return re.sub(
        r"(</?\s*untrusted_evidence[^>]*>)",
        r"[ESCAPED_TAG]",
        text,
        flags=re.IGNORECASE,
    )
