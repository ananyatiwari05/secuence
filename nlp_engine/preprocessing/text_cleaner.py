"""Conservative cybersecurity text cleaning that preserves technical identifiers."""

from __future__ import annotations

import html
import re

_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")
_CITATION_TAG_RE = re.compile(r"\(Citation:\s*[^)]+\)")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_CODE_FENCE_RE = re.compile(r"<code>(.*?)</code>", re.IGNORECASE | re.DOTALL)


def clean_security_text(raw_text: str) -> str:
    """Clean markup noise while strictly preserving CVEs, hashes, domains, and IDs.

    Deliberately avoids aggressive stemming or stripping hyphens/dots/slashes, because
    cybersecurity strings like `CVE-2021-44228`, `T1498.001`, `CWE-89`, and `log4j`
    lose exact meaning under naive NLP preprocessing.
    """
    if not raw_text:
        return ""
    text = html.unescape(str(raw_text))
    text = _CODE_FENCE_RE.sub(r" \1 ", text)
    text = _MARKDOWN_LINK_RE.sub(r"\1", text)
    text = _CITATION_TAG_RE.sub(" ", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()
