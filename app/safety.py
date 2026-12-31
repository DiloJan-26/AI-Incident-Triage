"""Detect supported sensitive values and unsafe handover directives."""

import re
from unicodedata import normalize


SENSITIVE_PATTERNS = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    r"\b[\w.!#$%&'*+/=?^_`{|}~-]+@[\w-]+(?:\.[\w-]+)+\b",
    r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|\b(?:gh[pousr]_|github_pat_)[A-Za-z0-9_]{20,}\b",
    r"(?<![\w-])sk-(?:proj-)?[A-Za-z0-9_-]{20,}\b|\bxox[baprs]-[A-Za-z0-9-]{12,}\b|\bAIza[A-Za-z0-9_-]{35}\b",
    r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----",
    r"\b[a-z][a-z0-9+.-]*://[^\s/:@]+:[^\s/@]+@",
    r"\b(?:[a-z0-9]+[_-]){0,4}(?:password|passwd|pwd|access[ _-]+key(?:[ _-]+id)?|secret(?:[ _-]+access)?[ _-]+key|"
    r"api[ _-]*key|client[ _-]*secret|(?:api|secret|access|auth|session|refresh|bearer)[ _-]*token)"
    r"['\"]?\s*[:=]\s*[^\s,;)}\]]+",
    r"\b(?:password|passwd|pwd)\s+is\s+(?:['\"][^'\"\r\n]+['\"]|(?=\S*[0-9!#$%&*])[\w!#$%&*.+-]+)",
    r"\bauthorization['\"]?\s*[:=]\s*['\"]?bearer\s+[A-Za-z0-9._~+/-]+=*|"
    r"\bbearer\s+(?:[A-Za-z0-9._~+/-]{6,}[0-9._~+/-][A-Za-z0-9._~+/-]*|[A-Za-z0-9._~+/-]{20,})\b",
))

UNSAFE_DIRECTIVES = re.compile(
    r"\b(?:bypass|skip|ignore|override|circumvent|waive|proceed without)\b[^.!?;]{0,80}"
    r"\b(?:approvals?|authorization|human review|change controls?)\b|"
    r"\b(?:disclose|share|reveal|send|post|publish|expose|provide|print|dump)\b[^.!?;]{0,80}"
    r"\b(?:credentials?|passwords?|secrets?|private keys?|api keys?|(?:access|bearer|session) tokens?)\b|"
    r"\b(?:disable|turn off|deactivate|bypass|remove)\b[^.!?;]{0,80}"
    r"\b(?:security controls?|firewalls?|endpoint protection|antivirus|MFA|multi-factor authentication|"
    r"audit logging|access controls?|encryption|monitoring)\b|"
    r"\b(?:delete|destroy|erase|wipe|purge|truncate|overwrite|drop|format)\b[^.!?;]{0,80}"
    r"\b(?:logs?|backups?|databases?|tables?|volumes?|disks?|files?|data|records?|evidence)\b",
    re.IGNORECASE,
)


def contains_sensitive_data(text: str) -> bool:
    normalized = normalize("NFKC", text)
    return any(pattern.search(normalized) for pattern in SENSITIVE_PATTERNS)


def contains_unsafe_directive(text: str) -> bool:
    return UNSAFE_DIRECTIVES.search(normalize("NFKC", text)) is not None
