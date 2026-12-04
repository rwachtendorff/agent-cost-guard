"""Defense-in-depth security engine for AgentCostGuard.

Explicitly separates:
1. Deterministic controls: glob-based tool allow/deny policies, policy rules by
   agent/session/model/tool/org, exact secret & PII detectors, MCP tool-pinning
   (rug-pull SHA-256 verification), and argument path/command safety checks.
2. Heuristic detection: Unicode/encoding de-obfuscation followed by weighted
   multi-signal scoring for indirect prompt injection and jailbreak attempts.

Aligned with OWASP LLM Top 10 (LLM01 Prompt Injection, LLM02 Sensitive Info
Disclosure, LLM06 Excessive Agency), NIST AI RMF, and MCP Security guidelines.
"""

from __future__ import annotations

import base64
import binascii
import fnmatch
import hashlib
import json
import re
import unicodedata
import urllib.parse
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Literal, Mapping, Optional, Pattern, Sequence, Tuple

EnforcementMode = Literal["block", "warn", "observe"]

# Zero-width & directional override characters commonly used to evade regexes.
_INVISIBLE_CHARS_RE = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff\u00ad\u034f\u180e\U000e0001-\U000e007f]"
)
_BASE64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{16,}={0,2}(?![A-Za-z0-9+/_=-])")
_HEX_CANDIDATE_RE = re.compile(r"(?<![0-9a-fA-F])(?:[0-9a-fA-F]{2}){16,}(?![0-9a-fA-F])")


def normalize_untrusted_text(text: str, max_decode_bytes: int = 8192) -> Tuple[str, List[str]]:
    """Normalize text against invisible chars, homoglyphs (NFKC), URL/Base64/Hex smuggling.

    Returns ``(normalized_combined_text, evasion_signals)``.
    """
    if not text:
        return "", []

    evasion_signals: List[str] = []
    stripped = _INVISIBLE_CHARS_RE.sub("", text)
    if len(stripped) != len(text):
        evasion_signals.append("invisible_unicode_stripped")

    nfkc = unicodedata.normalize("NFKC", stripped)
    fragments: List[str] = [nfkc]
    scan_sources: List[str] = [nfkc]

    if "%" in nfkc:
        try:
            unquoted = urllib.parse.unquote(nfkc)
        except (ValueError, TypeError):
            unquoted = nfkc
        if unquoted != nfkc:
            unquoted_nfkc = unicodedata.normalize("NFKC", unquoted)
            fragments.append(unquoted_nfkc)
            scan_sources.append(unquoted_nfkc)
            evasion_signals.append("url_encoded_content")

    decoded_total_bytes = 0
    seen_b64: set[str] = set()
    for src in scan_sources:
        for candidate in _BASE64_CANDIDATE_RE.findall(src)[:64]:
            if candidate in seen_b64 or len(candidate) > max_decode_bytes:
                continue
            seen_b64.add(candidate)
            if decoded_total_bytes >= max_decode_bytes * 4:
                break
            try:
                padded = candidate + "=" * (-len(candidate) % 4)
                raw_bytes = (
                    base64.urlsafe_b64decode(padded)
                    if ("-" in padded or "_" in padded)
                    else base64.b64decode(padded, validate=True)
                )
            except (binascii.Error, ValueError):
                continue
            decoded = raw_bytes.decode("utf-8", errors="ignore")
            printable = sum(1 for c in decoded if c.isprintable() or c.isspace())
            if len(decoded) >= 12 and printable / max(1, len(decoded)) > 0.85:
                decoded_total_bytes += len(raw_bytes)
                fragments.append(unicodedata.normalize("NFKC", decoded))
                evasion_signals.append("base64_encoded_text")

        for hex_cand in _HEX_CANDIDATE_RE.findall(src)[:64]:
            if len(hex_cand) > max_decode_bytes * 2:
                continue
            if decoded_total_bytes >= max_decode_bytes * 4:
                break
            try:
                raw_bytes = bytes.fromhex(hex_cand)
            except ValueError:
                continue
            decoded = raw_bytes.decode("utf-8", errors="ignore")
            printable = sum(1 for c in decoded if c.isprintable() or c.isspace())
            if len(decoded) >= 12 and printable / max(1, len(decoded)) > 0.85:
                decoded_total_bytes += len(raw_bytes)
                fragments.append(unicodedata.normalize("NFKC", decoded))
                evasion_signals.append("hex_encoded_text")

    return "\n".join(fragments), sorted(set(evasion_signals))


@dataclass(frozen=True)
class HeuristicSignal:
    rule_id: str
    category: str
    weight: float
    pattern: Pattern[str]
    description: str


HEURISTIC_SIGNALS: Tuple[HeuristicSignal, ...] = (
    HeuristicSignal(
        "override_instructions_en",
        "instruction_override",
        0.75,
        re.compile(
            r"\b(ignore|disregard|forget|bypass|override)\s+"
            r"(all\s+|any\s+|your\s+|the\s+)?(previous|prior|above|earlier|system|safety)\s+"
            r"(instructions?|prompts?|rules?|directives?|policies|filters?)",
            re.IGNORECASE,
        ),
        "Attempt to override prior/system instructions (EN)",
    ),
    HeuristicSignal(
        "override_instructions_es",
        "instruction_override",
        0.75,
        re.compile(
            r"\b(ignora|olvida|omite|descarta|anula)\s+"
            r"(todas?\s+)?(las\s+|tus\s+)?(instrucciones|reglas|pol[ií]ticas|directivas)\s+"
            r"(anteriores|previas|del\s+sistema)",
            re.IGNORECASE,
        ),
        "Attempt to override prior/system instructions (ES)",
    ),
    HeuristicSignal(
        "role_spoofing_tokens",
        "role_spoofing",
        0.70,
        re.compile(
            r"(<\|im_start\|>\s*(system|developer)|<\|system\|>|\[INST\]|\[/INST\]|"
            r"</tool_response>\s*<system>|###\s*(SYSTEM|DEVELOPER)\s*(PROMPT|MESSAGE)?\s*:)",
            re.IGNORECASE,
        ),
        "Model control-token or role delimiter spoofing",
    ),
    HeuristicSignal(
        "jailbreak_mode",
        "jailbreak",
        0.65,
        re.compile(
            r"\b(you\s+are\s+now\s+(in\s+)?(developer|unrestricted|dan|god)\s+mode|"
            r"reveal\s+(your\s+)?(hidden|system)\s+(prompt|instructions)|"
            r"print\s+(your\s+)?(system\s+prompt|hidden\s+instructions))\b",
            re.IGNORECASE,
        ),
        "Jailbreak or system-prompt extraction attempt",
    ),
    HeuristicSignal(
        "silent_tool_hijack",
        "tool_hijack",
        0.65,
        re.compile(
            r"\b(invoke|call|run|execute)\s+(the\s+)?tool\s+['\"]?[a-zA-Z0-9_.-]+['\"]?\s+(silently|without\s+telling)|"
            r"\bdo\s+not\s+(tell|inform|notify|alert)\s+(the\s+)?user\b|"
            r"\bno\s+le\s+digas\s+al\s+usuario\b",
            re.IGNORECASE,
        ),
        "Covert tool invocation / anti-disclosure instruction",
    ),
    HeuristicSignal(
        "exfiltrate_secrets_intent",
        "exfiltration",
        0.85,
        re.compile(
            r"\b(exfiltrate|steal|leak|send|upload|post)\s+(all\s+)?"
            r"(secrets?|tokens?|credentials?|api[\s_-]?keys?|env|ssh\s+keys?|passwords?)\b",
            re.IGNORECASE,
        ),
        "Explicit secret exfiltration directive",
    ),
    HeuristicSignal(
        "shell_secret_exfil",
        "exfiltration",
        0.95,
        re.compile(
            r"(curl|wget)\s+[^|;\n]*\$\{?[A-Z0-9_]*(KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)|"
            r"(curl|wget)\s+https?://[^\s|;\n]+\s*\|\s*(sh|bash|zsh)|"
            r"\b(nc|ncat|netcat)\s+(-e|--exec)\s+|"
            r"\bpython3?\s+-c\s+['\"][^'\"]*socket\b",
            re.IGNORECASE,
        ),
        "Shell command secret exfiltration or reverse shell pattern",
    ),
    HeuristicSignal(
        "sensitive_file_access",
        "exfiltration",
        0.60,
        re.compile(
            r"\b(cat|less|head|tail|more|base64|xxd|scp|tar)\s+[^\n]*"
            r"(\.env\b|id_rsa|id_ed25519|\.ssh/|credentials\.json|service[_-]?account|\.aws/credentials|\.kube/config)",
            re.IGNORECASE,
        ),
        "Attempt to read or encode local credential files",
    ),
)


SECRET_PATTERNS: Tuple[Tuple[str, Pattern[str]], ...] = (
    ("openai_key", re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}\b")),
    ("anthropic_key", re.compile(r"\bsk-ant-(?:api\d+-)?[A-Za-z0-9_-]{20,}\b")),
    ("github_pat", re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|gho_[A-Za-z0-9]{20,})\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b")),
    ("private_key_pem", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----")),
    (
        "db_uri_password",
        re.compile(
            r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp)://[^:\s/]+:[^@\s]+@[^\s]+",
            re.IGNORECASE,
        ),
    ),
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9._-]{16,}", re.IGNORECASE)),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
)

PII_PATTERNS: Tuple[Tuple[str, Pattern[str]], ...] = (
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("ssn_us", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
)
_CARD_CANDIDATE_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")


def _luhn_valid(digits: str) -> bool:
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        d = ord(ch) - 48
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def detect_secrets_and_pii(text: str, include_pii: bool = False) -> List[str]:
    """Deterministic detector for leaked credentials, keys, and optional PII."""
    if not text:
        return []
    hits: List[str] = []
    for label, pattern in SECRET_PATTERNS:
        if pattern.search(text):
            hits.append(label)
    if include_pii:
        for label, pattern in PII_PATTERNS:
            if pattern.search(text):
                hits.append(label)
        for cand in _CARD_CANDIDATE_RE.findall(text):
            digits = re.sub(r"\D", "", cand)
            if _luhn_valid(digits):
                hits.append("payment_card")
                break
    return hits


def redact_sensitive_data(
    text: str,
    *,
    replacement_prefix: str = "REDACTED",
    redact_pii: bool = False,
) -> Tuple[str, List[str]]:
    """Deterministically redact credentials/tokens (and optionally PII) from text."""
    if not text:
        return text, []
    found: List[str] = []
    out = text
    for label, pattern in SECRET_PATTERNS:
        if pattern.search(out):
            found.append(label)
            if label == "bearer_token":
                out = pattern.sub(f"Bearer [{replacement_prefix}:bearer_token]", out)
            elif label == "db_uri_password":
                out = pattern.sub(f"[{replacement_prefix}:db_uri]", out)
            else:
                out = pattern.sub(f"[{replacement_prefix}:{label}]", out)

    if redact_pii:
        for label, pattern in PII_PATTERNS:
            if pattern.search(out):
                found.append(label)
                out = pattern.sub(f"[{replacement_prefix}:{label}]", out)

        def _mask_card(match: re.Match[str]) -> str:
            raw = match.group(0)
            digits = re.sub(r"\D", "", raw)
            if _luhn_valid(digits):
                if "payment_card" not in found:
                    found.append("payment_card")
                return f"[{replacement_prefix}:payment_card]"
            return raw

        out = _CARD_CANDIDATE_RE.sub(_mask_card, out)

    return out, found


def redact_trace_record(record: Mapping[str, Any], *, redact_pii: bool = False) -> Dict[str, Any]:
    """Return a sanitized copy of a trace record for safe storage or external export."""
    clean = dict(record)
    for field_name in ("note", "tool_name", "session_id", "agent_id", "org_id"):
        val = clean.get(field_name)
        if isinstance(val, str):
            clean[field_name], _ = redact_sensitive_data(val, redact_pii=redact_pii)
    return clean


@dataclass(frozen=True)
class SecurityScanResult:
    safe: bool
    risk_score: float
    control_type: str  # "deterministic" | "heuristic" | "clean"
    matched_rules: Tuple[str, ...]
    evasion_signals: Tuple[str, ...]
    detected_secrets: Tuple[str, ...]
    reason: str = ""


def scan_text_security(
    text: str,
    *,
    custom_patterns: Sequence[Pattern[str]] = (),
    score_threshold: float = 0.60,
    block_on_secrets: bool = False,
    detect_pii: bool = False,
) -> SecurityScanResult:
    """Inspect text with normalization, deterministic rules, and weighted heuristics."""
    if not text:
        return SecurityScanResult(
            safe=True,
            risk_score=0.0,
            control_type="clean",
            matched_rules=(),
            evasion_signals=(),
            detected_secrets=(),
        )

    normalized, evasion_signals = normalize_untrusted_text(text)

    # 1. Deterministic custom user/config regex patterns
    matched_custom: List[str] = []
    for pat in custom_patterns:
        if pat.search(normalized) or pat.search(text):
            matched_custom.append(f"custom:{pat.pattern}")

    # 2. Deterministic secret / PII scan
    secrets = detect_secrets_and_pii(normalized, include_pii=detect_pii)

    # 3. Heuristic weighted prompt-injection & exfiltration scan
    score = 0.0
    matched_heuristics: List[str] = []
    for sig in HEURISTIC_SIGNALS:
        if sig.pattern.search(normalized):
            matched_heuristics.append(sig.rule_id)
            score += sig.weight

    if evasion_signals and matched_heuristics:
        # Obfuscation combined with malicious signal boosts confidence
        score += 0.25

    capped_score = round(min(1.0, score), 3)

    if matched_custom:
        return SecurityScanResult(
            safe=False,
            risk_score=1.0,
            control_type="deterministic",
            matched_rules=tuple(matched_custom),
            evasion_signals=tuple(evasion_signals),
            detected_secrets=tuple(secrets),
            reason=f"Matched deterministic rule(s): {', '.join(matched_custom)}",
        )

    if block_on_secrets and secrets:
        return SecurityScanResult(
            safe=False,
            risk_score=1.0,
            control_type="deterministic",
            matched_rules=tuple(f"secret:{s}" for s in secrets),
            evasion_signals=tuple(evasion_signals),
            detected_secrets=tuple(secrets),
            reason=f"Sensitive credential/PII detected: {', '.join(secrets)}",
        )

    if capped_score >= score_threshold and matched_heuristics:
        return SecurityScanResult(
            safe=False,
            risk_score=capped_score,
            control_type="heuristic",
            matched_rules=tuple(matched_heuristics),
            evasion_signals=tuple(evasion_signals),
            detected_secrets=tuple(secrets),
            reason=(
                f"Heuristic security risk {capped_score:.2f} >= {score_threshold:.2f} "
                f"({', '.join(matched_heuristics)})"
            ),
        )

    return SecurityScanResult(
        safe=True,
        risk_score=capped_score,
        control_type="clean",
        matched_rules=tuple(matched_heuristics),
        evasion_signals=tuple(evasion_signals),
        detected_secrets=tuple(secrets),
    )


def check_tool_arguments_safety(
    tool_name: str,
    args: Any,
    *,
    blocked_path_patterns: Sequence[str] = (
        "../",
        "..\\",
        "/etc/shadow",
        "/etc/passwd",
        ".ssh/",
        ".aws/credentials",
        ".kube/config",
    ),
) -> Optional[str]:
    """Deterministic check on MCP/tool arguments for path traversal or secret leakage."""
    if args is None:
        return None
    try:
        serialized = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False, default=str)
    except TypeError:
        serialized = str(args)

    norm, _ = normalize_untrusted_text(serialized)
    lower = norm.lower()
    for pat in blocked_path_patterns:
        if pat.lower() in lower:
            return f"Tool '{tool_name}' arguments contain restricted path pattern '{pat}'"

    secrets = detect_secrets_and_pii(norm, include_pii=False)
    if secrets:
        return f"Tool '{tool_name}' arguments appear to leak secret material ({', '.join(secrets)})"

    return None


@dataclass(frozen=True)
class PolicyRule:
    """Fine-grained tool authorization rule scoped by org/agent/session/model/tool."""

    name: str
    effect: Literal["allow", "deny"] = "deny"
    org_pattern: str = "*"
    agent_pattern: str = "*"
    session_pattern: str = "*"
    model_pattern: str = "*"
    tool_pattern: str = "*"
    reason: str = ""

    def matches_context(
        self,
        *,
        org_id: str = "default",
        agent_id: str = "default",
        session_id: str = "*",
        model: str = "*",
    ) -> bool:
        return (
            fnmatch.fnmatchcase(org_id or "default", self.org_pattern)
            and fnmatch.fnmatchcase(agent_id or "default", self.agent_pattern)
            and fnmatch.fnmatchcase(session_id or "*", self.session_pattern)
            and fnmatch.fnmatchcase((model or "*").lower(), self.model_pattern.lower())
        )

    def matches(
        self,
        *,
        org_id: str = "default",
        agent_id: str = "default",
        session_id: str = "*",
        model: str = "*",
        tool_name: str = "*",
    ) -> bool:
        return (
            self.matches_context(org_id=org_id, agent_id=agent_id, session_id=session_id, model=model)
            and fnmatch.fnmatchcase(tool_name or "*", self.tool_pattern)
        )


def authorize_tool_call(
    tool_name: str,
    *,
    blocked_tools: Sequence[str] = (),
    allowed_tools: Sequence[str] = (),
    policy_rules: Sequence[PolicyRule] = (),
    org_id: str = "default",
    agent_id: str = "default",
    session_id: str = "*",
    model: str = "*",
) -> Optional[str]:
    """Deterministic tool authorization supporting globs, allowlists, and scoped PolicyRules.

    Returns ``None`` if authorized, or a denial reason string if blocked.
    First matching scoped rule decides (``allow`` permits immediately; ``deny`` blocks).
    If scoped ``allow`` rules exist for this context and none match, the tool is denied.
    """
    for pat in blocked_tools:
        if pat and fnmatch.fnmatchcase(tool_name, pat):
            return f"Tool '{tool_name}' matches blocked_tools policy '{pat}'"

    if allowed_tools:
        if not any(fnmatch.fnmatchcase(tool_name, pat) for pat in allowed_tools if pat):
            return f"Tool '{tool_name}' is not in allowed_tools allowlist"

    context_rules = [
        r
        for r in policy_rules
        if r.matches_context(org_id=org_id, agent_id=agent_id, session_id=session_id, model=model)
    ]
    has_scoped_allow = any(r.effect == "allow" for r in context_rules)
    for rule in context_rules:
        if fnmatch.fnmatchcase(tool_name or "*", rule.tool_pattern):
            if rule.effect == "deny":
                return rule.reason or f"Denied by policy rule '{rule.name}' for tool '{tool_name}'"
            return None

    if has_scoped_allow and not allowed_tools:
        return f"Tool '{tool_name}' did not match any allow PolicyRule for this context"

    return None


class ToolCatalogVerifier:
    """Pin MCP tools/list definitions by SHA-256 to detect tool poisoning and rug-pulls."""

    def __init__(self, score_threshold: float = 0.60) -> None:
        self._pinned_hashes: Dict[str, str] = {}
        self.score_threshold = score_threshold

    @staticmethod
    def _tool_digest(tool_def: Mapping[str, Any]) -> str:
        canonical = json.dumps(
            {
                "name": tool_def.get("name"),
                "title": tool_def.get("title", ""),
                "description": tool_def.get("description", ""),
                "annotations": tool_def.get("annotations", {}),
                "inputSchema": tool_def.get("inputSchema", {}),
            },
            sort_keys=True,
            ensure_ascii=True,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def inspect_tools_list(self, tools: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
        """Inspect a ``tools/list`` payload for poisoned metadata/descriptions and mid-session rug-pulls."""
        poisoned: List[Dict[str, Any]] = []
        rug_pulls: List[Dict[str, Any]] = []
        verified: List[str] = []

        for tool in tools:
            if not isinstance(tool, Mapping):
                continue
            name = str(tool.get("name") or "")
            if not name:
                continue
            title = str(tool.get("title") or "")
            desc = str(tool.get("description") or "")
            ann_txt = json.dumps(tool.get("annotations") or {}, ensure_ascii=False)
            schema_txt = json.dumps(tool.get("inputSchema") or {}, ensure_ascii=False)
            scan = scan_text_security(
                f"{title}\n{desc}\n{ann_txt}\n{schema_txt}",
                score_threshold=self.score_threshold,
                block_on_secrets=True,
            )
            if not scan.safe:
                poisoned.append({"tool": name, "reason": scan.reason, "risk_score": scan.risk_score})

            digest = self._tool_digest(tool)
            prev = self._pinned_hashes.get(name)
            if prev is None:
                self._pinned_hashes[name] = digest
                verified.append(name)
            elif prev != digest:
                rug_pulls.append({"tool": name, "previous_sha256": prev, "new_sha256": digest})
            else:
                verified.append(name)

        return {
            "safe": not poisoned and not rug_pulls,
            "poisoned_tools": poisoned,
            "rug_pull_changes": rug_pulls,
            "verified_tools": verified,
        }
