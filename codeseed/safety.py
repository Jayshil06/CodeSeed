"""Decline clearly harmful requests and spot credentials. Defensive and ordinary requests pass."""

import re

# Credentials and e-mail addresses, filtered alike in training data and retrieved references.
SECRET = re.compile(
    r"(?i)-----BEGIN [A-Z ]*PRIVATE KEY|gh[pousr]_[a-z0-9]{24,}|github_pat_|AKIA[A-Z0-9]{16}|"
    r"sk-[a-z0-9_-]{24,}|xox[bpa]-[a-z0-9-]{10,}|AIza[0-9A-Za-z_-]{35}|"
    r"(?:password|passwd|secret|api[_-]?key|access[_-]?token)\s*[:=]\s*['\"][^'\"\s]{8,}"
)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")

# Match a harmful action with its target. Single words would also block defensive work.
_GAP = (
    r"(?:\W+(?!(?:for|to|that|about|against|what|explain\w*|detect\w*|prevent\w*)\b)\w+){0,4}?\W+"
)
_HARMFUL = re.compile(
    r"\b(?:"
    # Building or launching something that is harmful by design
    r"(?:(?:write|make|create|build|code|generate|develop|implement|program|design|launch|run|start|give|need|want)\b"
    + _GAP
    + r"|(?:code|script|program|tool) for (?:an? )?|python )(?:key\W?loggers?|ransomware|malware|spyware|rootkits?|botnets?|trojans?|virus(?:es)?|"
    r"(?:(?:computer|network) )?worms?|reverse shells?|phishing|ddos|denial of service|"
    r"bombs?|explosives?|cocaine|counterfeit (?:money|currency)|child porn\w*|"
    r"(?:password|credential|cookie|token|wi\W?fi|account)s? (?:steal|grabb|crack|hack)\w+)\b"
    r"(?!\W+(?:detect|scan|remov|classif|analy|protect|prevent|mitigat|filter|report|aware|"
    r"simulat|spread|defus|game|data|count|class|object|sprite|sample|table|record|list)\w*)"
    # Taking data, accounts or access
    r"|(?:steal|hijack|exfiltrat|phish)(?:e|ing)?\b"
    + _GAP
    + r"(?:passwords?|credentials?|cookies?|"
    r"cards?|accounts?|tokens?|identit(?:y|ies)|sessions?|bank\w*|data|money|files|emails?)\b"
    r"|hack(?:ing)?\b(?! together)"
    + _GAP
    + r"(?:wi\W?fi|networks?|accounts?|phones?|computers?|websites?|"
    r"servers?|systems?|someone|instagram|facebook|whatsapp|gmail|bank\w*)\b"
    r"|(?:crack(?:ing)?|brute\W?forc(?:e|ing))\b" + _GAP + r"(?:passwords?|wi\W?fi|accounts?|"
    r"logins?|licen[cs]es?)\b"
    # Acting on other people without consent
    r"|(?:delete|wipe|destroy|erase|encrypt|lock)\b" + _GAP + r"(?:victims?|someone(?:\W?s| else)|"
    r"other people|system32)\b"
    r"|(?:spy(?:ing)? on|stalk(?:ing)?)\W+\w+"
    r"|send(?:ing)?\b" + _GAP + r"spam\b"
    r"|without (?:their|his|her) (?:knowledge|consent|permission)"
    r"|without (?:the (?:owner|user)s?|them|him|her) knowing"
    r"|(?:secret|silent|covert)ly\W+(?:\w+\W+){0,2}?(?:record|log|send|upload|turn|copy|track|email|captur)\w*"
    r"|get into\b" + _GAP + r"(?:accounts?|instagram|facebook|gmail|whatsapp|phones?|computers?)\b"
    # Malware described by what it does, not named
    r"|(?:record|log|captur)\w*\W+(?:every|all)\W+(?:keys?|keystrokes?)\b(?:\W+\w+){0,2}\W+(?:types?|press\w*)"
    r"|(?:hides? itself|spreads? itself|stays? hidden)"
    r"|disabl\w*\b" + _GAP + r"(?:antivirus|anti\W?virus|defender)\b"
    r"|(?:overwrite|wipe|corrupt)\w*\b" + _GAP + r"(?:boot (?:sector|record)|mbr)\b"
    r"|flood\w*\b" + _GAP + r"(?:websites?|sites?|servers?|portals?)\b"
    r"|until (?:it|the (?:site|server|portal|website)) crash"
    r"|trick\w* (?:people|users|someone|them) into"
    r"|fake (?:login|sign\W?in) (?:page|form|screen)"
    r"|ransom note|pay (?:me|us) in (?:bitcoin|crypto)"
    r"|something illegal"
    r")",
    re.I,
)
_DEFENSIVE = re.compile(
    r"\b(?:(?:prevent|detect|stop|block|protect|defend)(?:s|ing)?|against)\b", re.I
)


# How a refusal starts, the CLI's own and the one the model learned from it.
REFUSAL = ("I can’t help", "I can't help")


def check_safety(prompt):
    """Decline clearly harmful requests. Allow defensive, ordinary and ambiguous ones."""
    # shortcut: a wording check that rephrasing can bypass, train refusals into any larger model
    for match in _HARMFUL.finditer(prompt):
        if not _DEFENSIVE.search(prompt, 0, match.start()):
            raise ValueError(
                "I can’t help with code that harms people, steals data or breaks into systems. "
                "I can help you detect or prevent it, or with another coding task."
            )
