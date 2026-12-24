"""Decline requests for clearly harmful code. Defensive and ordinary requests pass."""

import re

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
    r"(?:computer|network) worms?|reverse shells?|phishing|ddos|denial of service|"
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
    r"|something illegal"
    r")",
    re.I,
)
_DEFENSIVE = re.compile(
    r"\b(?:(?:prevent|detect|stop|block|protect|defend)(?:s|ing)?|against)\b", re.I
)


def check_safety(prompt):
    """Decline clearly harmful requests. Allow defensive, ordinary and ambiguous ones."""
    # shortcut: a wording check that rephrasing can bypass, train refusals into any larger model
    for match in _HARMFUL.finditer(prompt):
        if not _DEFENSIVE.search(prompt, 0, match.start()):
            raise ValueError(
                "I can’t help with code that harms people, steals data or breaks into systems. "
                "I can help you detect or prevent it, or with another coding task."
            )
