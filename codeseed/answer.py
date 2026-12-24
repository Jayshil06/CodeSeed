"""Choose what answers a request: the API builder, the docs, small talk or the Transformer."""

import re

from .features import words
from .language import Language
from .program import Program
from .reference import reference
from .skills import check_safety, check_support, named, validate

# A question about languages, such as "what is the difference between java and python", is not a request for code.
_QUESTION = re.compile(r"\s*(?:what(?:'s| is| are)|why|compare)\b|.*\bdifference between\b", re.I)


def resolve_api(session, prompt, result):
    """Use an independent Transformer prediction for ambiguous resource tags."""
    labels = [(w, p) for w, t, p in result.labels if t == "resource" and p > 0.45]
    if len(labels) == 1:
        return result
    # The older model can hallucinate a familiar entity. Require explicit
    # evidence for its proposal in the original request before accepting it.
    try:
        prediction = session.decoder().generate(prompt)
    except ValueError:
        return None
    match = re.search(r'^RESOURCE = "([a-z_]+)"$', prediction, re.M)
    if not match:
        return None
    name = match[1]
    tokens = words(prompt)
    aliases = session.language.cfg["aliases"].get(name, [])
    if not any(alias in tokens for alias in aliases):
        return None
    revised = session.language.predict("build an API for " + name)
    if revised.intent != "api" or not any(
        w == name and t == "resource" for w, t, _ in revised.labels
    ):
        return None
    revised.labels.extend(entry for entry in result.labels if entry[1] != "resource")
    return revised


def respond(session, prompt, lang=None):
    check_safety(prompt)
    lang = lang or (None if _QUESTION.match(prompt) else named(prompt)) or "Python"
    if lang != "Python":
        # The intent model and API templates are Python only.
        session.program = None
        session.pending_api = False
        return session.neural().propose(prompt, lang)
    if session.language is None:
        session.language = Language()
    if session.pending_api:
        session.pending_api = False
        if len(prompt.split()) <= 3:
            prompt = "build an API for " + prompt
    result = session.language.predict(prompt, sample=session.interactive)
    if result.intent in (
        "pipeline",
        "docs",
        "talk",
    ) and session.neural().prefers_code(prompt):
        session.program = None
        return session.neural().propose(prompt)
    if result.intent == "talk":
        if result.text and not result.text.startswith(("#", "def ", "@")):
            return result.text, None
    if result.intent == "docs":
        return reference(prompt), None
    if result.intent == "missing":
        session.pending_api = True
        return "What type of record should the API store? You can include the fields too.", None
    if result.intent in ("add", "remove") and session.program:
        changed = session.program.change(result)
        note, code = changed.render()
        session.program = changed
        return note + " This is a revised draft. Existing databases may need a migration.", code
    if result.intent in ("add", "remove"):
        return "Which API should I edit? Describe the API and its fields first.", None
    if result.intent == "api":
        check_support(words(prompt))
        if len(prompt.split()) > 48:
            raise ValueError("Please limit the API description to 48 words.")
        result = resolve_api(session, prompt, result)
        if result is None:
            session.pending_api = True
            return "Which record type do you want to manage?", None
        program = Program.from_result(result, session.language.cfg)
        note, code = program.render()
        session.program = program
        return note, code
    session.program = None
    if result.intent == "pipeline":
        if (
            not result.text.startswith("def process(values):")
            or "    return " not in result.text
        ):
            raise ValueError(
                "I couldn’t complete that calculation. Please describe the steps separately."
            )
        validate("answer.py", result.text)
        return (
            "Here’s a function that takes a sequence of numbers. Check the order of operations against your requirements.",
            result.text,
        )
    return session.neural().propose(prompt)
