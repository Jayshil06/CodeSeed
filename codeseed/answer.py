"""Choose what answers a request: the API builder, the docs, small talk or the Transformer."""

import re

from . import assets, research
from .features import words
from .language import Language
from .program import Program
from .reference import match, reference
from .safety import REFUSAL
from .skills import check_safety, check_support, named, validate

# A request for a function, class or script, one that names a function, or one with tests to pass is for code.
# The intent model's docs, API and pipeline templates answer other tasks, so these requests skip it.
_CODE_REQUEST = re.compile(
    r"\b(?:write|implement|create|define|code|make|give me)\b.{0,40}?\b(?:functions?|methods?|class(?:es)?|programs?|scripts?)\b"
    r"|\bdef \w+\(|`\w+\(|\bfunction `\w+|your code should pass",
    re.I | re.S,
)
# The API templates build a CRUD web app, so a request that names none of these wants other code, such as
# "validate a credit card number with the Luhn algorithm".
_API_WORDS = re.compile(
    r"\b(?:apis?|crud|endpoints?|rest(?:ful)?|fastapi|backend|database|sqlite|records?)\b", re.I
)
# With several matching objects, the docs answer only a question about one, such as "how do I use json.dumps".
_DOCS_QUESTION = re.compile(
    r"\s*(?:explain|describe|what(?:'s| is| are| does| do)|how (?:does|do|to)|docs?\b|documentation|help (?:on|with))\b",
    re.I,
)
# A reply that starts like an example, as the answer asked: "input [1, 2] output 3", "123 -> 6".
_EXAMPLE = re.compile(
    r"\s*(?:input|output|example|for example|for instance|e\.g\.|expected|returns?)\b|[^\n]*?(?:->|=>|==|→)",
    re.I,
)
# The notes that ask for an example input and output.
_ASKS_EXAMPLE = ("expected output?", "expected result?")
# A question about languages, such as "what is the difference between java and python", is not a request for code.
_QUESTION = re.compile(r"\s*(?:what(?:'s| is| are)|why|compare)\b|.*\bdifference between\b", re.I)
# The least coverage for a local example to enter the prompt. Tune it on development splits only.
TAU = 0.5
# The least coverage for a solution from the pack to be shown when the model has no answer it trusts, or
# None for never. Off: on MBPP's development splits the pack's closest tested solution passed only 7 of 30
# tasks at 0.8 and 12 of 138 at 0.5, short of the 60% the fallback needs, since a similar task's solution
# rarely solves the request.
TAU_SHOW = None
# Pack sources whose answers passed tests: OpenCodeInstruct keeps rows that passed all their unit
# tests, and self-oss-instruct kept answers that passed the tests generated with them.
TESTED = ("OpenCodeInstruct ", "self-oss-instruct ")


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


def wants_code(prompt):
    return bool(_CODE_REQUEST.search(prompt))


def might_be_code(prompt):
    """Whether the example index holds a function close enough to ask the Transformer about.

    Neural.prefers_code() needs such a match too, and this check needs no PyTorch, so docs and chat
    answers don't wait seconds for the model to load.
    """
    from .references import index

    hits = index().search(prompt, 1)
    return bool(hits) and hits[0][1]["kind"] in ("function", "repair") and hits[0][0] >= 0.4


def references(prompt, lang):
    """Up to 2 local examples that cover the request well, for a model trained to use references."""
    if assets.selected not in assets.REFERENCE_MODELS:
        return []
    from . import tools

    return [r for r in tools.examples(prompt, lang) if r.score >= TAU][:2]


def tested(prompt, lang):
    """The pack's tested solution to the task most like the request, or None. Never downloads."""
    from . import tools

    if TAU_SHOW is None or lang != "Python" or tools.pack_path() is None:
        return None
    found = [r for r in tools.examples(prompt, lang) if r.source.startswith(TESTED) and r.score >= TAU_SHOW]
    return max(found, key=lambda r: r.score, default=None)


def draft(session, prompt, lang="Python", docs=()):
    """The Transformer's answer, from references when the selected model was trained to use them.

    docs holds examples that research found in the official docs. When the model has no answer it
    trusts, a tested solution to a similar task from the pack is shown.
    """
    refs = list(docs) + references(prompt, lang)
    neural = session.neural()
    note, code = neural.propose(prompt, lang, refs) if refs else neural.propose(prompt, lang)
    session.sources = list(neural.cited) if refs else []
    if code is None and not note.startswith(REFUSAL) and (found := tested(prompt, lang)):
        session.sources = [found]
        session.unanswered = ""
        dataset = found.source.split()[0]
        return (
            f"I couldn't write an answer I trust, so here is a solution to a similar task from {dataset},"
            f" “{found.title}”, which passed its tests there. Check that it does what you asked.",
            # The attribution its license asks for travels with the code when it is saved.
            f"# From {found.source} ({found.license}): {found.url}\n{found.code}",
        )
    # The note may ask for an example input and output. The next message can add one to this request.
    session.unanswered = prompt if code is None and note.endswith(_ASKS_EXAMPLE) else ""
    # Research may find an example in the official docs, for a model that can read one.
    # A stored task shown in place of a draft answers a related request, so research may do better.
    unsure = code is None or getattr(neural, "interpreted", False)
    researchable = assets.selected in assets.REFERENCE_MODELS and lang in research.PAGES and not docs
    if unsure and researchable and not note.startswith(REFUSAL):
        session.unsure = prompt, lang
    return note, code


def respond(session, prompt, lang=None):
    check_safety(prompt)
    session.sources = []
    earlier, session.unanswered = session.unanswered, ""
    if earlier and _EXAMPLE.match(prompt) and not (wants_code(prompt) or _DOCS_QUESTION.match(prompt)):
        prompt = f"{earlier}\nExample: {prompt.strip()}"
        check_safety(prompt)  # each part passed alone, but together they can ask for more
        lang = None  # the earlier request names the language, or a file name added it to the reply
    lang = lang or (None if _QUESTION.match(prompt) else named(prompt)) or "Python"
    if lang != "Python":
        # The intent model and API templates are Python only.
        session.program = None
        session.pending_api = False
        return draft(session, prompt, lang)
    if wants_code(prompt):
        session.program = None
        session.pending_api = False
        return draft(session, prompt)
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
    ) and might_be_code(prompt) and session.neural().prefers_code(prompt):
        session.program = None
        return draft(session, prompt)
    if result.intent in ("api", "missing") and not _API_WORDS.search(prompt):
        session.program = None
        return draft(session, prompt)
    if result.intent == "talk":
        if result.text and not result.text.startswith(("#", "def ", "@")):
            return result.text, None
    if result.intent == "docs":
        # Docs answer a request that names a Python object, or a short question about one.
        names = match(prompt)
        if len(names) == 1 or (names and _DOCS_QUESTION.match(prompt)):
            return reference(prompt), None
        session.program = None
        return draft(session, prompt)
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
    return draft(session, prompt)
