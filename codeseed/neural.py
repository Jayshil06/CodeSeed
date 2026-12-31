"""Native causal language-model inference. The raw path uses only tokens, weights and input."""

import ast
import hashlib
import io
import math
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from tokenizers import Tokenizer

from . import assets
from .assets import asset
from .safety import REFUSAL
from .transformer import BOS, EOS, SEP, Transformer

# At most 4 threads, leaving a core free so the computer stays responsive. Read once, before any engine sets it.
THREADS = min(4, max(1, torch.get_num_threads() - 1))

# Mean surprisal per generated token, by model: (first, unsure, references). Below the first value a Python
# draft is shown as unverified, and up to the unsure value with a stronger warning. A draft written from
# references is shown below the references value, and up to the unsure value with the warning. Measured on
# MBPP's sanitized prompt, validation and train splits (never the test split), so the score ranks drafts but
# does not prove them correct.
#   CodeSeed 1.1: below 0.12, 5 of 10 drafts passed their tests; from 0.12 to 0.20, 5 of 48; above, 3 of 98.
#   CodeSeed 1.2, the rag3 run, measured on the same 170 tasks with training/kaggle/dev-notebook:
#   below 0.08, 0 of 1 passed; from 0.08 to 0.18, 8 of 53; above, 5 of 116.
#   With references: below 0.12, 5 of 21; from 0.12 to 0.18, 7 of 41; above, 8 of 108.
#   The rag2 run gave nearly the same bands (with references, below 0.12, 5 of 17; 0.12 to 0.18, 6 of 35).
THRESHOLDS = {"codeseed-1.1": (0.12, 0.20, 0.12), "codeseed-1.2": (0.08, 0.18, 0.12)}
DRAFT_NLL, UNSURE_NLL, _ = THRESHOLDS["codeseed-1.1"]


def draft_note(nll, first=DRAFT_NLL):
    if nll < first:
        return "This is an unverified Transformer draft. Check that the function matches your request."
    return "The model wasn't sure about this draft. Test it carefully before you rely on it."


@dataclass(frozen=True)
class Completion:
    text: str
    ended: bool
    nll: float
    tokens: int
    repeated: bool = False


def looped(tokens, copies=4, longest=40):
    """Whether the output ends in back-to-back copies of the same stretch, which a small model can emit forever.

    A short run such as 0, 0, 0 in an array is ordinary code, so a stretch needs more than four distinct tokens.
    Similar lines that only share part of their text, such as several print calls, are not copies.
    """
    for period in range(5, min(longest, len(tokens) // copies) + 1):
        tail = tokens[-period:]
        if len(set(tail)) > 4 and all(
            tokens[-(i + 1) * period : -i * period] == tail for i in range(1, copies)
        ):
            return True
    return False


def names_request(tree, prompt):
    """Whether the draft defines a function whose name the request spells out, such as reverse_string."""
    words = set(re.findall(r"[a-z0-9]+", prompt.lower()))
    for node in getattr(tree, "body", ()):
        parts = re.findall(r"[a-z0-9]+", re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", getattr(node, "name", "")).lower())
        if isinstance(node, ast.FunctionDef) and len(parts) >= 2 and set(parts) <= words:
            return True
    return False


def load_weights(checkpoint=None):
    path = Path(checkpoint) if checkpoint else asset("transformer.pt")
    # A local checkpoint keeps its tokenizer beside it. Published files are fetched one at a time.
    bpe = (path.parent / "bpe.json" if checkpoint else asset("bpe.json")).read_bytes()
    data = torch.load(io.BytesIO(path.read_bytes()), map_location="cpu", weights_only=True)
    if hashlib.sha256(bpe).hexdigest() != data["bpe_hash"]:
        raise ValueError("This tokenizer does not match the model checkpoint.")
    tok = Tokenizer.from_str(bpe.decode("utf8"))
    if tok.get_vocab_size() != data["vocab"]:
        raise ValueError("Vocabulary size mismatch.")
    net = Transformer(data["vocab"], **data.get("config", {}), dropout=0)
    net.load_state_dict(data["weights"])
    return net.eval(), tok


class Neural:
    # The display thresholds of the model this object runs: see THRESHOLDS.
    draft_nll, unsure_nll, ref_nll = THRESHOLDS["codeseed-1.1"]

    def __init__(self, checkpoint=None):
        torch.set_num_threads(THREADS)
        self.net, self.tok = load_weights(checkpoint)
        self._index = None
        if checkpoint is None:  # the selected model's published files
            self.draft_nll, self.unsure_nll, self.ref_nll = THRESHOLDS.get(assets.selected, THRESHOLDS["codeseed-1.1"])

    def prefix(self, prompt):
        ids = self.tok.encode(prompt.strip()).ids
        if not ids or min(ids) < 4:
            raise ValueError("Enter a nonempty request without internal model markers.")
        # Leave room for an answer of at least 100 tokens.
        room = max(self.net.context // 2, self.net.context - 100)
        if len(ids) > room:
            raise ValueError(
                f"This request has {len(ids)} subword tokens. Please isolate a smaller example (up to {room})."
            )
        return [BOS, *ids, SEP]

    @torch.inference_mode()
    def generate(self, prompt, limit=320, temperature=0.0, seed=0):
        """Greedy decoding, or sampling at a temperature with a seed, so a draft can be repeated exactly."""
        ids = self.prefix(prompt)
        generated = []
        losses = []
        cache = None
        ended = False
        repeated = False
        rng = None
        for _ in range(min(limit, self.net.context - len(ids) + 1)):
            logits, cache = self.net.step(torch.tensor([ids]), cache)
            if temperature:
                rng = rng or torch.Generator(device=logits.device).manual_seed(seed)
                token = int(torch.multinomial((logits[0] / temperature).softmax(0), 1, generator=rng))
            else:
                token = int(logits[0].argmax())
            losses.append(-float(logits[0].log_softmax(0)[token]))
            if token < 4:
                ended = token == EOS
                break
            generated.append(token)
            if looped(generated):
                repeated = True
                break
            ids = [token]
        return Completion(
            self.tok.decode(generated),
            ended,
            sum(losses) / len(losses) if losses else math.inf,
            len(generated),
            repeated,
        )

    @staticmethod
    def reference_index():
        from .references import index

        return index()

    def search(self, prompt, count=3):
        if self._index is None:
            self._index = self.reference_index()
        return self._index.search(prompt, count)

    def prefers_code(self, prompt):
        """Check a competing code hypothesis before a specialist takes over."""
        hits = self.search(prompt, 1)
        if not hits:
            return False
        strength, candidate = hits[0]
        # answer.might_be_code() checks the same before loading the model. Keep the two in step.
        if candidate["kind"] not in ("function", "repair") or strength < 0.4:
            return False
        try:
            return self.likelihoods(prompt, [candidate["answer"]])[0] < 0.65
        except ValueError:
            return False

    @torch.inference_mode()
    def likelihoods(self, prompt, alternatives):
        """Teacher-forced average surprisal, with extra weight on the first choices."""
        prefix = self.prefix(prompt)
        sequences = []
        for answer in alternatives:
            ids = self.tok.encode(answer).ids + [EOS]
            sequences.append((prefix + ids)[: self.net.context])
        width = max(map(len, sequences))
        ids = torch.tensor([row + [0] * (width - len(row)) for row in sequences])
        selected = (ids[:, 1:] != 0) & (torch.arange(width - 1)[None, :] >= len(prefix) - 1)
        logits = self.net(ids[:, :-1], selected)
        losses = torch.nn.functional.cross_entropy(logits, ids[:, 1:][selected], reduction="none")
        parts = losses.split(selected.sum(1).tolist())
        return [float(0.5 * p.mean() + 0.5 * p[:8].mean()) for p in parts]

    def with_references(self, prompt, language, refs):
        """A draft generated from the request and its references, or None when it isn't worth showing."""
        from .skills import check_code
        from .tools import context

        text = context(prompt, refs, self.tok)
        # context() leaves out a reference that doesn't fit, so only those in the prompt are cited.
        used = tuple(
            r for r in refs[:2] if (f"Reference: {r.title[:120]}\n" + r.code.partition("\n")[0]) in text
        )
        if not used:
            return None
        generated = self.generate(text)
        answer = generated.text.strip()
        if answer.startswith(REFUSAL):
            return answer, None
        if not (generated.ended and answer and generated.nll < self.unsure_nll):
            return None
        try:
            tree = check_code(answer, language)
        except ValueError:
            return None
        if tree is not None and not tree.body:
            return None
        self.cited = used
        count = f"{len(used)} example{'s' if len(used) > 1 else ''}"
        if generated.nll < self.ref_nll:
            return f"This draft used {count}. Review it before running.", answer
        return f"This draft used {count}, and the model wasn't sure about it. Test it carefully before you rely on it.", answer

    def propose(self, prompt, language="Python", refs=()):
        """Always decode first. Use related evidence to check the generated answer.

        With references, a confident draft generated from them comes first, and self.cited holds the
        references in its prompt. Otherwise the request is answered without them, as below.
        self.interpreted says whether the answer is a stored task's, shown in place of a draft.
        """
        from .references import describe
        from .skills import check_code, parse_python

        self.interpreted = False

        if refs:
            self.cited = ()
            if found := self.with_references(prompt, language, refs):
                return found
        generated = self.generate(prompt)
        answer = generated.text.strip()
        if answer.startswith(REFUSAL):
            # The model's own refusal is an answer, not code to show or save.
            return answer, None
        valid = generated.ended and bool(answer)
        if valid:
            try:
                tree = check_code(answer, language)
                valid = tree is None or bool(tree.body)
            except ValueError:
                valid = False
        if language != "Python":
            # The related examples are all Python, so they cannot check this answer.
            if valid and generated.nll < self.draft_nll:
                return (
                    f"The Transformer generated this {language} draft. Review it before running.",
                    answer,
                )
            return (
                f"I couldn't generate a {language} answer I trust. Try /raw for an unchecked draft, and test it before use.",
                None,
            )
        hits = self.search(prompt, 8)
        if not hits:
            if valid and generated.nll < self.unsure_nll:
                return draft_note(generated.nll, self.draft_nll), answer
            return (
                "I could not connect that request to the Python tasks I know. Can you include an example input and the expected result?",
                None,
            )
        # A stored repair answers only a request about a bug, not "greet a person by name".
        if not re.search(r"\b(?:fix|debug|repair|bugs?|errors?)\b", prompt, re.I):
            hits = [h for h in hits if h[1]["kind"] not in ("fix", "repair")] or hits
        strength, first = hits[0]
        options = [(s, r) for s, r in hits if r["project"] == "CodeSeed" and s >= 0.28]
        if options:
            losses = self.likelihoods(prompt, [r["answer"] for _, r in options])
            # A lexical match proposes a candidate. The actual model scores the
            # code conditioned on this request, even when it was retrieved.
            ranked = [(s - 0.12 * min(nll, 3), s, r, nll) for (s, r), nll in zip(options, losses)]
            _, score, record, nll = max(ranked, key=lambda item: item[0])
            if answer == record["answer"].strip() and valid:
                return (
                    "The Transformer generated this Python draft. Review it before running.",
                    answer,
                )
            # A confident draft of its own beats a retrieved task the model finds far less likely,
            # such as "two sum" for "multiply two numbers".
            if valid and generated.nll < self.draft_nll and generated.nll <= nll / 2:
                return (
                    "This is an unverified Transformer draft. Check that the function matches your request.",
                    answer,
                )
            # The model's own draft of the function the request describes beats a stored answer to a
            # different task, such as reverse_words for "reverse a string".
            if valid and names_request(tree, prompt):
                return (
                    "This is an unverified Transformer draft. Check that the function matches your request.",
                    answer,
                )
            if score >= 0.4 and nll < 1.7:
                # Try the closest wording through the same network. Do not paste
                # the stored answer when the network cannot reproduce it.
                retry = self.generate(record["title"])
                if retry.ended and retry.text.strip() == record["answer"].strip():
                    try:
                        parse_python(retry.text)
                    except ValueError:
                        return (
                            "The model generated a fragment. Check the surrounding code before using it.\n\n"
                            + retry.text,
                            None,
                        )
                    self.interpreted = True
                    return (
                        f"I interpreted your request as “{record['title']}”. Check the generated code against your input.",
                        retry.text,
                    )
        if valid and generated.nll < self.draft_nll and strength >= 0.30:
            return (
                "This is an unverified Transformer draft. Check that the function matches your request.",
                answer,
            )
        if first["project"] != "CodeSeed" and strength >= 0.51:
            return (
                "I found a related project example. It may need other parts of that project.\n\n"
                + describe(first),
                None,
            )
        if valid and generated.nll < self.unsure_nll:
            return draft_note(generated.nll, self.draft_nll), answer
        return "I could not verify a complete answer. A related topic is “" + first[
            "title"
        ] + "”. Can you share a small input and your expected output?", None
