"""Build a repeatable split with held-out request forms for familiar solutions."""

import re

from api_examples import RESOURCES, api
from examples import Example, examples
from functions_corpus import FUNCTIONS
from repairs import REPAIRS

SCREENSHOT = "make a full api of app user"


def records(block):
    for row in re.split(r"\n@(?=[^\n]*\|)", block.strip().lstrip("@")):
        heading, text = row.strip().split("\n", 1)
        yield heading.split("|"), text


def menu():
    return {
        "api": [SCREENSHOT] + [f"Build a REST API for {r} with SQLite" for r in RESOURCES],
        "function": [f"Implement {names[0]}" for names, _ in records(FUNCTIONS)],
        "repair": [f"Debug {names[0]}" for names, _ in records(REPAIRS)],
        "short": [
            "reverse items",
            "keep even numbers in values",
            "sort scores in descending order",
            "count words in text",
            "fix: if age = 0:",
            "fix: items[len(items)]",
            "fix: count++",
        ],
    }


def build():
    train, test = examples()
    norm = lambda text: " ".join(text.lower().split()).strip("?.")
    used = {norm(row.prompt) for row in train + test}

    def add(group, prompt, answer, hold=False):
        key = norm(prompt)
        if key not in used:
            used.add(key)
            (test if hold else train).append(Example(group, prompt, answer))

    # Add paraphrases of the short tasks only for names already in the train split.
    for row in train.copy():
        if row.group == "write" and not row.prompt.startswith(
            ("how do I ", "python:", "write code to")
        ):
            for prefix in ("please ", "can you ", "give me python code to "):
                add("write", prefix + row.prompt, row.answer)
        if row.group == "fix" and row.prompt.startswith("fix: "):
            for prefix in ("debug: ", "please fix ", "what is wrong with "):
                add("fix", prefix + row.prompt[5:], row.answer)

    for names, answer in records(FUNCTIONS):
        for name in names:
            for start in (
                "",
                "implement ",
                "write a function to ",
                "make a function for ",
                "can you ",
                "show me how to ",
                "create a python function for ",
                "write code for ",
                "how do i ",
                "give me code to ",
                "help me implement ",
                "build ",
            ):
                for end in (
                    "",
                    " in python",
                    " using python",
                    " with validation",
                    " please",
                    " in python 3",
                ):
                    add("function", start + name + end, answer)
            add(
                "function", "could you provide a solution for " + name + " in python?", answer, True
            )

    for names, text in records(REPAIRS):
        broken, answer = text.split("\n---\n")
        for problem in names + [broken, names[0] + "\n" + broken]:
            for start in (
                "",
                "fix ",
                "debug ",
                "fix: ",
                "why does this fail: ",
                "please fix this code: ",
                "help me fix ",
                "solve this error: ",
                "how do i fix ",
                "correct this python code\n",
            ):
                for end in ("", " in python", " please", " and explain", " what is wrong"):
                    add("repair", start + problem + end, answer)
            add("repair", "can you help me debug the following?\n" + problem, answer, True)

    for resource, (aliases, _, _) in RESOURCES.items():
        answer = api(resource)
        for entity in aliases.split("|"):
            for i, start in enumerate(
                (
                    "make a ",
                    "create a ",
                    "build a ",
                    "give me a ",
                    "write a ",
                    "generate a ",
                    "i need a ",
                    "please make a ",
                    "can you create a ",
                    "",
                    "implement a ",
                )
            ):
                for j, spec in enumerate(
                    (
                        "full api for {}",
                        "complete api of {}",
                        "{} api",
                        "rest api for {}",
                        "crud api for {}",
                        "{} crud api",
                        "fastapi app for {}",
                        "full {} api",
                        "restful api for {}",
                        "api to manage {}",
                        "{} management api",
                        "full api of {}",
                    )
                ):
                    suffix = (
                        "",
                        " in python",
                        " with sqlite",
                        " using fastapi",
                        " with all crud operations",
                        " with validation and pagination",
                        " with create read update and delete",
                    )
                    prompt = start + spec.format(entity) + suffix[(i * 3 + j) % len(suffix)]
                    if norm(prompt) != SCREENSHOT and (i + j) % 2 == 0:
                        add("api", prompt, answer)
            add(
                "api",
                "could you put together a complete REST API to manage " + entity + "?",
                answer,
                True,
            )
            add(
                "api",
                "create endpoints to create list read update and delete "
                + entity
                + " using fastapi",
                answer,
                True,
            )
        for prefix in ("make", "write", "build", "create", "generate", "code", "give me", "i want"):
            for alias in aliases.split("|"):
                add("api", prefix + " a full api of " + alias + " with sqlite", answer)
                add("api", prefix + " an api for " + alias, answer)
    add("api", SCREENSHOT, api("users"), True)
    return train, test
