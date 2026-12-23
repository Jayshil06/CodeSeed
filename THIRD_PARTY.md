# Third-party notices

The [MIT license](LICENSE) applies to original CodeSeed software. Third-party material is distributed under its own terms.

- [Python standard library reference](codeseed/library.json) contains extracted signatures, docstrings and file locations from Python 3.15.2. See the [Python license](codeseed/PYTHON-LICENSE.txt).
- [Local example index](https://huggingface.co/jayshil06/CodeSeed-1/blob/main/references.jsonl) combines CodeSeed exercises with excerpts from public projects. Project records carry a repository URL, revision, file and line. Extraction can remove docstrings, adjust indentation, shorten descriptions or isolate a patch from its surrounding context. Some records were excluded during release review.
- [Source manifest](data/projects.json) lists the projects, pinned revisions and notice files. See [individual notices](notices/) or the [combined notices](codeseed/upstream.txt). The CLI displays links to upstream code or change history with project examples.
- The Python zip application includes prompt-toolkit and wcwidth with their distribution metadata and license files. Other runtime packages are installed separately.

Before reusing an excerpt, check its project, historical revision and applicable license.
