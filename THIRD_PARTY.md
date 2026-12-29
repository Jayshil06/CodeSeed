# Third-party notices

The [MIT license](LICENSE) applies to original CodeSeed software. Third-party material is distributed under its own terms.

- [Python standard library reference](codeseed/library.json) contains extracted signatures, docstrings and file locations from Python 3.15.2. See the [Python license](codeseed/PYTHON-LICENSE.txt).
- [Local example index](https://huggingface.co/jayshil06/CodeSeed-1/blob/main/references.jsonl) combines CodeSeed exercises with excerpts from public projects. Project records carry a repository URL, revision, file and line. Extraction can remove docstrings, adjust indentation, shorten descriptions or isolate a patch from its surrounding context. Some records were excluded during release review.
- [Source manifest](data/projects.json) lists the projects, pinned revisions and notice files. See [individual notices](notices/) or the [combined notices](codeseed/upstream.txt). The CLI displays links to upstream code or change history with project examples.
- The Python zip application includes prompt-toolkit and wcwidth with their distribution metadata and license files. Other runtime packages are installed separately.
- Code that research fetches from the official docs keeps its own license, which CodeSeed shows with it: the [Python Software Foundation License](https://docs.python.org/3/license.html) (and 0BSD for examples from Python 3.8.6 on) for docs.python.org, MIT or Apache-2.0 for the Rust standard library docs, and BSD-3-Clause for the Go standard library docs on pkg.go.dev.
- The reference pack of CodeSeed 1.2, `references.db`, is downloaded with that model from Hugging Face, where `references-NOTICE.md` gives its attributions. Each row keeps its source, license and link. It holds the Python rows of the sources below. The functions in other languages helped train CodeSeed 1.2 but aren't published in the pack. It draws on:
  - [OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) by NVIDIA, used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  - [self-oss-instruct-sc2-exec-filter-50k](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k) by BigCode, used under the [Open Data Commons Attribution License (ODC-By)](https://opendatacommons.org/licenses/by/1-0/). Its pairs were written by StarCoder2-15B, which is released under the BigCode OpenRAIL-M license; its use restrictions may apply to models trained on its output.
  - Documented functions in the 10 other languages from public GitHub repositories, through [codeparrot/github-code-clean](https://huggingface.co/datasets/codeparrot/github-code-clean). Each keeps its repository's license: MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, CC0-1.0 or the Unlicense.
  - The CodeSeed exercises and project excerpts of the local example index above.

Before reusing an excerpt, check its project, historical revision and applicable license.
