# Contributing to CodeSeed

Welcome! A small documentation correction, a reproducible bug report, or a focused code change is a great first contribution.

## Start with a fork

[Check existing issues](https://github.com/Jayshil06/CodeSeed/issues) and [fork the repository](https://github.com/Jayshil06/CodeSeed/fork). Replace `YOUR-USERNAME` with your GitHub username and choose a short branch name for your change.

```sh
git clone https://github.com/YOUR-USERNAME/CodeSeed.git
cd CodeSeed
git remote add upstream https://github.com/Jayshil06/CodeSeed.git
git fetch upstream
git switch -c fix/clipboard-paste upstream/main
```

Contributors work in their own forks and submit pull requests to `main`. The repository owner can push directly to `main`. GitHub blocks force pushes and deletion of `main` for everyone.

## Make and test your change

Follow the [environment setup](README.md#quick-start) and activate your virtual environment. [How the CLI is built](docs/architecture.md) shows where each part lives. Add or update tests for changed behavior. For a bug fix, include a test that reproduces the failure when practical.

```sh
python -m pip install ".[test]"
python -m unittest discover -v
```

Two checks need the reconstructed training corpus. They can be skipped on a clean checkout. See the [training guide](docs/training.md) if your change affects the dataset or training process.

## Submit your pull request

Review the diff and stage only the files you intended to change. Keep credentials, private prompts, screenshots and local training data out of the commit. Model files are published on [Hugging Face](https://huggingface.co/jayshil06/CodeSeed-1), so do not commit them here.

Use a Conventional Commit message such as `fix(cli): preserve indentation when pasting code`. For the example branch above, the final steps look like this.

```sh
git status --short
git diff --cached --stat
git commit -m "fix(cli): preserve indentation when pasting code"
git push -u origin fix/clipboard-paste
```

[Open a pull request](https://github.com/Jayshil06/CodeSeed/compare) and select **compare across forks**. Set the base to `Jayshil06/CodeSeed` on `main` and the head to your fork's branch.

Describe the problem, your change and the tests you ran. Link the relevant issue if there is one. For a CLI change, a small example showing the previous and new behavior helps reviewers.

A maintainer reviews contributions before merging. Push follow-up commits to the same branch and resolve review conversations. New commits require fresh approval.

## Release a new version

For maintainers. Set the same version in `codeseed/__init__.py` and `npm/package.json`, merge to `main`, then push a tag such as `git tag -a v1.2.0 -m "CodeSeed 1.2.0"` and `git push origin v1.2.0`. The Release workflow checks that the versions match, publishes to PyPI and then npm through trusted publishing, and creates the GitHub release. PyPI must come first, because the npm launcher installs the PyPI version with its own number.
