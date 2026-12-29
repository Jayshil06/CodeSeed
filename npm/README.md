# 🍃 CodeSeed

A small coding assistant for your terminal. It writes short Python code, with experimental support for JavaScript, TypeScript, Java, C, C++, C#, Go, Rust, PHP and shell, and it runs on your own computer. No account, API key or cloud service needed.

```sh
npm install -g codeseed-cli
codeseed
```

The npm package named `codeseed` is a different tool; CodeSeed's is `codeseed-cli`.

This package is a launcher for the Python package [codeseed](https://pypi.org/project/codeseed/). You need [Python](https://www.python.org/downloads/) 3.10 or newer. The first run installs CodeSeed and PyTorch into `~/.codeseed`, which takes a few minutes, then asks before it downloads the model and its reference pack from Hugging Face (up to 380 MB). After that, CodeSeed works offline.

If Python is installed somewhere unusual, set `CODESEED_PYTHON` to its path.

See the [project page](https://github.com/Jayshil06/CodeSeed) for commands and help.
