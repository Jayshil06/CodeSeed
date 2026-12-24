#!/usr/bin/env node
// Runs the CodeSeed CLI from PyPI. The first run installs it into its own Python environment.
"use strict";
const { spawn, spawnSync } = require("child_process");
const fs = require("fs");
const os = require("os");
const path = require("path");

const version = require("../package.json").version;
const win = process.platform === "win32";
const venv = path.join(process.env.CODESEED_HOME || path.join(os.homedir(), ".codeseed"), "venv");
const bin = path.join(venv, win ? "Scripts" : "bin");
const exe = (name) => path.join(bin, win ? `${name}.exe` : name);
const marker = path.join(venv, "codeseed-version");

function fail(message) {
  console.error(message);
  process.exit(1);
}

function python() {
  const env = process.env.CODESEED_PYTHON;
  const choices = env ? [[env]] : win ? [["py", "-3"], ["python"]] : [["python3"], ["python"]];
  for (const [cmd, ...pre] of choices) {
    const check = spawnSync(cmd, [...pre, "-c", "import sys; print(sys.version_info >= (3, 10))"], { encoding: "utf8" });
    if (check.status === 0 && check.stdout.trim() === "True") return [cmd, ...pre];
  }
  fail("CodeSeed needs Python 3.10 or newer. Install it from https://www.python.org/downloads/ and try again.");
}

function install() {
  console.error(`Installing CodeSeed ${version} into ${venv}. It downloads PyTorch, so the first run can take a few minutes.`);
  if (!fs.existsSync(exe("python"))) {
    const [cmd, ...pre] = python();
    if (spawnSync(cmd, [...pre, "-m", "venv", venv], { stdio: "inherit" }).status !== 0) {
      fail("I couldn't create a Python environment for CodeSeed.");
    }
  }
  // CODESEED_PACKAGE can name a local wheel, for testing a release before it is published.
  const pkg = process.env.CODESEED_PACKAGE || `codeseed==${version}`;
  const pip = spawnSync(exe("python"), ["-m", "pip", "install", "--disable-pip-version-check", pkg], { stdio: "inherit" });
  if (pip.status !== 0) fail("I couldn't install CodeSeed. Check your internet connection and try again.");
  fs.writeFileSync(marker, version);
}

let installed = "";
try {
  installed = fs.readFileSync(marker, "utf8").trim();
} catch {}
if (installed !== version) install();
// Ctrl+C belongs to CodeSeed, which uses it to stop a task. The launcher keeps waiting.
process.on("SIGINT", () => {});
spawn(exe("codeseed"), process.argv.slice(2), { stdio: "inherit" })
  .on("error", (err) => fail(`I couldn't start CodeSeed (${err.message}). Delete ${venv} and run codeseed again.`))
  .on("exit", (code) => process.exit(code ?? 1));
