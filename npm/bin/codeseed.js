#!/usr/bin/env node
// Runs the CodeSeed CLI from PyPI. The first run installs it into its own Python environment.
"use strict";
const { spawn, spawnSync } = require("child_process");
const fs = require("fs");
const os = require("os");
const path = require("path");

const version = require("../package.json").version;
const win = process.platform === "win32";
const home = process.env.CODESEED_HOME || path.join(os.homedir(), ".codeseed");
const venv = path.join(home, "venv");
const bin = path.join(venv, win ? "Scripts" : "bin");
const exe = (name) => path.join(bin, win ? `${name}.exe` : name);
const marker = path.join(venv, "codeseed-version");
const lock = path.join(home, "install.lock");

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
  if (env) fail(`CODESEED_PYTHON is set to ${env}, but that couldn't be run as Python 3.10 or newer.`);
  fail("CodeSeed needs Python 3.10 or newer. Install it from https://www.python.org/downloads/ and try again.");
}

function pip(...args) {
  return spawnSync(exe("python"), ["-m", "pip", "install", "--disable-pip-version-check", ...args], { stdio: "inherit" }).status;
}

// A venv can exist without pip, after an interrupted setup or on Debian and Ubuntu without python3-venv.
function usable() {
  return fs.existsSync(exe("python")) && spawnSync(exe("python"), ["-m", "pip", "--version"], { stdio: "ignore" }).status === 0;
}

// Two first runs at once would install into the same environment.
function claim() {
  fs.mkdirSync(home, { recursive: true });
  try {
    fs.writeFileSync(lock, String(process.pid), { flag: "wx" });
  } catch {
    const pid = Number(fs.readFileSync(lock, "utf8"));
    let running = false;
    try {
      running = pid > 0 && pid !== process.pid && process.kill(pid, 0);
    } catch {}
    if (running) fail(`Another CodeSeed install is running (process ${pid}). Wait for it to finish, then run codeseed again.`);
    fs.writeFileSync(lock, String(process.pid));
  }
  process.on("exit", () => fs.rmSync(lock, { force: true }));
}

function install() {
  claim();
  console.error(`Installing CodeSeed ${version} into ${venv}. It downloads PyTorch, so the first run can take a few minutes.`);
  if (!usable()) {
    const [cmd, ...pre] = python();
    const made = spawnSync(cmd, [...pre, "-m", "venv", "--clear", venv], { stdio: "inherit" }).status === 0;
    if (!made || !usable()) {
      fail(`I couldn't create a Python environment in ${venv}.` + (win ? "" : " On Debian or Ubuntu, install python3-venv first."));
    }
  }
  // PyPI's PyTorch for Linux bundles several GB of CUDA libraries. CodeSeed only uses the CPU.
  if (process.platform === "linux" && ["x64", "arm64"].includes(process.arch)) {
    pip("torch", "--index-url", "https://download.pytorch.org/whl/cpu");
  }
  // CODESEED_PACKAGE can name a local wheel, for testing a release before it is published.
  const status = pip(process.env.CODESEED_PACKAGE || `codeseed==${version}`);
  if (status !== 0) {
    fail(`I couldn't install CodeSeed (pip exit code ${status}). Check your internet connection and try again. If it keeps failing, delete ${venv}.`);
  }
  fs.writeFileSync(marker, version);
}

let installed = "";
try {
  installed = fs.readFileSync(marker, "utf8").trim();
} catch {}
// Ctrl+C belongs to the child: pip stops an install, CodeSeed stops a task. The launcher keeps waiting.
process.on("SIGINT", () => {});
if (installed !== version) install();
const child = spawn(exe("codeseed"), process.argv.slice(2), { stdio: "inherit" });
for (const signal of ["SIGTERM", "SIGHUP"]) process.on(signal, () => child.kill(signal));
child
  .on("error", (err) => fail(`I couldn't start CodeSeed (${err.message}). Delete ${venv} and run codeseed again.`))
  .on("exit", (code, signal) => {
    if (signal) {
      console.error(`CodeSeed stopped (${signal}).`);
      process.exit(128 + (os.constants.signals[signal] || 0));
    }
    process.exit(code);
  });
