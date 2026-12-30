"""Sandboxed multi-language (Python, Lua, C, Rust) code verifier for RLVR.

Uses Linux `bwrap` (bubblewrap) when available for fast (~5ms), network-isolated,
read-only-rootfs execution with strict CPU/wall-clock timeouts.

Reward rubric (staged for 0.5B-1B models, tunable via VerifyConfig):
  - 0.0   : missing code block or compile/syntax failure
  - 0.1   : compiles cleanly, but hidden tests fail
  - 1.0   : compiles cleanly and ALL hidden tests pass
  - -0.1  : overlong penalty if completion hit max_new_tokens without closing fence
"""

from __future__ import annotations

import concurrent.futures
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path


HAS_BWRAP = shutil.which("bwrap") is not None


@dataclass
class VerifyConfig:
    timeout_s: float = 3.0
    compile_timeout_s: float = 15.0
    compile_reward: float = 0.1
    pass_reward: float = 1.0
    overlong_penalty: float = 0.1
    use_bwrap: bool = True
    restricted_lua: bool = False


@dataclass
class VerifyResult:
    reward: float
    compiled: bool
    passed: bool
    stderr: str
    elapsed_ms: int
    has_code_block: bool


def extract_code_block(text: str, lang: str) -> tuple[str | None, bool]:
    """Return (code, properly_closed)."""
    aliases = {
        "rust": r"(?:rust|rs)",
        "python": r"(?:python|py)",
        "lua": r"lua",
        "c": r"(?:c|c11|c99)",
    }.get(lang.lower(), re.escape(lang))
    matches = re.findall(rf"```{aliases}\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip(), True
    any_matches = re.findall(r"```\s*\n(.*?)```", text, flags=re.DOTALL)
    if any_matches:
        return any_matches[-1].strip(), True
    # Check for unclosed code fence (truncation)
    unclosed = re.search(rf"```(?:{aliases})?\s*\n(.*)$", text, flags=re.DOTALL | re.IGNORECASE)
    if unclosed:
        return unclosed.group(1).strip(), False
    return None, False


def _wrap_bwrap(cmd: list[str], workdir: Path, use_bwrap: bool) -> list[str]:
    if not (use_bwrap and HAS_BWRAP):
        return cmd
    bwrap_cmd = [
        "bwrap",
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--proc", "/proc",
        "--dev", "/dev",
        "--tmpfs", "/tmp",
    ]
    for ro in ("/usr", "/bin", "/lib", "/lib64", "/etc"):
        if os.path.exists(ro):
            bwrap_cmd.extend(["--ro-bind", ro, ro])
    # Allow user-local toolchains (e.g. ~/.cargo/bin, ~/.local/bin) read-only
    home = os.path.expanduser("~")
    for sub in (".cargo", ".rustup", ".local"):
        p = os.path.join(home, sub)
        if os.path.exists(p):
            bwrap_cmd.extend(["--ro-bind", p, p])
    bwrap_cmd.extend(["--bind", str(workdir), "/work", "--chdir", "/work", "--"])
    bwrap_cmd.extend(cmd)
    return bwrap_cmd


def verify_solution(
    lang: str,
    completion: str,
    test_code: str,
    cfg: VerifyConfig | None = None,
    hit_max_tokens: bool = False,
) -> VerifyResult:
    """Compile and execute `completion` + hidden `test_code` inside a sandbox."""
    cfg = cfg or VerifyConfig()
    lang = lang.lower()
    t0 = time.monotonic()

    code, closed = extract_code_block(completion, lang)
    if not code:
        pen = -cfg.overlong_penalty if hit_max_tokens else 0.0
        return VerifyResult(pen, False, False, "no_code_block", 0, False)

    penalty = cfg.overlong_penalty if (hit_max_tokens and not closed) else 0.0
    if cfg.restricted_lua:
        from .restricted_lua import check_lua
        if lang != "lua":
            raise ValueError("restricted Lua mode only accepts Lua tasks")
        compiled, passed = check_lua(code, test_code, cfg.timeout_s)
        return VerifyResult(float(passed), compiled, passed, "", int((time.monotonic()-t0)*1000), True)
    combined = f"{code}\n\n{test_code}\n"

    with tempfile.TemporaryDirectory(prefix="rlvr_") as td:
        td_path = Path(td)
        compiled = False
        try:
            if lang == "python":
                (td_path / "solution.py").write_text(code, encoding="utf-8")
                (td_path / "main.py").write_text(combined, encoding="utf-8")
                # Syntax check first
                chk = subprocess.run(
                    _wrap_bwrap(["python3", "-m", "py_compile", "solution.py"], td_path, cfg.use_bwrap),
                    capture_output=True, text=True, timeout=cfg.timeout_s,
                )
                if chk.returncode != 0:
                    ms = int((time.monotonic() - t0) * 1000)
                    return VerifyResult(0.0 - penalty, False, False, chk.stderr[:400], ms, True)
                compiled = True
                res = subprocess.run(
                    _wrap_bwrap(["python3", "-I", "main.py"], td_path, cfg.use_bwrap),
                    capture_output=True, text=True, timeout=cfg.timeout_s,
                )
            elif lang == "lua":
                lua_bin = "/usr/bin/lua5.5" if os.path.exists("/usr/bin/lua5.5") else "lua"
                (td_path / "mod.lua").write_text(code, encoding="utf-8")
                # Syntax check solution alone first
                chk = subprocess.run(
                    _wrap_bwrap([lua_bin, "-e", 'assert(loadfile("mod.lua"))'], td_path, cfg.use_bwrap),
                    capture_output=True, text=True, timeout=cfg.timeout_s, encoding="utf-8", errors="replace",
                )
                if chk.returncode != 0:
                    ms = int((time.monotonic() - t0) * 1000)
                    return VerifyResult(0.0 - penalty, False, False, chk.stderr[:400], ms, True)
                compiled = True
                harness = f'local M = dofile("mod.lua")\n{test_code}\n'
                (td_path / "main.lua").write_text(harness, encoding="utf-8")
                res = subprocess.run(
                    _wrap_bwrap([lua_bin, "main.lua"], td_path, cfg.use_bwrap),
                    capture_output=True, text=True, timeout=cfg.timeout_s, encoding="utf-8", errors="replace",
                )
            elif lang == "c":
                (td_path / "main.c").write_text(combined, encoding="utf-8")
                comp = subprocess.run(
                    _wrap_bwrap(["gcc", "-O2", "-std=c11", "main.c", "-lm", "-o", "main"], td_path, cfg.use_bwrap),
                    capture_output=True, text=True, timeout=cfg.compile_timeout_s,
                )
                if comp.returncode != 0:
                    ms = int((time.monotonic() - t0) * 1000)
                    return VerifyResult(0.0 - penalty, False, False, comp.stderr[:400], ms, True)
                compiled = True
                res = subprocess.run(
                    _wrap_bwrap(["./main"], td_path, cfg.use_bwrap),
                    capture_output=True, text=True, timeout=cfg.timeout_s,
                )
            elif lang == "rust":
                (td_path / "main.rs").write_text(combined, encoding="utf-8")
                comp = subprocess.run(
                    _wrap_bwrap(["rustc", "-O", "main.rs", "-o", "main"], td_path, cfg.use_bwrap),
                    capture_output=True, text=True, timeout=cfg.compile_timeout_s,
                )
                if comp.returncode != 0:
                    ms = int((time.monotonic() - t0) * 1000)
                    return VerifyResult(0.0 - penalty, False, False, comp.stderr[:400], ms, True)
                compiled = True
                res = subprocess.run(
                    _wrap_bwrap(["./main"], td_path, cfg.use_bwrap),
                    capture_output=True, text=True, timeout=cfg.timeout_s,
                )
            else:
                return VerifyResult(0.0, False, False, f"unsupported lang: {lang}", 0, True)
        except subprocess.TimeoutExpired:
            ms = int((time.monotonic() - t0) * 1000)
            r = (cfg.compile_reward if compiled else 0.0) - penalty
            return VerifyResult(r, compiled, False, "timeout", ms, True)
        except Exception as e:
            ms = int((time.monotonic() - t0) * 1000)
            return VerifyResult(0.0 - penalty, False, False, str(e)[:300], ms, True)

        ms = int((time.monotonic() - t0) * 1000)
        if res.returncode == 0:
            return VerifyResult(cfg.pass_reward - penalty, True, True, "", ms, True)
        err = (res.stderr or res.stdout or f"exit {res.returncode}").strip()[:400]
        r = (cfg.compile_reward if compiled else 0.0) - penalty
        return VerifyResult(r, compiled, False, err, ms, True)


def verify_batch(
    items: list[tuple[str, str, str, bool]],
    cfg: VerifyConfig | None = None,
    max_workers: int = 8,
) -> list[VerifyResult]:
    """Verify a list of (lang, completion, test_code, hit_max_tokens) in parallel."""
    cfg = cfg or VerifyConfig()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(verify_solution, lang, comp, test, cfg, hit) for lang, comp, test, hit in items]
        return [f.result() for f in futs]
