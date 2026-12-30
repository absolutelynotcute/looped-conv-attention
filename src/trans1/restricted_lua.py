"""Small pure-function exercises only. Language restrictions, not OS isolation."""

import subprocess

RUNNER = r"""
local function environment()
  local env = {assert=assert, error=error, ipairs=ipairs, pairs=pairs, next=next,
    select=select, tonumber=tonumber, tostring=tostring, type=type}
  for _,name in ipairs{"math","table","string","utf8"} do
    env[name]={}
    for k,v in pairs(_G[name]) do env[name][k]=v end
  end
  return env
end
local n=tonumber(io.read("l"))
local fn = load(io.read(n), "solution", "t", environment())
if not fn then os.exit(2) end
local tests=environment()
local ok,mod=pcall(fn)
if not ok or type(mod)~="table" then os.exit(1) end
tests.M=mod
local check=load(io.read("a"), "tests", "t", tests)
if not check or not pcall(check) then os.exit(1) end
"""


def check_lua(code, tests, timeout=3):
    source = code.encode()
    try:
        result = subprocess.run(
            [
                "/usr/bin/prlimit",
                "--as=134217728",
                "--cpu=2",
                "--",
                "/usr/bin/lua5.5",
                "-E",
                "-e",
                RUNNER,
            ],
            input=str(len(source)).encode() + b"\n" + source + tests.encode(),
            check=False,
            env={},
            cwd="/",
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return False, False
    return result.returncode in (0, 1), result.returncode == 0


def preflight():
    if check_lua("return {x=3}", "assert(M.x==3)") != (True, True) or check_lua(
        "return {}", "assert(M.x==3)"
    ) != (True, False):
        raise RuntimeError("Lua verifier failed its positive/negative controls")
