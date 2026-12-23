import ast
import json
import os
import re
import shutil
import subprocess
import tempfile


def source(text):
    code = text.strip()
    for _ in range(4):
        if not isinstance(code, str):
            break
        if code.startswith("{"):
            try:
                container = json.loads(code)
            except ValueError:
                try:
                    container = ast.literal_eval(code)
                except (SyntaxError, ValueError) as exc:
                    raise ValueError("Cannot parse code field") from exc
            if not isinstance(container, dict):
                raise ValueError("Expected an object with a code field")
            code = container.get("code")
            continue
        block = re.search(r"\x60{3}(?:python|py)?\s*(.*?)\x60{3}", code, re.I | re.S)
        if not block:
            break
        code = block.group(1).strip()
    if not isinstance(code, str) or not re.search(r"(?m)^def\s+solve\s*\(", code):
        raise ValueError("Define solve() in a Python code block.")
    return code


def execute(code, timeout=30):
    if not shutil.which("bwrap") or not shutil.which("prlimit"):
        raise RuntimeError("Programmer requires bubblewrap and prlimit on Linux")
    command = [
        "bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
        "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib64", "/lib64", "--dev", "/dev", "--dir", "/tmp",
        "--chdir", "/tmp", "--setenv", "OPENBLAS_NUM_THREADS", "1",
        "--setenv", "OMP_NUM_THREADS", "1",
    ]
    packages = os.environ.get("WEAVE_MATH_PACKAGES")
    if packages:
        for name in ("sympy", "mpmath"):
            command.extend(["--ro-bind", os.path.join(packages, name), "/packages/" + name])
    command.extend([
        "/usr/bin/prlimit", "--nproc=1", "--as=536870912", "--fsize=65536",
        "--nofile=32", "--core=0", f"--cpu={timeout}", "--",
        "/usr/bin/python3", "-I", "-B", "-c",
        "import sys, contextlib\nsys.path.insert(0, '/packages')\n"
        "ns = {'__name__': '__solution__'}\n"
        "with contextlib.redirect_stdout(sys.stderr):\n"
        "    exec(compile(sys.stdin.read(), '<solution>', 'exec'), ns)\n"
        "    result = ns['solve']()\n"
        "if result is None: raise ValueError('solve() returned None')\n"
        "print(result)",
    ])
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            result = subprocess.run(command, input=code.encode(), stdout=out, stderr=err, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise ValueError("Python execution timed out") from exc
        if result.returncode:
            err.seek(0)
            error = err.read().decode(errors="replace").strip()
            if error.startswith(("bwrap:", "prlimit:")):
                raise RuntimeError(error)
            raise ValueError(error[-500:] or "Python execution failed")
        out.seek(0)
        answer = out.read().decode(errors="replace").strip()
    if not answer:
        raise ValueError("solve() returned an empty answer")
    return answer
