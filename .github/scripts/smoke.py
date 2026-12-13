"""Smoke test of an installed crownscope package, used by the CI and publish workflows.

Run from a directory outside the checkout, so that only the installed package can be imported:
    python <repo>/.github/scripts/smoke.py
The full test suite lives in the private forge repository. This checks what only an installed package can show: it
imports, the bundled packs are inside it, and the command line reads and writes Korean text on this operating system.
"""
import json
import subprocess
import sys
from pathlib import Path

from crownscope import Detector

# a promotional line with a link, so that Korean evidence reaches the output
TEXT = "지금 바로 구매하세요! 최저가 할인 https://example.com/buy 오늘 다녀온 카페 후기입니다. " * 20


def run(*args: str) -> str:
    done = subprocess.run([sys.executable, "-m", "crownscope", *args], capture_output=True)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    return done.stdout.decode("utf-8")


for pack in ("blog", "shopping"):
    result = Detector(pack).analyze(TEXT)
    assert result.signals and result.evidence, pack
    print(pack, result.grade)

Path("posts.csv").write_text(f'id,text\n글1,"{TEXT}"\n', encoding="utf-8")
# to a pipe: the operating system's default encoding applies here
assert json.loads(run("analyze", "posts.csv", "--pack", "shopping", "--cumulative"))["results"][0]["id"] == "글1"
# to a file
run("analyze", "posts.csv", "--pack", "shopping", "-o", "out.json")
assert json.loads(Path("out.json").read_text(encoding="utf-8"))["results"][0]["id"] == "글1"
print("smoke test passed")
