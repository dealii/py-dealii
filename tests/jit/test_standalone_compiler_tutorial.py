"""Run the downloadable tutorial with the standalone compiler package."""

from pathlib import Path
from shutil import copyfile
import subprocess
import sys


def test_standalone_compiler_tutorial_emits_the_legacy_header(tmp_path):
    examples = Path(__file__).resolve().parents[2] / "examples"
    legacy = examples / "compiler/reaction_diffusion.py"
    source = examples / "native/standalone-compiler/standalone_compiler.py"
    copyfile(legacy, tmp_path / legacy.name)
    copyfile(source, tmp_path / source.name)

    result = subprocess.run(
        [sys.executable, source.name], cwd=tmp_path, check=True, capture_output=True, text=True,
    )
    assert "Pointwise residual: (6.0, 4.0, -1.0)" in result.stdout.splitlines()
    subprocess.run(
        [sys.executable, legacy.name, "--header-only", "--output-dir", "legacy"],
        cwd=tmp_path, check=True, capture_output=True, text=True,
    )
    assert (tmp_path / "kernel.hpp").read_bytes() == (tmp_path / "legacy/kernel.hpp").read_bytes()
