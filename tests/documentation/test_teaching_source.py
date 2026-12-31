"""Numerical checks consume the lesson's source, never its displayed output."""

from pathlib import Path
import runpy

import pytest


SOURCE = Path(__file__).parent / "fixtures" / "teaching_curve.py"


def verify_curve(namespace):
    # Independent reference, outside the distributed script.
    assert namespace["values"] == [0, 1, 4, 9], "incorrect quadratic samples"


def test_plain_teaching_source(tmp_path, monkeypatch):
    plt = pytest.importorskip("matplotlib.pyplot")
    monkeypatch.chdir(tmp_path)

    def verify_rendered_curve():
        # Render the ordinary figure even when its numerical result is wrong.
        figure = plt.gcf()
        assert len(figure.axes[0].lines) == 1
        figure.savefig("curve.png")
        assert Path("curve.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        plt.close(figure)

    monkeypatch.setattr(plt, "show", verify_rendered_curve)
    staged = tmp_path / "lesson.py"
    source = SOURCE.read_bytes()
    staged.write_bytes(source)
    verify_curve(runpy.run_path(str(staged), run_name="__main__"))

    staged.write_bytes(source.replace(b"x**2 for x", b"x**3 for x"))
    Path("curve.png").unlink()
    with pytest.raises(AssertionError, match="incorrect quadratic samples"):
        verify_curve(runpy.run_path(str(staged), run_name="__main__"))
    assert Path("curve.png").is_file()
