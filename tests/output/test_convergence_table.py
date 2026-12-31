"""Check the installed table API without a mesh, solver, or JIT kernel."""

from builtins import __import__ as original_import
from html.parser import HTMLParser
import json
from pathlib import Path
import runpy

import numpy as np
import pytest

import dealii as d

pytest.importorskip("dealii._native")


class TableCells(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.rows = []
        self.cell = None
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.rows.append([])
        if tag in {"td", "th"}:
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in {"td", "th"}:
            self.rows[-1].append("".join(self.cell))
            self.cell = None


def displayed(table):
    return TableCells(table._repr_html_()).rows


def sequence(table, append):
    for cycle, l2, h1 in [(0, 1, 1), (1, 0.25, 0.5), (2, 0.0625, 0.25)]:
        append(table, cycle=cycle, cells=4**cycle, L2=l2, H1=h1)
    table.evaluate_convergence_rates("L2", "log2")
    table.evaluate_convergence_rates("L2", table.reduction_rate)
    table.evaluate_convergence_rates("H1", table.reduction_rate_log2)
    return table


def add_values(table, **values):
    for key, value in values.items():
        table.add_value(key, value)


def test_native_rates_and_row_equivalence():
    context = d.Dimensions(2)
    assert d.ConvergenceTable is context.ConvergenceTable is d.Dimensions(3).ConvergenceTable
    table = sequence(d.ConvergenceTable(), d.ConvergenceTable.add_row)
    other = sequence(context.ConvergenceTable(), add_values)
    assert table.write_text() == other.write_text()
    assert displayed(table) == displayed(other) == [
        ["cycle", "cells", "L2", "L2...red.rate.log2", "L2...red.rate", "H1", "H1...red.rate.log2"],
        ["0", "1", "1", "nan", "nan", "1", "nan"],
        ["1", "4", "0.2500", "2.00", "4.00", "0.5000", "1.00"],
        ["2", "16", "0.0625", "2.00", "4.00", "0.2500", "1.00"],
    ]
    table.set_precision("L2...red.rate.log2", 3)
    table.set_scientific("L2...red.rate", True)
    table.add_row(H1=0.125, L2=0.015625, cells=64, cycle=3)
    table.evaluate_convergence_rates("L2", "reduction_rate_log2")
    table.evaluate_convergence_rates("L2", "log2")
    rows = displayed(table)
    assert len(set(rows[0])) == 7
    assert rows[-1] == ["3", "64", "0.0156", "2.000", "4.00e+00", "0.1250", "1.00"]
    assert rows[1][3:5] == ["nan", "nan"]


def test_zero_errors_and_non_numeric_columns():
    table = d.ConvergenceTable()
    for error in [1.0, 0.0, 0.0, 0.25, 0.25]:
        table.add_row(error=error, name="cycle")
    table.evaluate_convergence_rates("error", table.reduction_rate)
    table.evaluate_convergence_rates("error", "log2")
    assert [row[1:3] for row in displayed(table)[1:]] == [
        ["nan", "nan"], ["nan", "nan"], ["nan", "nan"], ["0.00", "nan"], ["1.00", "0.00"]
    ]
    with pytest.raises(TypeError, match="only numbers"):
        table.evaluate_convergence_rates("name", "log2")
    with pytest.raises(ValueError, match="existing data column"):
        table.evaluate_convergence_rates("error...red.rate", "log2")
    with pytest.raises(ValueError, match="rate enum"):
        table.evaluate_convergence_rates("error", "unknown")
    with pytest.raises(TypeError, match="requires numeric"):
        table.add_row(error="unknown", name="cycle")
    assert len(displayed(table)) == 6


def test_complete_rows_and_atomic_validation():
    table = d.ConvergenceTable()
    assert repr(table) == "ConvergenceTable()"
    with pytest.raises(TypeError):
        table.add_row(cycle=1, **{"bad": object()})
    with pytest.raises(ValueError, match="finite"):
        table.add_row(cycle=1, error=float("nan"))
    with pytest.raises(OverflowError):
        table.add_row(cycle=1, error=1 << 64)
    with pytest.raises(OverflowError):
        table.add_row(cycle=1, error=-(1 << 60))
    with pytest.raises(ValueError, match="column name"):
        table.add_row(cycle=1, **{"x...red.rate": 1})
    table.add_row(cycle=0, error=1.0)
    before = table.write_text()
    for invalid in [{"cycle": 1}, {"cycle": 1, "other": 1.0}, {"cycle": 1, "error": False}]:
        with pytest.raises((ValueError, TypeError)):
            table.add_row(**invalid)
        assert table.write_text() == before

    table.add_value("error", 0.25)
    with pytest.raises(ValueError, match="finish the current row"):
        table.write_text()
    with pytest.raises(ValueError, match="finish the current row"):
        table.add_value("error", 0.125)
    with pytest.raises(ValueError, match="finish the current row"):
        table.evaluate_convergence_rates("error", "log2")
    with pytest.raises(ValueError, match="finish the current row"):
        table.add_row(cycle=1, error=0.125)
    with pytest.raises(ValueError, match="columns are already fixed"):
        table.add_value("new", 1)
    table.add_value("cycle", 1)
    assert displayed(table)[-1] == ["1", "0.2500"]


def test_native_file_formats_and_errors(tmp_path):
    table = sequence(d.ConvergenceTable(), d.ConvergenceTable.add_row)
    table.add_column_to_supercolumn("cycle", "mesh")
    table.add_column_to_supercolumn("cells", "mesh")
    table.set_column_order(["mesh", "H1", "L2"])
    table.set_tex_supercaption("mesh", r"Mesh with \# cells")
    table.set_tex_supercaption("H1", r"$H^1$ error and order")
    table.set_tex_supercaption("L2", r"$L^2$ error and orders")
    table.set_tex_table_caption("Uniform refinement")
    table.set_tex_table_label("tab:uniform")
    table.set_tex_format("cells", "r")
    table.set_scientific("L2")
    table.set_precision("L2", 3)
    assert displayed(table)[-1] == ["2", "16", "0.2500", "1.00", "6.250e-02", "2.00", "4.00"]
    tex_path = tmp_path / "convergence.tex"
    table.write_tex(tex_path)
    tex = tex_path.read_text()
    assert tex.startswith(r"\documentclass")
    assert r"\begin{tabular}{|c|r|c|c|c|c|c|}" in tex
    assert r"\multicolumn{2}{|c|}{Mesh with \# cells}" in tex
    assert r"\multicolumn{2}{|c|}{$H^1$ error and order}" in tex
    assert r"\multicolumn{3}{|c|}{$L^2$ error and orders}" in tex
    assert r"\caption{Uniform refinement}" in tex
    assert r"\label{tab:uniform}" in tex
    assert "2 & 16 & 0.2500 & 1.00 & 6.250e-02 & 2.00 & 4.00" in tex
    table.write_tex(str(tex_path), with_header=False)
    assert tex_path.read_text().startswith(r"\begin{table}")
    text_path = tmp_path / "convergence.txt"
    table.write_text(text_path)
    assert text_path.read_text() == table.write_text()
    assert "6.250e-02" in table.write_text()
    assert repr(table) == table.write_text().rstrip()
    for writer in (table.write_text, table.write_tex):
        with pytest.raises(OSError):
            writer(tmp_path / "missing" / "output")
        with pytest.raises(OSError):
            writer(tmp_path)

    with pytest.raises(ValueError, match="more than once"):
        table.set_column_order(["mesh", "cells"])
    with pytest.raises(ValueError, match="unknown column"):
        table.set_column_order(["missing"])
    with pytest.raises(ValueError, match="must be l, c or r"):
        table.set_tex_format("cells", "bogus")
    table.set_column_order(["cells", "L2...red.rate"])
    assert displayed(table)[0] == ["cells", "L2...red.rate"]


def test_html_escapes_cells_and_works_without_pandas(monkeypatch):
    attempted = []

    def import_without_pandas(name, *args, **kwargs):
        if name == "pandas":
            attempted.append(name)
            raise ModuleNotFoundError(name=name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", import_without_pandas)
    table = d.ConvergenceTable()
    table.add_row(**{'<script>"&': '<img src="x" onerror="handler()"> &'})
    html = table._repr_html_()
    assert "<caption>Convergence table</caption>" in html
    assert '<th scope="col">&lt;script&gt;&quot;&amp;</th>' in html
    assert '&lt;img src=&quot;x&quot; onerror=&quot;handler()&quot;&gt; &amp;' in html
    assert "<script>" not in html and "<img" not in html
    assert '<img src="x"' in table.write_text()
    assert not attempted
    with pytest.raises(ImportError, match="pip install pandas"):
        table.to_pandas()
    assert attempted == ["pandas"]


def test_dataframe_owns_unrounded_values_and_rates():
    pandas = pytest.importorskip("pandas")
    table = d.ConvergenceTable()
    count = (1 << 64) - 1
    error = 0.12345678901234567
    for cells, l2, mixed in [(count, error, count), (2, error / 4, 0.25), (3, 0.0, -1)]:
        table.add_row(cells=np.uint64(cells), L2=np.float64(l2), mixed=mixed)
    table.set_precision("L2", 2)
    table.evaluate_convergence_rates("L2", "log2")
    table.evaluate_convergence_rates("L2", "reduction_rate")
    table.set_column_order(["mixed", "L2", "cells"])

    original = table.to_pandas()
    assert original.columns.tolist() == ["mixed", "L2", "L2...red.rate.log2", "L2...red.rate", "cells"]
    assert original["cells"].dtype.kind == "u"
    assert original["cells"].tolist() == [count, 2, 3]
    assert original["mixed"].tolist() == [count, 0.25, -1]
    assert original["L2"].tolist() == [error, error / 4, 0.0]
    assert displayed(table)[1][1] == "0.12"
    assert original["L2...red.rate.log2"].iloc[1] == pytest.approx(2, abs=1e-14)
    assert original["L2...red.rate"].iloc[1] == pytest.approx(4, abs=1e-14)
    for name in ["L2...red.rate.log2", "L2...red.rate"]:
        assert pandas.isna(original[name].iloc[0])
        assert pandas.isna(original[name].iloc[2])

    baseline = table.write_text()
    original.iloc[0, 1] = -100
    original.drop(columns="cells", inplace=True)
    assert table.write_text() == baseline
    assert table.to_pandas().loc[0, "L2"] == error


def test_executed_example_matches_native_output(monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace

    directory = Path(__file__).resolve().parents[2] / "examples" / "convergence_table"
    captures = []
    ipython = ModuleType("IPython")
    ipython.display = SimpleNamespace(display=captures.append)
    monkeypatch.setitem(sys.modules, "IPython", ipython)
    monkeypatch.setitem(sys.modules, "IPython.display", ipython.display)
    runpy.run_path(str(directory / "convergence_table.py"))
    notebook = json.loads((directory / "convergence_table.ipynb").read_text())
    cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert [cell["id"] for cell in cells] == ["uniform", "adaptive"]
    assert len(captures) == len(cells)
    for cell, table in zip(cells, captures, strict=True):
        assert cell["execution_count"] is not None
        output, = cell["outputs"]
        html = "".join(output["data"]["text/html"])
        plain = "".join(output["data"]["text/plain"])
        assert displayed(table) == TableCells(html).rows
        assert plain.strip() == repr(table).strip()


def test_table_handler_shares_display_without_rate_operations(tmp_path):
    assert d.TableHandler is d.Dimensions(2).TableHandler is d.Dimensions(3).TableHandler
    assert isinstance(d.ConvergenceTable(), d.TableHandler)
    table = d.TableHandler()
    assert repr(table) == "TableHandler()"
    assert displayed(table) == [[]]
    assert not hasattr(table, "evaluate_convergence_rates")
    assert not hasattr(table, "RateMode")

    count = (1 << 64) - 1
    table.add_value("cells", np.uint64(count))
    table.add_value("area", 3.125)
    table.add_value("<name&>", "A < B")
    table.add_value("cells", -3)
    with pytest.raises(ValueError, match="finish the current row"):
        table._repr_html_()
    with pytest.raises(ValueError, match="finish the current row"):
        table.write_tex(tmp_path / "incomplete.tex")
    assert not (tmp_path / "incomplete.tex").exists()
    table.add_value("area", 2)
    table.add_value("<name&>", "C > D")
    table.add_row(area=0.25, cells=7, **{"<name&>": "E"})

    table.add_column_to_supercolumn("cells", "mesh")
    table.add_column_to_supercolumn("area", "mesh")
    table.set_column_order(["<name&>", "mesh"])
    table.set_tex_supercaption("mesh", "Mesh")
    table.set_tex_table_caption("Mesh summary")
    table.set_tex_format("cells", "r")
    table.set_precision("area", 2)
    table.set_scientific("area")
    assert displayed(table) == [
        ["<name&>", "cells", "area"],
        ["A < B", str(count), "3.12e+00"],
        ["C > D", "-3", "2.00e+00"],
        ["E", "7", "2.50e-01"],
    ]
    assert "<caption>Data table</caption>" in table._repr_html_()
    assert "&lt;name&amp;&gt;" in table._repr_html_()
    assert "A &lt; B" in table._repr_html_()
    assert "C &gt; D" in table._repr_html_()
    assert str(count) in table.write_text()
    table.write_tex(tmp_path / "mesh.tex", with_header=False)
    tex = (tmp_path / "mesh.tex").read_text()
    assert r"\multicolumn{2}{|c|}{Mesh}" in tex
    assert r"\caption{Mesh summary}" in tex


@pytest.mark.parametrize("table_type", [d.TableHandler, d.ConvergenceTable])
def test_dataframe_aliases_and_independent_snapshots(table_type):
    pd = pytest.importorskip("pandas")
    table = table_type()
    assert table.to_dataframe().empty
    count = (1 << 64) - 1
    table.add_row(mixed=count, area=0.012345678901234, label="first")
    table.add_row(mixed=0.25, area=0.5, label="second")
    table.add_row(mixed=-3, area=1.0, label="third")
    table.set_column_order(["label", "mixed", "area"])
    table.set_precision("area", 2)
    first, second = table.to_dataframe(), table.to_pandas()
    pd.testing.assert_frame_equal(first, second)
    assert list(first.columns) == ["label", "mixed", "area"]
    assert first["mixed"].tolist() == [count, 0.25, -3]
    assert [type(x) for x in first["mixed"]] == [int, float, int]
    assert first["area"].tolist() == [0.012345678901234, 0.5, 1.]
    first.loc[0, "mixed"] = -99
    assert second.loc[0, "mixed"] == table.to_dataframe().loc[0, "mixed"] == count


def test_table_handler_display_without_optional_imports(monkeypatch):
    attempted = []

    def import_optional(name, *args, **kwargs):
        if name in {"pandas", "IPython"}:
            attempted.append(name)
            raise ModuleNotFoundError(name=name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", import_optional)
    table = d.TableHandler()
    table.add_row(cells=4, area=1.)
    assert displayed(table)[-1] == ["4", "1.0000"]
    assert "area" in table.write_text()
    assert not attempted
    for convert in (table.to_dataframe, table.to_pandas):
        with pytest.raises(ImportError, match="pip install pandas"):
            convert()
    assert attempted == ["pandas", "pandas"]
