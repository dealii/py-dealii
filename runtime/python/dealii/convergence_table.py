"""Dimension-independent data and convergence tables backed by deal.II."""

from html import escape
from numbers import Integral, Real
from pathlib import Path

from ._native import _ConvergenceTable, _TableHandler


def _scalar(value):
    if isinstance(value, bool):
        raise TypeError("table values must be integers, real numbers or strings")
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value)
    if isinstance(value, str):
        return value
    raise TypeError("table values must be integers, real numbers or strings")


class TableHandler:
    """Store and format complete ordered rows with deal.II TableHandler."""

    _native_type = _TableHandler
    _table_name = "TableHandler"
    _html_caption = "Data table"

    def __init__(self):
        self._native = self._native_type()

    def add_value(self, key, value):
        """Add one entry to the current row."""
        self._native._add_value(key, _scalar(value))

    def add_row(self, **values):
        """Append a complete row, using keyword order to establish the columns."""
        self._native._add_row(**{key: _scalar(value) for key, value in values.items()})

    def set_column_order(self, keys):
        """Choose the order and subset of columns and supercolumns to display."""
        self._native._set_column_order(keys)

    def add_column_to_supercolumn(self, key, superkey):
        """Group an existing column under a common heading."""
        self._native._add_column_to_supercolumn(key, superkey)

    def set_precision(self, key, digits):
        """Set the number of digits after the decimal point for display."""
        self._native._set_precision(key, digits)

    def set_scientific(self, key, enabled=True):
        """Select scientific or fixed-point output for a numeric column."""
        self._native._set_scientific(key, enabled)

    def set_tex_caption(self, key, caption):
        """Set the TeX heading for a column."""
        self._native._set_tex_caption(key, caption)

    def set_tex_supercaption(self, superkey, caption):
        """Set the TeX heading for a group of columns."""
        self._native._set_tex_supercaption(superkey, caption)

    def set_tex_table_caption(self, caption):
        """Set the whole-table TeX caption."""
        self._native._set_tex_table_caption(caption)

    def set_tex_table_label(self, label):
        """Set the whole-table TeX label."""
        self._native._set_tex_table_label(label)

    def set_tex_format(self, key, format="c"):
        """Set the TeX alignment specifier for a column."""
        self._native._set_tex_format(key, format)

    def write_text(self, path=None):
        """Return native formatted text, or write it to a path."""
        content = self._native._text()
        if path is None:
            return content
        Path(path).write_text(content, encoding="utf-8")

    def write_tex(self, path, with_header=True):
        """Write native TeX to a path, with an optional document preamble."""
        Path(path).write_text(self._native._tex(with_header), encoding="utf-8")

    def __repr__(self):
        return self._native._text().rstrip() or f"{self._table_name}()"

    def _repr_html_(self):
        data = self._native._snapshot(True)
        heading = "".join(f'<th scope="col">{escape(key)}</th>' for key in data)
        body = "".join(
            "<tr>" + "".join(f"<td>{escape(value)}</td>" for value in row) + "</tr>"
            for row in zip(*data.values())
        )
        return (
            f"<table><caption>{self._html_caption}</caption>"
            f"<thead><tr>{heading}</tr></thead><tbody>{body}</tbody></table>"
        )

    def to_dataframe(self):
        """Return an independent pandas DataFrame with values at storage precision."""
        return self._dataframe("to_dataframe")

    def to_pandas(self):
        """Return an independent pandas DataFrame, following the original API."""
        return self._dataframe("to_pandas")

    def _dataframe(self, method):
        try:
            from pandas import DataFrame, Series
        except ModuleNotFoundError as error:
            if error.name != "pandas":
                raise
            raise ImportError(
                f"{self._table_name}.{method}() requires Pandas. Install it with pip install pandas."
            ) from error

        # Object dtype keeps mixed cells exact, including integers above 2**53.
        return DataFrame({
            key: Series(values, dtype="object" if len({type(value) for value in values}) > 1 else None)
            for key, values in self._native._snapshot(False).items()
        })


class ConvergenceTable(TableHandler):
    """Store complete rows and evaluate error reductions with deal.II."""

    RateMode = _ConvergenceTable.RateMode
    reduction_rate = RateMode.reduction_rate
    reduction_rate_log2 = RateMode.reduction_rate_log2

    _native_type = _ConvergenceTable
    _table_name = "ConvergenceTable"
    _html_caption = "Convergence table"

    def evaluate_convergence_rates(self, key, mode):
        """Add a rate column for an existing numeric column."""
        if isinstance(mode, str):
            mode = {
                "log2": self.reduction_rate_log2,
                "reduction_rate": self.reduction_rate,
                "reduction_rate_log2": self.reduction_rate_log2,
            }.get(mode)
        if not isinstance(mode, self.RateMode):
            raise ValueError("use 'log2', 'reduction_rate', or a ConvergenceTable rate enum")
        self._native._evaluate_rates(key, mode)
