"""Typed, transactional configuration backed by deal.II ParameterHandler."""

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from pathlib import Path
from sys import float_info


@dataclass(frozen=True)
class _Pattern:
    kind: type
    native: object

    def encode(self, value):
        if self.kind is bool and type(value) is bool:
            text = "true" if value else "false"
        elif self.kind is int and isinstance(value, Integral) and not isinstance(value, bool):
            text = str(int(value))
        elif self.kind is float and isinstance(value, Real) and not isinstance(value, bool):
            if not isfinite(value):
                raise ValueError("Parameter values must be finite")
            text = repr(float(value))
        elif self.kind is str and isinstance(value, str):
            text = value
        else:
            raise TypeError(f"Expected a {self.kind.__name__} parameter")
        if not self.native.matches(text):
            raise ValueError(f"{value!r} does not match the declared parameter pattern")
        return text

    def decode(self, value):
        if self.kind is bool:
            return value == "true"
        return self.kind(value)


class Patterns:
    """Native validation patterns for typed parameters."""

    @staticmethod
    def Integer(lower=-2147483648, upper=2147483647):
        """Accept integers in the inclusive interval."""
        from . import _native

        if lower > upper:
            raise ValueError("Integer bounds must be ordered")
        return _Pattern(int, _native._IntegerPattern(lower, upper))

    @staticmethod
    def Double(lower=-float_info.max, upper=float_info.max):
        """Accept finite numbers in the inclusive interval."""
        from . import _native

        if not isfinite(lower) or not isfinite(upper) or lower > upper:
            raise ValueError("Double bounds must be finite and ordered")
        return _Pattern(float, _native._DoublePattern(lower, upper))

    @staticmethod
    def Bool():
        """Accept booleans, written as true or false in .prm files."""
        from . import _native

        return _Pattern(bool, _native._BoolPattern())

    @staticmethod
    def Selection(choices):
        """Accept one of the strings in a sequence or a pipe-separated string."""
        from . import _native

        if not isinstance(choices, str):
            choices = "|".join(choices)
        if not all(choice.strip() for choice in choices.split("|")):
            raise ValueError("Selection choices cannot be empty")
        return _Pattern(str, _native._SelectionPattern(choices))

    @staticmethod
    def Anything():
        """Accept unrestricted text."""
        from . import _native

        return _Pattern(str, _native._AnythingPattern())


@contextmanager
def _at_path(handler, path):
    entered = 0
    try:
        for section in path:
            handler.enter(section)
            entered += 1
        yield
    finally:
        for _ in range(entered):
            handler.leave()


def _name(value):
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError("Parameter and subsection names must be nonempty trimmed strings")
    if any(character in value for character in "\n\r#="):
        raise ValueError("Parameter and subsection names cannot contain .prm delimiters")
    return value


class _ParameterSection:
    """A live parameter subsection with a fixed path."""

    def __init__(self, parameters, path):
        self._parameters = parameters
        self._path = path

    def __getitem__(self, name):
        return self._parameters._lookup(self._path + (_name(name),))

    def __setitem__(self, name, value):
        self._parameters._set(self._path + (_name(name),), value)


class ParameterHandler:
    """Declare typed parameters and import configuration atomically."""

    def __init__(self):
        from . import _native

        self._handler = _native._ParameterHandler()
        self._entries = {}
        self._path = ()

    @contextmanager
    def subsection(self, name):
        """Select a nested subsection for declare, get and set within a with block."""
        original = self._path
        self._path += (_name(name),)
        try:
            yield self
        finally:
            self._path = original

    def declare(self, name, default, pattern=None, description=""):
        """Declare a unique path and validate its default against the native pattern."""
        name = _name(name)
        path = self._path + (name,)
        if any(path[:len(other)] == other or other[:len(path)] == path for other in self._entries):
            raise ValueError(f"Parameter path already exists or intersects another entry: {path!r}")
        if pattern is None:
            pattern = Patterns.Anything()
        if not isinstance(pattern, _Pattern):
            raise TypeError("Expected a Patterns instance")
        encoded = pattern.encode(default)
        with _at_path(self._handler, self._path):
            self._handler.declare(name, encoded, pattern.native, description)
        self._entries[path] = (pattern, encoded, description)

    def _get(self, path):
        pattern, _, _ = self._entries[path]
        with _at_path(self._handler, path[:-1]):
            return pattern.decode(self._handler.get(path[-1]))

    def _set(self, path, value):
        pattern, _, _ = self._entries[path]
        encoded = pattern.encode(value)
        with _at_path(self._handler, path[:-1]):
            self._handler.set(path[-1], encoded)

    def get(self, name):
        """Return the typed value in the current subsection."""
        return self._get(self._path + (name,))

    def set(self, name, value):
        """Set a typed value in the current subsection."""
        self._set(self._path + (name,), value)

    def _lookup(self, path):
        if path in self._entries:
            return self._get(path)
        if any(entry[:len(path)] == path for entry in self._entries):
            return _ParameterSection(self, path)
        raise KeyError(path)

    def __getitem__(self, name):
        """Read a typed value or a live view of a declared subsection."""
        return self._lookup(self._path + (_name(name),))

    def __setitem__(self, name, value):
        """Set one declared entry after native pattern validation."""
        self._set(self._path + (_name(name),), value)

    def _copy_handler(self):
        handler = type(self._handler)()
        for path, (pattern, default, description) in self._entries.items():
            sections, name = path[:-1], path[-1]
            with _at_path(self._handler, sections), _at_path(handler, sections):
                handler.declare(name, default, pattern.native, description)
                handler.set(name, self._handler.get(name))
        return handler

    def _read_updates(self, values, path=()):
        if not isinstance(values, Mapping):
            raise TypeError("Expected a nested mapping of parameters")
        for name, value in values.items():
            key = path + (_name(name),)
            if key in self._entries:
                yield key, self._entries[key][0].encode(value)
            elif any(entry[:len(key)] == key for entry in self._entries):
                yield from self._read_updates(value, key)
            else:
                raise KeyError(key)

    def _apply_updates(self, handler, values):
        for path, value in self._read_updates(values):
            with _at_path(handler, path[:-1]):
                handler.set(path[-1], value)

    def update(self, values):
        """Apply a nested mapping from the root, retaining omitted values."""
        pending = self._copy_handler()
        self._apply_updates(pending, values)
        self._handler = pending

    def parse_text(self, text, *, overrides=None, source="<string>"):
        """Parse native .prm text, then apply optional typed dictionary overrides."""
        pending = self._copy_handler()
        pending.parse(text, source)
        if overrides is not None:
            self._apply_updates(pending, overrides)
        self._handler = pending

    def parse(self, path, *, overrides=None):
        """Read a .prm file and apply optional dictionary overrides last."""
        path = Path(path)
        self.parse_text(path.read_text(encoding="utf-8"), overrides=overrides, source=str(path))

    def format(self):
        """Return the complete configuration in native .prm format."""
        return self._handler.format()

    def write(self, path):
        """Write the full configuration in native .prm format."""
        Path(path).write_text(self.format(), encoding="utf-8")

    def to_dict(self):
        """Return the full configuration as a nested dictionary of typed values."""
        result = {}
        for path, (pattern, _, _) in self._entries.items():
            target = result
            for name in path[:-1]:
                target = target.setdefault(name, {})
            with _at_path(self._handler, path[:-1]):
                target[path[-1]] = pattern.decode(self._handler.get(path[-1]))
        return result
