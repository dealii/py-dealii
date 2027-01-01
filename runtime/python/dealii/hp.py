"""Ordered planar finite element, quadrature and mapping collections."""

from operator import index

from .quadrature import _native_quadrature


class QCollection:
    """Keep ordered quadrature prescriptions for cell or face evaluation."""

    __slots__ = ("_handle", "_rules")

    def __init__(self, entries=()):
        from ._native import _hp

        self._handle = _hp._QCollection()
        self._rules = ()
        for rule in entries:
            self.append(rule)

    def append(self, rule):
        """Append a quadrature prescription."""
        native_rule = _native_quadrature(rule)
        updated = (*self._rules, rule)
        self._handle.append(native_rule)
        self._rules = updated

    push_back = append

    def __len__(self):
        return len(self._rules)

    def __getitem__(self, position):
        return self._rules[index(position)]

    def __iter__(self):
        return iter(self._rules)


__all__ = ["FECollection", "QCollection", "MappingCollection"]


def __getattr__(name):
    if name in {"FECollection", "MappingCollection"}:
        from ._native import _hp

        return getattr(_hp, name)
    raise AttributeError(f"hp has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
