"""Named deal.II timings with explicit serial and collective reports."""

from contextlib import contextmanager
from enum import Enum
from importlib import import_module
import sys

from ._communicator import _UNSPECIFIED_COMM, _resolve_communicator, _validate_communicator


class TimerOutput:
    """Time local sections and explicitly summarize them across a communicator.

    With a communicator, every rank must call :meth:`summary` in the same
    order, including ranks that timed no sections. Counts and CPU seconds
    are summed across ranks. Wall seconds are the maximum accumulated time
    for each section on any rank. Only communicator rank zero writes output.
    Per-call timings are rank-zero local measurements.
    """

    class OutputFrequency(Enum):
        every_call = "every_call"
        summary = "summary"
        every_call_and_summary = "every_call_and_summary"
        never = "never"

    class OutputType(Enum):
        cpu_times = 0
        wall_times = 1
        cpu_and_wall_times = 2
        cpu_and_wall_times_grouped = 3

    def __init__(self, *, output_frequency=OutputFrequency.summary,
                 output_type=OutputType.wall_times, stream=None,
                 comm=_UNSPECIFIED_COMM):
        if not isinstance(output_frequency, self.OutputFrequency):
            raise TypeError("output_frequency must be a TimerOutput.OutputFrequency")
        if not isinstance(output_type, self.OutputType):
            raise TypeError("output_type must be a TimerOutput.OutputType")
        self._stream = sys.stdout if stream is None else stream
        if not callable(getattr(self._stream, "write", None)):
            raise TypeError("stream must provide write(text)")
        self._comm = _resolve_communicator(comm)
        self._root = self._comm is None or self._comm.Get_rank() == 0
        self._enabled = True
        self._output_type = output_type
        self._print_summary = output_frequency in (
            self.OutputFrequency.summary, self.OutputFrequency.every_call_and_summary
        )
        per_call = output_frequency in (
            self.OutputFrequency.every_call, self.OutputFrequency.every_call_and_summary
        )
        native = import_module("._native", __package__)
        self._timer = native._TimerOutput(self._root and per_call, output_type.value)

    @staticmethod
    def _checked_name(name):
        if not isinstance(name, str) or not name.strip() or not name.isprintable():
            raise ValueError("timer section name must be a nonempty printable string")
        return name

    def enter_subsection(self, name):
        """Start a named local section."""
        self._timer.enter(self._checked_name(name))

    def leave_subsection(self, name=None):
        """Stop a named local section, defaulting to the most recently entered."""
        output = self._timer.leave("" if name is None else self._checked_name(name))
        if self._enabled and output:
            self._stream.write(output)

    @contextmanager
    def section(self, name):
        """Time a local block and stop its section on normal or exceptional exit."""
        self.enter_subsection(name)
        try:
            yield
        except BaseException:
            self._timer.leave(name)
            raise
        else:
            self.leave_subsection(name)

    def enable_output(self):
        """Resume output according to the configured frequency."""
        self._enabled = True

    def disable_output(self):
        """Silence reports while continuing to collect measurements."""
        self._enabled = False

    def reset(self):
        """Discard completed local measurements when no section is active."""
        self._timer.reset()

    def local_summary(self):
        """Return a detached mapping with local calls, CPU seconds and wall seconds."""
        return {
            name: {"calls": int(calls), "cpu_time": cpu, "wall_time": wall}
            for name, (calls, cpu, wall) in self._timer.data().items()
        }

    def summary(self):
        """Collect completed timings and write the configured summary on rank zero."""
        if self._comm is None:
            data = self.local_summary()
            if self._enabled and self._print_summary:
                self._stream.write(self._timer.summary())
            return data

        comm = _validate_communicator(self._comm)
        local = self.local_summary() if self._timer.idle() else None
        peer_data = comm.allgather(local)
        if any(peer is None for peer in peer_data):
            raise RuntimeError("finish all active timer sections on every rank first")
        data = {}
        for peer in peer_data:
            for name, timing in peer.items():
                total = data.setdefault(name, {"calls": 0, "cpu_time": 0.0, "wall_time": 0.0})
                total["calls"] += timing["calls"]
                total["cpu_time"] += timing["cpu_time"]
                total["wall_time"] = max(total["wall_time"], timing["wall_time"])
        if self._enabled and self._print_summary and self._root:
            self._write_collective_summary(data)
        return data

    def _write_collective_summary(self, data):
        columns = (
            ("cpu_time", "CPU seconds"),
            ("wall_time", "Wall seconds"),
        )
        if self._output_type is self.OutputType.cpu_times:
            tables = (columns[:1],)
        elif self._output_type is self.OutputType.wall_times:
            tables = (columns[1:],)
        elif self._output_type is self.OutputType.cpu_and_wall_times:
            tables = tuple((column,) for column in columns)
        else:
            tables = (columns,)
        for table in tables:
            header = " | ".join(label for _, label in table)
            lines = [f"Section | Calls | {header}"]
            for name, timing in sorted(data.items()):
                values = " | ".join(f"{timing[key]:.6g}" for key, _ in table)
                lines.append(f"{name} | {timing['calls']} | {values}")
            self._stream.write("\n".join(lines) + "\n")
