"""Timer sections can differ across ranks, including empty participants."""

from io import StringIO
from math import isfinite


def exercise_timer(d, world):
    # Reverse rank order to distinguish communicator rank zero from world rank zero.
    comm = world.Split(color=0, key=-world.rank)
    try:
        stream = StringIO()
        context = d.Dimensions(3, comm=comm)
        timer = context.TimerOutput(
            stream=stream,
            output_type=d.TimerOutput.OutputType.cpu_and_wall_times_grouped,
        )
        if comm.rank == 0:
            try:
                with timer.section("root"):
                    raise LookupError("original")
            except LookupError as error:
                assert str(error) == "original"
        expected = comm.bcast(timer.local_summary() if comm.rank == 0 else None)
        assert timer.summary() == expected
        assert bool(stream.getvalue()) == (comm.rank == 0)
        if comm.rank == 0:
            assert "CPU seconds" in stream.getvalue()
            assert "Wall seconds" in stream.getvalue()

        timer.reset()
        with timer.section("all"):
            pass
        local = timer.local_summary()["all"]
        per_rank = comm.allgather(local)
        timing = timer.summary()["all"]
        assert timing["calls"] == comm.size
        assert timing["cpu_time"] == sum(entry["cpu_time"] for entry in per_rank)
        assert timing["wall_time"] == max(entry["wall_time"] for entry in per_rank)
        assert all(isfinite(timing[key]) and timing[key] >= 0 for key in ("cpu_time", "wall_time"))

        timer.disable_output()
        before = stream.getvalue()
        if comm.rank == 0:
            timer.enter_subsection("unfinished")
        try:
            timer.summary()
        except RuntimeError as error:
            assert "every rank" in str(error)
        else:
            raise AssertionError("collective summary accepted an active section")
        if comm.rank == 0:
            timer.leave_subsection()
        assert timer.summary()["unfinished"]["calls"] == 1
        assert stream.getvalue() == before

        # A serial override can run on a single rank of the context.
        if comm.rank == 0:
            local_timer = context.TimerOutput(comm=None, stream=StringIO())
            assert local_timer.summary() == {}
    finally:
        comm.Free()
