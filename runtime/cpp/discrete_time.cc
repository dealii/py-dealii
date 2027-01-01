#include <deal.II/base/discrete_time.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/unique_ptr.h>

#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>

namespace nb = nanobind;

namespace py_dealii
{
  namespace
  {
    using Time = dealii::DiscreteTime;

    void
    check_requested_step(const double step)
    {
      if (!std::isfinite(step) || step <= 0.)
        throw std::invalid_argument("the time step must be positive and finite");
    }

    void
    check_next_step(const Time &time, const bool require_progress)
    {
      if (!std::isfinite(time.get_next_step_size()))
        throw std::invalid_argument("the actual time step is outside the finite range");
      if (require_progress && !time.is_at_end() &&
          time.get_next_time() <= time.get_current_time())
        throw std::invalid_argument("the time step is too small to advance the current time");
    }

    std::unique_ptr<Time>
    make_time(const double start, const double end, const double initial_step)
    {
      if (!std::isfinite(start) || !std::isfinite(end) || end < start)
        throw std::invalid_argument("the time interval needs finite endpoints with end >= start");
      if (!std::isfinite(initial_step) || initial_step < 0.)
        throw std::invalid_argument("the initial time step must be nonnegative and finite");
      auto time = std::make_unique<Time>(start, end, initial_step);
      check_next_step(*time, initial_step > 0.);
      return time;
    }

    void
    set_desired_step(Time &time, const double step)
    {
      check_requested_step(step);
      auto candidate = time;
      candidate.set_desired_next_step_size(step);
      check_next_step(candidate, true);
      time = candidate;
    }

    void
    set_actual_step(Time &time, const double step)
    {
      check_requested_step(step);
      const double next = time.get_current_time() + step;
      if (time.is_at_end() || next > time.get_end_time())
        throw std::invalid_argument("the next time cannot exceed the end time");
      if (next <= time.get_current_time())
        throw std::invalid_argument("the time step is too small to advance the current time");
      auto candidate = time;
      candidate.set_next_step_size(step);
      check_next_step(candidate, true);
      time = candidate;
    }

    void
    advance(Time &time)
    {
      if (time.is_at_end())
        throw std::runtime_error("cannot advance at the end time");
      if (time.get_next_step_size() <= 0.)
        throw std::runtime_error("set a positive next time step before advancing");
      if (time.get_step_number() == std::numeric_limits<unsigned int>::max())
        throw std::overflow_error("the time step number is outside the native range");
      auto candidate = time;
      candidate.advance_time();
      check_next_step(candidate, false);
      time = candidate;
    }
  } // namespace

  void
  register_discrete_time(nb::module_ &module)
  {
    using namespace nb::literals;
    nb::class_<Time>(module, "DiscreteTime", "Native clock for variable time steps.")
      .def(nb::new_(&make_time), "start_time"_a, "end_time"_a, "desired_start_step_size"_a = 0.)
      .def("get_start_time", &Time::get_start_time)
      .def("get_end_time", &Time::get_end_time)
      .def("get_current_time", &Time::get_current_time)
      .def("get_next_time", &Time::get_next_time)
      .def("get_previous_time", &Time::get_previous_time)
      .def("get_next_step_size", &Time::get_next_step_size)
      .def("get_previous_step_size", &Time::get_previous_step_size)
      .def("get_step_number", &Time::get_step_number)
      .def("is_at_start", &Time::is_at_start)
      .def("is_at_end", &Time::is_at_end)
      .def("set_desired_next_step_size", &set_desired_step, "time_step_size"_a)
      .def("set_next_step_size", &set_actual_step, "time_step_size"_a)
      .def("advance_time", &advance)
      .def("restart", &Time::restart)
      .def_prop_ro("start", &Time::get_start_time)
      .def_prop_ro("end", &Time::get_end_time)
      .def_prop_ro("current", &Time::get_current_time)
      .def_prop_ro("next", &Time::get_next_time)
      .def_prop_ro("previous", &Time::get_previous_time)
      .def_prop_rw("dt", &Time::get_next_step_size, &set_desired_step,
                   "Read the actual next step size or assign a desired next step size.")
      .def_prop_ro("previous_dt", &Time::get_previous_step_size)
      .def_prop_ro("step", &Time::get_step_number)
      .def_prop_ro("at_start", &Time::is_at_start)
      .def_prop_ro("at_end", &Time::is_at_end);
  }
} // namespace py_dealii
