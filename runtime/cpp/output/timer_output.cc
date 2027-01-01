#include <deal.II/base/timer.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>

#include <algorithm>
#include <iterator>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace nb = nanobind;

namespace py_dealii
{
  namespace
  {
    class LocalTimerOutput
    {
      using Timer = dealii::TimerOutput;

    public:
      LocalTimerOutput(const bool per_call, const int output_type)
        : timer(stream, per_call ? Timer::every_call : Timer::never,
                checked_output_type(output_type))
      {}

      ~LocalTimerOutput()
      {
        // Discard abandoned sections without stopping them or writing a report.
        timer.disable_output();
        timer.reset();
      }

      void
      enter(const std::string &name)
      {
        if (std::find(active.begin(), active.end(), name) != active.end())
          throw std::invalid_argument("the timer section is already active");
        active.push_back(name);
        try
          {
            timer.enter_subsection(name);
          }
        catch (...)
          {
            active.pop_back();
            throw;
          }
      }

      std::string
      leave(const std::string &name)
      {
        if (active.empty())
          throw std::runtime_error("there is no active timer section");
        const auto section = name.empty() ? std::prev(active.end()) :
                                           std::find(active.begin(), active.end(), name);
        if (section == active.end())
          throw std::invalid_argument("the timer section is not active");
        timer.leave_subsection(*section);
        active.erase(section);
        return take_output();
      }

      bool
      idle() const
      {
        return active.empty();
      }

      std::map<std::string, std::tuple<double, double, double>>
      data() const
      {
        check_idle();
        const auto calls = timer.get_summary_data(Timer::n_calls);
        const auto cpu = timer.get_summary_data(Timer::total_cpu_time);
        const auto wall = timer.get_summary_data(Timer::total_wall_time);
        std::map<std::string, std::tuple<double, double, double>> sections;
        for (const auto &[name, count] : calls)
          sections.emplace(name, std::make_tuple(count, cpu.at(name), wall.at(name)));
        return sections;
      }

      std::string
      summary() const
      {
        check_idle();
        timer.print_summary();
        return take_output();
      }

      void
      reset()
      {
        check_idle();
        timer.reset();
      }

    private:
      static Timer::OutputType
      checked_output_type(const int value)
      {
        switch (value)
          {
            case 0: return Timer::cpu_times;
            case 1: return Timer::wall_times;
            case 2: return Timer::cpu_and_wall_times;
            case 3: return Timer::cpu_and_wall_times_grouped;
            default: throw std::invalid_argument("invalid timer output type");
          }
      }

      void
      check_idle() const
      {
        if (!idle())
          throw std::runtime_error("finish all active timer sections first");
      }

      std::string
      take_output() const
      {
        auto output = stream.str();
        stream.str("");
        stream.clear();
        return output;
      }

      mutable std::ostringstream stream;
      Timer timer;
      std::vector<std::string> active;
    };
  }

  void
  register_timer_output(nb::module_ &module)
  {
    nb::class_<LocalTimerOutput>(module, "_TimerOutput")
      .def(nb::init<bool, int>())
      .def("enter", &LocalTimerOutput::enter)
      .def("leave", &LocalTimerOutput::leave)
      .def("idle", &LocalTimerOutput::idle)
      .def("data", &LocalTimerOutput::data)
      .def("summary", &LocalTimerOutput::summary)
      .def("reset", &LocalTimerOutput::reset);
  }
}
