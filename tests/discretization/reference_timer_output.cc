#include <deal.II/base/timer.h>

#include <cmath>
#include <iostream>
#include <sstream>

int
main()
{
  using Timer = dealii::TimerOutput;
  std::ostringstream stream;
  Timer timer(stream, Timer::never, Timer::cpu_and_wall_times);
  {
    Timer::Scope outer(timer, "outer");
    Timer::Scope inner(timer, "inner");
  }
  {
    Timer::Scope inner(timer, "inner");
  }
  const auto cpu = timer.get_summary_data(Timer::total_cpu_time);
  const auto wall = timer.get_summary_data(Timer::total_wall_time);
  for (const auto &[name, count] : timer.get_summary_data(Timer::n_calls))
    {
      if (!std::isfinite(cpu.at(name)) || cpu.at(name) < 0 ||
          !std::isfinite(wall.at(name)) || wall.at(name) < 0)
        return 1;
      std::cout << name << ' ' << count << '\n';
    }
}
