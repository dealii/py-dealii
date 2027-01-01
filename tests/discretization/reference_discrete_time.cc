#include <deal.II/base/discrete_time.h>

#include <iomanip>
#include <iostream>

int
main()
{
  dealii::DiscreteTime time(0., 1., 0.25);
  std::cout << std::setprecision(17);
  const auto emit = [&] {
    std::cout << time.get_start_time() << ' ' << time.get_end_time() << ' '
              << time.get_previous_time() << ' ' << time.get_current_time() << ' '
              << time.get_next_time() << ' ' << time.get_previous_step_size() << ' '
              << time.get_next_step_size() << ' ' << time.get_step_number() << ' '
              << time.is_at_start() << ' ' << time.is_at_end() << '\n';
  };
  emit();
  time.advance_time();
  emit();
  time.set_desired_next_step_size(0.3);
  emit();
  time.advance_time();
  time.set_next_step_size(0.15);
  emit();
  time.advance_time();
  time.set_next_step_size(0.29);
  emit();
  time.set_desired_next_step_size(0.29);
  emit();
  time.advance_time();
  emit();
  time.restart();
  emit();
}
