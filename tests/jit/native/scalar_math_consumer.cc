#include <deal.II/base/vectorization.h>
#include "scalar_math_kernel.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <string_view>

int main()
{
  using Number = dealii::VectorizedArray<double>;
  static_assert(dealii_ufl_kernel::input_count == 1);
  static_assert(dealii_ufl_kernel::output_count == 14);
  Number input;
  for (unsigned int lane = 0; lane < Number::size(); ++lane)
    input[lane] = lane % 2 == 0 ? -.75 : .625;
  std::array<Number, dealii_ufl_kernel::output_count> output;
  dealii_ufl_kernel::evaluate(&input, output.data());
  for (unsigned int lane = 0; lane < Number::size(); ++lane)
    {
      const auto x = input[lane];
      const auto p = 1.5 * x;
      const auto derivative = 1.5 * (std::cos(p) - std::sin(p) + 1. / (1. + p * p)
                                     + .5 / std::sqrt(p + 2.) + std::sinh(p));
      const std::array<double, dealii_ufl_kernel::output_count> expected = {
        std::sin(x), std::cos(x), std::tan(x), std::asin(x), std::acos(x), std::atan(x),
        std::sinh(x), std::cosh(x), std::tanh(x), std::exp(x), std::log(1. + x),
        std::sqrt(1. + x), std::pow(1. + x, 2. + x), derivative,
      };
      for (unsigned int i = 0; i < expected.size(); ++i)
        if (!std::isfinite(output[i][lane]) || std::abs(output[i][lane] - expected[i]) > 2e-14)
          {
            std::cerr << "Math output " << i << " disagrees in lane " << lane << '\n';
            return 1;
          }
    }

  const double invalid = 1.25;
  std::array<double, dealii_ufl_kernel::output_count> checked_output;
  const auto failure = dealii_ufl_kernel::evaluate_diagnosed(&invalid, checked_output.data());
  if (!failure.operation || std::string_view(failure.operation) != "asin outside [-1, 1]"
      || failure.value != invalid)
    return 2;
}
