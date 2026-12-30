#include "kernel.hpp"

#include <cfenv>
#include <cmath>
#include <iostream>

#ifdef USE_VECTORIZED_ARRAY
#  include <deal.II/base/vectorization.h>
#endif

template <typename Number>
int check()
{
  constexpr bool scalar = std::is_arithmetic_v<Number>;
  constexpr unsigned lanes = [] {
    if constexpr (scalar)
      return 1U;
    else
      return Number::size();
  }();

  auto lane = [](Number &value, unsigned i) -> double & {
    if constexpr (scalar)
      return value;
    else
      return value[i];
  };
  for (unsigned step = 0; step < 2; ++step)
    {
      Number input, output;
      for (unsigned i = 0; i < lanes; ++i)
        lane(input, i) = (i + step) % 2 ? 1.0 : -1.0;
      std::feclearexcept(FE_ALL_EXCEPT);
      dealii_ufl_kernel::evaluate(&input, &output);
      if (std::fetestexcept(FE_INVALID | FE_DIVBYZERO))
        return 1;
      for (unsigned i = 0; i < lanes; ++i)
        {
          const double expected = (i + step) % 2 ? 0.0 : 0.5;
          if (!std::isfinite(lane(output, i)) || lane(output, i) != expected)
            return 2;
        }
    }
  std::cout << "Checked lazy conditional with " << lanes << " lane(s)\n";
  return 0;
}

int main()
{
#ifdef USE_VECTORIZED_ARRAY
  return check<dealii::VectorizedArray<double>>();
#else
  return check<double>();
#endif
}
