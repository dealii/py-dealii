#include "kernel.hpp"
#include "sample_data.hpp"

#include <array>
#include <cmath>
#include <iostream>

#ifdef USE_VECTORIZED_ARRAY
#  include <deal.II/base/vectorization.h>
using Number = dealii::VectorizedArray<double>;
#else
using Number = double;
#endif

int main()
{
  static_assert(dealii_ufl_kernel::input_count == sample_data::before.size());
  static_assert(dealii_ufl_kernel::output_count == 3);
#ifdef USE_VECTORIZED_ARRAY
  constexpr unsigned lanes = Number::size();
#else
  constexpr unsigned lanes = 1;
#endif
  // Two evaluations also cover both states when the SIMD width is one.
  for (unsigned step = 0; step < 2; ++step)
    {
      std::array<Number, dealii_ufl_kernel::input_count> inputs{};
      std::array<Number, dealii_ufl_kernel::output_count> outputs{};
      for (unsigned lane = 0; lane < lanes; ++lane)
        {
          const auto &data = (step + lane) % 2 ? sample_data::after : sample_data::before;
          for (unsigned i = 0; i < inputs.size(); ++i)
#ifdef USE_VECTORIZED_ARRAY
            inputs[i][lane] = data[i];
#else
            inputs[i] = data[i];
#endif
        }
      dealii_ufl_kernel::evaluate<Number>(inputs.data(), outputs.data());
      for (unsigned lane = 0; lane < lanes; ++lane)
        {
          const bool updated = (step + lane) % 2;
          const auto &expected = updated ? sample_data::expected_after : sample_data::expected_before;
          double contraction = 0;
          constexpr std::array<double, 3> test = {2, 3, 5};
          for (unsigned j = 0; j < outputs.size(); ++j)
            {
#ifdef USE_VECTORIZED_ARRAY
              const double result = outputs[j][lane];
#else
              const double result = outputs[j];
#endif
              if (!std::isfinite(result) || std::abs(result - expected[j]) > 2e-13)
                {
                  std::cerr << "Mismatch at step " << step << ", lane " << lane
                            << ", output " << j << '\n';
                  return 1;
                }
              contraction += test[j] * result;
            }
          if (std::abs(contraction - (updated ? 49.0 : 19.0)) > 2e-13)
            return 1;
        }
    }
  std::cout << "C++ "
#ifdef USE_VECTORIZED_ARRAY
            << "VectorizedArray<double>"
#else
            << "double"
#endif
            << ": " << lanes << " lane(s), contractions 19, 49: PASS\n";
}
