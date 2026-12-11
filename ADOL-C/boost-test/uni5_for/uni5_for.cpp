
/*
File for explicit testing functions from uni5_for.cpp file.
*/

#define BOOST_TEST_DYN_LINK
#include <boost/test/unit_test.hpp>

namespace tt = boost::test_tools;

#include <adolc/adolc.h>

#include "../const.h"

#include <array>
#include <numeric>
#include <vector>

BOOST_AUTO_TEST_SUITE(uni5_for)

BOOST_AUTO_TEST_CASE(FAbsOperator_ZOS_PL_Forward) {
  const auto tapeId = createNewTape();
  setCurrentTape(tapeId);
  const int dim_out = 1;
  const int dim_in = 3;

  std::array<double, dim_in> in{-2.0, 0.0, 1.5};
  std::array<adouble, dim_in> indep;
  double out[] = {0.0};

  currentTape().enableMinMaxUsingAbs();
  // ---------------------- trace on ---------------------
  // function is given by fabs(in_2 + fabs(in_1 + fabs(in_0)))
  trace_on(tapeId);

  // init independents
  for (size_t i = 0; i < in.size(); i++) {
    indep[i] <<= in[i];
  }

  // fabs(in_2 + fabs(in_1 + fabs(in_0)))
  adouble dep =
      std::accumulate(indep.begin(), indep.end(), adouble(0.0),
                      [](auto &&sum, auto &&val) { return fabs(sum + val); });

  dep >>= out[0];
  trace_off();
  currentTape().disableMinMaxUsingAbs();
  // ---------------------- trace off ---------------------

  // test outout
  double test_out =
      std::accumulate(in.begin(), in.end(), 0.0, [](double sum, double val) {
        return std::fabs(sum + val);
      });
  BOOST_TEST(out[0] == test_out, tt::tolerance(tol));

  // test num switches
  size_t num_switches = get_num_switches(tapeId);
  BOOST_TEST(num_switches == dim_in, tt::tolerance(tol));

  const int keep = 0;
  std::vector<double> switching_vec(num_switches);
  zos_pl_forward(tapeId, dim_out, dim_in, keep, in.data(), out,
                 switching_vec.data());

  // test outout of zos_pl_forward
  BOOST_TEST(out[0] == test_out, tt::tolerance(tol));

  // test switching vector
  std::vector<double> test_switching_vec(num_switches);
  test_switching_vec[0] = in[0];
  for (std::size_t i = 1; i < num_switches; ++i) {
    test_switching_vec[i] = std::fabs(test_switching_vec[i - 1]) + in[i];
  }
  BOOST_CHECK_EQUAL_COLLECTIONS(switching_vec.begin(), switching_vec.end(),
                                test_switching_vec.begin(),
                                test_switching_vec.end());
}

BOOST_AUTO_TEST_CASE(AbsOperator_ZOS_PL_Forward) {
  const auto tapeId = createNewTape();
  setCurrentTape(tapeId);
  const int dim_out = 1;
  const int dim_in = 3;

  std::array<double, dim_in> in{-2.0, 0.0, 1.5};
  std::array<adouble, dim_in> indep;
  double out[] = {0.0};

  currentTape().enableMinMaxUsingAbs();
  // ---------------------- trace on ---------------------
  // function is given by fabs(in_2 + fabs(in_1 + fabs(in_0)))
  trace_on(tapeId);

  // init independents
  for (size_t i = 0; i < in.size(); i++) {
    indep[i] <<= in[i];
  }

  // fabs(in_2 + fabs(in_1 + fabs(in_0)))
  adouble dep =
      std::accumulate(indep.begin(), indep.end(), adouble(0.0),
                      [](auto &&sum, auto &&val) { return abs(sum + val); });

  dep >>= out[0];
  trace_off();
  currentTape().disableMinMaxUsingAbs();
  // ---------------------- trace off ---------------------

  // test outout
  double test_out =
      std::accumulate(in.begin(), in.end(), 0.0, [](double sum, double val) {
        return std::abs(sum + val);
      });
  BOOST_TEST(out[0] == test_out, tt::tolerance(tol));

  // test num switches
  size_t num_switches = get_num_switches(tapeId);
  BOOST_TEST(num_switches == dim_in, tt::tolerance(tol));

  const int keep = 0;
  std::vector<double> switching_vec(num_switches);
  zos_pl_forward(tapeId, dim_out, dim_in, keep, in.data(), out,
                 switching_vec.data());

  // test outout of zos_pl_forward
  BOOST_TEST(out[0] == test_out, tt::tolerance(tol));

  // test switching vector
  std::vector<double> test_switching_vec(num_switches);
  test_switching_vec[0] = in[0];
  for (std::size_t i = 1; i < num_switches; ++i) {
    test_switching_vec[i] = std::fabs(test_switching_vec[i - 1]) + in[i];
  }
  BOOST_CHECK_EQUAL_COLLECTIONS(switching_vec.begin(), switching_vec.end(),
                                test_switching_vec.begin(),
                                test_switching_vec.end());
}

BOOST_AUTO_TEST_CASE(DivOperator_Indopro_Forward_TemporaryDenominator) {
  const auto tapeId = createNewTape();
  setCurrentTape(tapeId);

  std::array<double, 2> in{3., 1.};
  std::array<adouble, 2> indep;
  double out;

  trace_on(tapeId);
  indep[0] <<= in[0];
  indep[1] <<= in[1];
  adouble dep = indep[0] / (indep[1] + 1.);
  dep >>= out;
  trace_off();

  for (auto propagate : {indopro_forward_safe, indopro_forward_tight}) {
    unsigned *row = nullptr;
    BOOST_REQUIRE(propagate(tapeId, 1, 2, in.data(), &row) >= 0);
    BOOST_TEST(row[0] == 2u);
    if (row[0] == 2) {
      BOOST_TEST(row[1] == 0u);
      BOOST_TEST(row[2] == 1u);
    }
    delete[] row;
  }
}

BOOST_AUTO_TEST_SUITE_END()
