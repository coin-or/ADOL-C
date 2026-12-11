#define BOOST_TEST_DYN_LINK
#include <boost/test/unit_test.hpp>

#include "../const.h"
#include <adolc/adolc.h>
#include <array>

namespace tt = boost::test_tools;

using ADOLC::Identity;
using ADOLC::Matrix;

BOOST_AUTO_TEST_SUITE(pow_reflexive)

/***************************************************************/
/* Regression test for reflexive pow() recording               */
/* Drivers used: hess_mat (hov_wk_forward + hos_ov_reverse)    */
/***************************************************************/

/* The move-semantics overload pow(adouble&&, double) reuses the
 * argument's tape location as the result location, i.e. it records
 * the operation with arg == res.  The higher-order reverse sweep
 * therefore has to handle a reflexive pow operation.
 *
 * For a base of zero and an exponent of exactly one, the reverse
 * pow_op used to contain
 *
 *     Aarg[i] += Ares[i];
 *     Ares[i] = 0.0;
 *
 * When arg and res alias, Aarg and Ares point to the same row: the
 * coefficient is doubled and then immediately erased, so the adjoint
 * of the operation is lost.  For the Hessian (k = 2) this removes the
 * second-order contribution of the operation, and the Hessian comes
 * out as zero instead of the expected value.
 *
 * Tested function: y = pow(x*x, 1) = x*x
 * Second derivative: 2 (independently of x)
 *
 * The evaluation point is x = 0 so that the base x*x is zero and the
 * reverse sweep takes the zero-base/integer-exponent branch.
 *
 * The lvalue overload pow(const adouble&, double) allocates a fresh
 * result location (arg != res) and is not affected; it is kept as a
 * control.
 */

BOOST_AUTO_TEST_CASE(PowOne_Lvalue_Hessian) {
  const auto tapeId = createNewTape();
  setCurrentTape(tapeId);

  trace_on(tapeId);
  adouble x;
  x <<= 0.0;
  adouble t = x * x;
  adouble y = pow(t, 1.0); // lvalue overload: arg != res
  double value;
  y >>= value;
  trace_off();

  BOOST_TEST(value == 0.0, tt::tolerance(tol));

  const std::array<double, 1> point{0.0};
  Matrix<double> H(1, 1);
  BOOST_REQUIRE(hess_mat(tapeId, 1, 1, point, Identity<double>(1), H) >= 0);
  BOOST_TEST(H[0][0] == 2.0, tt::tolerance(tol));
}

BOOST_AUTO_TEST_CASE(PowOne_Rvalue_Hessian) {
  const auto tapeId = createNewTape();
  setCurrentTape(tapeId);

  trace_on(tapeId);
  adouble x;
  x <<= 0.0;
  adouble t = x * x;
  adouble y = pow(1.0 * t, 1.0); // rvalue overload: arg == res
  double value;
  y >>= value;
  trace_off();

  BOOST_TEST(value == 0.0, tt::tolerance(tol));

  const std::array<double, 1> point{0.0};
  Matrix<double> H(1, 1);
  BOOST_REQUIRE(hess_mat(tapeId, 1, 1, point, Identity<double>(1), H) >= 0);
  BOOST_TEST(H[0][0] == 2.0, tt::tolerance(tol));
}

BOOST_AUTO_TEST_SUITE_END()
