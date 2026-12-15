#include "../const.h"
#include <adolc/adolc.h>
#include <algorithm>
#include <array>
#include <boost/test/unit_test.hpp>
#include <limits>
#include <vector>

namespace tt = boost::test_tools;

BOOST_AUTO_TEST_SUITE(AbsNormalFormTest)

static_assert(ADOLC::AbsNormalFormType<ADOLC::AbsNormalForm>);

namespace {

template <typename ActualContainer, typename ExpectedContainer>
void checkCloseContainer(const ActualContainer &actual,
                         const ExpectedContainer &expected,
                         const char *containerName) {
  BOOST_REQUIRE_EQUAL(actual.size(), expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    BOOST_TEST_CONTEXT(containerName << "[" << i << "]") {
      BOOST_TEST(actual[i] == expected[i], tt::tolerance(tol));
    }
  }
}

template <size_t Rows, size_t Cols>
void checkCloseMatrix(
    double **actual, const std::array<std::array<double, Cols>, Rows> &expected,
    const char *matrixName) {
  for (size_t row = 0; row < Rows; ++row) {
    for (size_t col = 0; col < Cols; ++col) {
      BOOST_TEST_CONTEXT(matrixName << "(" << row << "," << col << ")") {
        BOOST_TEST(actual[row][col] == expected[row][col], tt::tolerance(tol));
      }
    }
  }
}

std::vector<double *> makeRowPointers(std::vector<double> &storage, size_t rows,
                                      size_t cols) {
  std::vector<double *> matrix(rows);
  for (size_t row = 0; row < rows; ++row) {
    matrix[row] = storage.data() + row * cols;
  }
  return matrix;
}

struct SimpleAbsProblem {
  static constexpr size_t dimIn = 2;
  static constexpr size_t dimOut = 1;

  short tapeId{-1};
  std::array<double, dimIn> x = {1.0, -2.0};
  std::array<double, dimOut> y{};

  size_t numSwitches{0};

  SimpleAbsProblem() : tapeId(createNewTape()) {}
};

void taping(SimpleAbsProblem &problem) {
  setCurrentTape(problem.tapeId);
  currentTape().enableMinMaxUsingAbs();
  trace_on(problem.tapeId);

  std::vector<adouble> ax(SimpleAbsProblem::dimIn);
  std::vector<adouble> ay(SimpleAbsProblem::dimOut);

  for (int i = 0; i < SimpleAbsProblem::dimIn; i++) {
    ax[i] <<= problem.x[i];
  }

  const auto z1 = fabs(ax[0]);
  const auto z2 = fabs(ax[1]);
  ay[0] = ax[0] + ax[1] - z1 - z2;

  ay[0] >>= problem.y[0];
  trace_off();

  problem.numSwitches = get_num_switches(problem.tapeId);
  BOOST_TEST(problem.numSwitches == 2);
}

void checkAbsNormal(SimpleAbsProblem &problem) {
  std::vector<double> y(problem.dimOut,
                        std::numeric_limits<double>::quiet_NaN());
  std::vector<double> z(problem.numSwitches);
  std::vector<double> cz(problem.numSwitches,
                         std::numeric_limits<double>::quiet_NaN());
  std::vector<double> cy(problem.dimOut,
                         std::numeric_limits<double>::quiet_NaN());

  std::vector<double> yStorage(problem.dimOut * problem.dimIn);
  auto Y = makeRowPointers(yStorage, problem.dimOut, problem.dimIn);

  std::vector<double> jStorage(problem.dimOut * problem.numSwitches);
  auto J = makeRowPointers(jStorage, problem.dimOut, problem.numSwitches);

  std::vector<double> zStorage(problem.numSwitches * problem.dimIn);
  auto Z = makeRowPointers(zStorage, problem.numSwitches, problem.dimIn);

  std::vector<double> lStorage(problem.numSwitches * problem.numSwitches);
  auto L = makeRowPointers(lStorage, problem.numSwitches, problem.numSwitches);

  const int rc = abs_normal(problem.tapeId, problem.dimOut, problem.dimIn,
                            problem.numSwitches, problem.x.data(), y.data(),
                            z.data(), Y.data(), J.data(), Z.data(), L.data());

  BOOST_TEST(rc == 0);
  checkCloseContainer(y, std::array<double, 1>{-4.0}, "y");
  checkCloseContainer(z, std::array<double, 2>{1.0, -2.0}, "z");
  checkCloseMatrix(
      L.data(), std::array<std::array<double, 2>, 2>{{{0.0, 0.0}, {0.0, 0.0}}},
      "L");
  checkCloseMatrix(
      Z.data(), std::array<std::array<double, 2>, 2>{{{1.0, 0.0}, {0.0, 1.0}}},
      "Z");
  checkCloseMatrix(Y.data(), std::array<std::array<double, 2>, 1>{{{1.0, 1.0}}},
                   "Y");
  checkCloseMatrix(J.data(),
                   std::array<std::array<double, 2>, 1>{{{-1.0, -1.0}}}, "J");
}

struct NestedAbsProblem {
  static constexpr size_t dimIn = 2;
  static constexpr size_t dimOut = 1;

  short tapeId{-1};
  std::array<double, dimIn> x = {-1.3, 21.3};
  std::array<double, dimOut> y{};

  size_t numSwitches{0};

  NestedAbsProblem() : tapeId(createNewTape()) {}
};

void taping(NestedAbsProblem &problem) {
  setCurrentTape(problem.tapeId);
  currentTape().enableMinMaxUsingAbs();
  trace_on(problem.tapeId);

  adouble a;
  adouble b;
  a <<= problem.x[0];
  b <<= problem.x[1];

  const auto z1 = abs(a);
  const auto z2 = abs(z1 - b);
  auto f = z1 + z2 - abs(z1 - z2);

  f >>= problem.y[0];
  trace_off();

  problem.numSwitches = get_num_switches(problem.tapeId);
  BOOST_TEST(problem.numSwitches == 3);
}

constexpr std::array<std::array<double, 4>, 6> kNestedWeights = {
    {{1.0, 0.0, 0.0, 0.0},
     {0.0, 1.0, 0.0, 0.0},
     {0.0, 0.0, 1.0, 0.0},
     {0.0, 0.0, 0.0, 1.0},
     {0.0, 0.0, 1.0, 1.0},
     {1.0, 1.0, 2.0, 1.0}}};

constexpr std::array<std::array<double, 5>, 6> kNestedExpectedRows = {
    {{0.0, 0.0, 1.0, 1.0, -1.0},
     {1.0, 0.0, 0.0, 0.0, 0.0},
     {0.0, -1.0, 1.0, 0.0, 0.0},
     {0.0, 0.0, 1.0, -1.0, 0.0},
     {0.0, -1.0, 2.0, -1.0, 0.0},
     {1.0, -2.0, 4.0, 0.0, -1.0}}};

void checkReducedMatchesFull(const ADOLC::ReducedAbsNormalForm &reduced,
                             const ADOLC::AbsNormalForm &full,
                             const std::vector<size_t> &kept) {
  const auto rd = reduced.dims();
  const auto fd = full.dims();
  BOOST_TEST(rd.m == fd.m);
  BOOST_TEST(rd.n == fd.n);
  BOOST_TEST(rd.s == kept.size());
  BOOST_TEST(rd.s_full == fd.s);

  checkCloseContainer(reduced.y, full.y, "y");
  checkCloseContainer(reduced.cy, full.cy, "cy");
  checkCloseContainer(reduced.z_full, full.z, "z_full");

  std::vector<double> z(kept.size());
  std::vector<double> cz(kept.size());
  for (size_t i = 0; i < kept.size(); ++i) {
    z[i] = full.z[kept[i]];
    cz[i] = full.cz[kept[i]];
  }
  checkCloseContainer(reduced.z, z, "z");
  checkCloseContainer(reduced.cz, cz, "cz");

  for (size_t row = 0; row < rd.m; ++row)
    for (size_t col = 0; col < rd.n; ++col)
      BOOST_TEST(reduced.Y[row][col] == full.Y[row][col], tt::tolerance(tol));

  for (size_t row = 0; row < rd.m; ++row)
    for (size_t col = 0; col < rd.s; ++col)
      BOOST_TEST(reduced.J[row][col] == full.J[row][kept[col]],
                 tt::tolerance(tol));

  for (size_t row = 0; row < rd.s; ++row)
    for (size_t col = 0; col < rd.n; ++col)
      BOOST_TEST(reduced.Z[row][col] == full.Z[kept[row]][col],
                 tt::tolerance(tol));

  for (size_t row = 0; row < rd.s; ++row)
    for (size_t col = 0; col < rd.s; ++col)
      BOOST_TEST(reduced.L[row][col] == full.L[kept[row]][kept[col]],
                 tt::tolerance(tol));
}

} // namespace

BOOST_AUTO_TEST_CASE(AbsNormalForm) {
  SimpleAbsProblem problem{};
  taping(problem);
  checkAbsNormal(problem);
}

BOOST_AUTO_TEST_CASE(AbsNormalForm_NestedAbsForwardAndMatrices) {
  NestedAbsProblem problem{};
  taping(problem);

  std::vector<double> y(problem.dimOut,
                        std::numeric_limits<double>::quiet_NaN());
  std::vector<double> z(problem.numSwitches);
  std::vector<double> cz(problem.numSwitches,
                         std::numeric_limits<double>::quiet_NaN());
  std::vector<double> cy(problem.dimOut,
                         std::numeric_limits<double>::quiet_NaN());

  std::vector<double> yStorage(problem.dimOut * problem.dimIn);
  auto Y = makeRowPointers(yStorage, problem.dimOut, problem.dimIn);

  std::vector<double> jStorage(problem.dimOut * problem.numSwitches);
  auto J = makeRowPointers(jStorage, problem.dimOut, problem.numSwitches);

  std::vector<double> zStorage(problem.numSwitches * problem.dimIn);
  auto Z = makeRowPointers(zStorage, problem.numSwitches, problem.dimIn);

  std::vector<double> lStorage(problem.numSwitches * problem.numSwitches);
  auto L = makeRowPointers(lStorage, problem.numSwitches, problem.numSwitches);

  const int rc = abs_normal(problem.tapeId, problem.dimOut, problem.dimIn,
                            problem.numSwitches, problem.x.data(), y.data(),
                            z.data(), Y.data(), J.data(), Z.data(), L.data());

  BOOST_TEST(rc == 0);
  checkCloseContainer(y, std::array<double, 1>{2.6}, "y");
  checkCloseContainer(z, std::array<double, 3>{-1.3, -20.0, -18.7}, "z");
  checkCloseMatrix(Z.data(),
                   std::array<std::array<double, 2>, 3>{
                       {{1.0, 0.0}, {0.0, -1.0}, {0.0, 0.0}}},
                   "Z");
  checkCloseMatrix(L.data(),
                   std::array<std::array<double, 3>, 3>{
                       {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {1.0, -1.0, 0.0}}},
                   "L");
  checkCloseMatrix(Y.data(), std::array<std::array<double, 2>, 1>{{{0.0, 0.0}}},
                   "Y");
  checkCloseMatrix(
      J.data(), std::array<std::array<double, 3>, 1>{{{1.0, 1.0, -1.0}}}, "J");
}

BOOST_AUTO_TEST_CASE(FosPlReverse_BasisWeightsReturnExtendedJacobianRows) {
  NestedAbsProblem problem{};
  taping(problem);

  std::vector<double> z(problem.numSwitches);
  zos_pl_forward(problem.tapeId, problem.dimOut, problem.dimIn, 1,
                 problem.x.data(), problem.y.data(), z.data());

  std::vector<double> weights(problem.dimOut + problem.numSwitches, 0.0);
  std::vector<double> result(problem.dimIn + problem.numSwitches, 0.0);

  for (size_t row = 0; row < 4; ++row) {
    std::copy(kNestedWeights[row].begin(), kNestedWeights[row].end(),
              weights.begin());
    std::fill(result.begin(), result.end(), 0.0);

    const int rc = fos_pl_reverse(problem.tapeId, problem.dimOut, problem.dimIn,
                                  problem.numSwitches, weights.data(),
                                  weights.data() + problem.dimOut,
                                  result.data(), result.data() + problem.dimIn);

    BOOST_TEST(rc >= 0);
    checkCloseContainer(result, kNestedExpectedRows[row], "row");
  }
}

BOOST_AUTO_TEST_CASE(FosPlReverse_CombinesSwitchRowWeightsLinearly) {
  NestedAbsProblem problem{};
  taping(problem);

  std::vector<double> z(problem.numSwitches);
  zos_pl_forward(problem.tapeId, problem.dimOut, problem.dimIn, 1,
                 problem.x.data(), problem.y.data(), z.data());

  std::vector<double> weights(problem.dimOut + problem.numSwitches, 0.0);
  std::vector<double> result(problem.dimIn + problem.numSwitches, 0.0);
  std::copy(kNestedWeights[4].begin(), kNestedWeights[4].end(),
            weights.begin());

  const int rc = fos_pl_reverse(problem.tapeId, problem.dimOut, problem.dimIn,
                                problem.numSwitches, weights.data(),
                                weights.data() + problem.dimOut, result.data(),
                                result.data() + problem.dimIn);

  BOOST_TEST(rc >= 0);
  checkCloseContainer(result, kNestedExpectedRows[4], "weighted_result");
}

BOOST_AUTO_TEST_CASE(FovPlReverse_MultipleWeightsReturnExpectedRows) {
  NestedAbsProblem problem{};
  taping(problem);

  std::vector<double> z(problem.numSwitches);
  zos_pl_forward(problem.tapeId, problem.dimOut, problem.dimIn, 1,
                 problem.x.data(), problem.y.data(), z.data());

  std::vector<double> weightsStorage(
      kNestedWeights.size() * (problem.dimOut + problem.numSwitches), 0.0);
  auto weights = makeRowPointers(weightsStorage, kNestedWeights.size(),
                                 problem.dimOut + problem.numSwitches);

  for (size_t row = 0; row < kNestedWeights.size(); ++row) {
    std::copy(kNestedWeights[row].begin(), kNestedWeights[row].end(),
              weights[row]);
  }

  std::vector<double> resultStorage(
      kNestedWeights.size() * (problem.dimIn + problem.numSwitches), 0.0);
  auto results = makeRowPointers(resultStorage, kNestedWeights.size(),
                                 problem.dimIn + problem.numSwitches);

  std::vector<double *> weightsSwitch(kNestedWeights.size());
  std::vector<double *> resultsSwitch(kNestedWeights.size());

  for (int i = 0; i < kNestedWeights.size(); i++) {
    resultsSwitch[i] = results[i] + problem.dimIn;
    weightsSwitch[i] = weights[i] + problem.dimOut;
  }

  const int rc = fov_pl_reverse(
      problem.tapeId, problem.dimOut, problem.dimIn, problem.numSwitches,
      static_cast<int>(kNestedWeights.size()), weights.data(),
      weightsSwitch.data(), results.data(), resultsSwitch.data());

  BOOST_TEST(rc >= 0);
  checkCloseMatrix(results.data(), kNestedExpectedRows, "fov_pl_reverse");
}

BOOST_AUTO_TEST_CASE(AbsNormalForm_Struct) {
  using ADOLC::AbsNormalForm;
  using ADOLC::DenseShape;
  SimpleAbsProblem problem{};
  taping(problem);

  AbsNormalForm anf{
      {SimpleAbsProblem::dimOut, SimpleAbsProblem::dimIn, problem.numSwitches}};

  const int rc = ADOLC::abs_normal(problem.tapeId, problem.x, anf);

  BOOST_TEST(rc == 0);
  checkCloseContainer(anf.y, std::array<double, 1>{-4.0}, "y");
  checkCloseContainer(anf.z, std::array<double, 2>{1.0, -2.0}, "z");
  checkCloseContainer(anf.cz, std::array<double, 2>{1.0, -2.0}, "cz");
  checkCloseContainer(anf.cy, std::array<double, 1>{-1.0}, "cy");

  checkCloseMatrix(
      anf.L.data(),
      std::array<std::array<double, 2>, 2>{{{0.0, 0.0}, {0.0, 0.0}}}, "L");
  checkCloseMatrix(
      anf.Z.data(),
      std::array<std::array<double, 2>, 2>{{{1.0, 0.0}, {0.0, 1.0}}}, "Z");
  checkCloseMatrix(anf.Y.data(),
                   std::array<std::array<double, 2>, 1>{{{1.0, 1.0}}}, "Y");
  checkCloseMatrix(anf.J.data(),
                   std::array<std::array<double, 2>, 1>{{{-1.0, -1.0}}}, "J");
}

BOOST_AUTO_TEST_CASE(AbsNormalForm_Struct_FromTape) {
  SimpleAbsProblem problem{};
  taping(problem);

  auto anf = ADOLC::AbsNormalForm::fromTape(problem.tapeId);

  BOOST_TEST(anf.dims().m == SimpleAbsProblem::dimOut);
  BOOST_TEST(anf.dims().n == SimpleAbsProblem::dimIn);
  BOOST_TEST(anf.dims().s == problem.numSwitches);

  const int rc = ADOLC::abs_normal(problem.tapeId, problem.x, anf);

  BOOST_TEST(rc == 0);
  checkCloseContainer(anf.y, std::array<double, 1>{-4.0}, "y");
  checkCloseContainer(anf.z, std::array<double, 2>{1.0, -2.0}, "z");
}

BOOST_AUTO_TEST_CASE(AbsNormalForm_Struct_MoveSemantics) {
  SimpleAbsProblem problem{};
  taping(problem);

  auto originalANF = ADOLC::AbsNormalForm::fromTape(problem.tapeId);
  ADOLC::abs_normal(problem.tapeId, problem.x, originalANF);

  // test for move constructor
  ADOLC::AbsNormalForm movedANF(std::move(originalANF));

  // test for move assignment
  ADOLC::AbsNormalForm assignedANF;
  assignedANF = std::move(movedANF);
  checkCloseContainer(assignedANF.y, std::array<double, 1>{-4.0}, "y_moved");

  checkCloseMatrix(
      assignedANF.L.data(),
      std::array<std::array<double, 2>, 2>{{{0.0, 0.0}, {0.0, 0.0}}}, "L");
  checkCloseMatrix(
      assignedANF.Z.data(),
      std::array<std::array<double, 2>, 2>{{{1.0, 0.0}, {0.0, 1.0}}}, "Z");
  checkCloseMatrix(assignedANF.Y.data(),
                   std::array<std::array<double, 2>, 1>{{{1.0, 1.0}}}, "Y");
  checkCloseMatrix(assignedANF.J.data(),
                   std::array<std::array<double, 2>, 1>{{{-1.0, -1.0}}}, "J");
}

BOOST_AUTO_TEST_CASE(AbsNormalForm_Struct_ClearAndResize) {
  using ADOLC::AbsNormalForm;
  using ADOLC::DenseShape;
  AbsNormalForm anf{{1, 2, 1}};

  anf.y[0] = 5.0;
  anf.z[0] = -3.0;
  anf.cy[0] = 7.0;
  anf.cz[0] = 11.0;

  BOOST_TEST(!anf.empty());
  BOOST_TEST(anf.dims().m == 1);
  BOOST_TEST(anf.dims().n == 2);
  BOOST_TEST(anf.dims().s == 1);

  anf.resize(ADOLC::DenseShape{2, 2, 2});

  BOOST_TEST(anf.dims().m == 2);
  BOOST_TEST(anf.dims().n == 2);
  BOOST_TEST(anf.dims().s == 2);
  BOOST_TEST(anf.y.size() == 2);
  BOOST_TEST(anf.z.size() == 2);
  BOOST_TEST(anf.cy.size() == 2);
  BOOST_TEST(anf.cz.size() == 2);
  BOOST_TEST(anf.y[0] == 5.0);
  BOOST_TEST(anf.z[0] == -3.0);
  BOOST_TEST(anf.cy[0] == 7.0);
  BOOST_TEST(anf.cz[0] == 11.0);
  BOOST_TEST(anf.y[1] == 0.0);
  BOOST_TEST(anf.z[1] == 0.0);
  BOOST_TEST(anf.cy[1] == 0.0);
  BOOST_TEST(anf.cz[1] == 0.0);

  anf.clear();

  BOOST_TEST(anf.empty());
  BOOST_TEST(anf.dims().m == 0);
  BOOST_TEST(anf.dims().n == 0);
  BOOST_TEST(anf.dims().s == 0);
  BOOST_TEST(anf.Y.empty());
  BOOST_TEST(anf.J.empty());
  BOOST_TEST(anf.Z.empty());
  BOOST_TEST(anf.L.empty());
  BOOST_TEST(anf.Y_storage.empty());
  BOOST_TEST(anf.J_storage.empty());
  BOOST_TEST(anf.Z_storage.empty());
  BOOST_TEST(anf.L_storage.empty());
  BOOST_TEST(anf.y.empty());
  BOOST_TEST(anf.z.empty());
  BOOST_TEST(anf.cy.empty());
  BOOST_TEST(anf.cz.empty());
}

BOOST_AUTO_TEST_CASE(ReducedAbsNormalForm_NestedAbs) {
  NestedAbsProblem problem{};
  taping(problem);

  auto anf = ADOLC::ReducedAbsNormalForm::fromTape(problem.tapeId);

  std::vector<double> x_vec(problem.x.begin(), problem.x.end());

  auto callback = [](std::span<const double> x, std::span<const double> y,
                     std::span<const double> z) -> std::vector<bool> {
    std::vector<bool> active(z.size(), false);
    if (!active.empty()) {
      active[0] = true;
    }
    return active;
  };

  const int rc =
      ADOLC::abs_normal_reduced(problem.tapeId, x_vec, anf, callback);

  BOOST_TEST(rc == 0);
  BOOST_TEST(anf.dims().m == problem.dimOut);
  BOOST_TEST(anf.dims().n == problem.dimIn);
  BOOST_TEST(anf.dims().s == 1);
  BOOST_TEST(anf.dims().s_full == problem.numSwitches);

  BOOST_TEST(anf.cy.size() == problem.dimOut);
  BOOST_TEST(anf.cz.size() == 1);

  checkCloseMatrix(anf.Z.data(),
                   std::array<std::array<double, 2>, 1>{{{1.0, 0.0}}}, "Z");

  checkCloseMatrix(anf.L.data(), std::array<std::array<double, 1>, 1>{{{0.0}}},
                   "L");

  checkCloseMatrix(anf.Y.data(),
                   std::array<std::array<double, 2>, 1>{{{0.0, 0.0}}}, "Y");

  checkCloseMatrix(anf.J.data(), std::array<std::array<double, 1>, 1>{{{2.0}}},
                   "J");
}

BOOST_AUTO_TEST_CASE(ReducedAbsNormalForm_CallbackArguments) {
  NestedAbsProblem problem{};
  taping(problem);

  auto anf = ADOLC::ReducedAbsNormalForm::fromTape(problem.tapeId);
  std::vector<double> x_vec(problem.x.begin(), problem.x.end());
  const std::array<double, 3> expectedZ{-1.3, -20.0, -18.7};
  bool called = false;

  auto callback = [&](std::span<const double> x, std::span<const double> y,
                      std::span<const double> z) -> std::vector<bool> {
    called = true;
    checkCloseContainer(x, problem.x, "callback_x");
    checkCloseContainer(y, std::array<double, 1>{problem.y[0]}, "callback_y");
    checkCloseContainer(z, expectedZ, "callback_z");
    return std::vector<bool>{true, false, true};
  };

  const int rc =
      ADOLC::abs_normal_reduced(problem.tapeId, x_vec, anf, callback);

  BOOST_TEST(rc == 0);
  BOOST_TEST(called);
  BOOST_TEST(anf.dims().s == 2);
  BOOST_TEST(anf.dims().s_full == problem.numSwitches);
  checkCloseContainer(anf.z, std::array<double, 2>{-1.3, -18.7}, "z");
  checkCloseContainer(anf.z_full, expectedZ, "z_full");
  checkCloseContainer(anf.y, std::array<double, 1>{2.6}, "y");
}

BOOST_AUTO_TEST_CASE(ReducedAbsNormalForm_MasksKeepExpectedSwitches) {
  NestedAbsProblem problem{};
  taping(problem);

  auto full = ADOLC::AbsNormalForm::fromTape(problem.tapeId);
  BOOST_TEST(ADOLC::abs_normal(problem.tapeId, problem.x, full) == 0);
  std::vector<double> x_vec(problem.x.begin(), problem.x.end());

  const size_t s = problem.numSwitches;
  const unsigned numMasks = 1u << static_cast<unsigned>(s);
  for (unsigned bits = 0; bits < numMasks; ++bits) {
    std::vector<bool> mask(s, false);
    std::vector<size_t> kept;
    for (size_t i = 0; i < s; ++i) {
      if (bits & (1u << static_cast<unsigned>(i))) {
        mask[i] = true;
        kept.push_back(i);
      }
    }

    auto reduced = ADOLC::ReducedAbsNormalForm::fromTape(problem.tapeId);
    auto callback = [&mask](std::span<const double>, std::span<const double>,
                            std::span<const double>) { return mask; };
    BOOST_TEST(ADOLC::abs_normal_reduced(problem.tapeId, x_vec, reduced,
                                         callback) == 0);

    BOOST_TEST(reduced.dims().m == full.dims().m);
    BOOST_TEST(reduced.dims().n == full.dims().n);
    BOOST_TEST(reduced.dims().s == kept.size());
    BOOST_TEST(reduced.dims().s_full == full.dims().s);

    checkCloseContainer(reduced.y, full.y, "y");
    checkCloseContainer(reduced.z_full, full.z, "z_full");

    std::vector<double> expectedZ(kept.size());
    for (size_t i = 0; i < kept.size(); ++i)
      expectedZ[i] = full.z[kept[i]];
    checkCloseContainer(reduced.z, expectedZ, "z");

    // The reduced form is exact only when all switches are kept.
    if (kept.size() == s)
      checkReducedMatchesFull(reduced, full, kept);
  }
}

BOOST_AUTO_TEST_CASE(ReducedAbsNormalForm_RejectsWrongMaskSize) {
  NestedAbsProblem problem{};
  taping(problem);

  auto anf = ADOLC::ReducedAbsNormalForm::fromTape(problem.tapeId);
  std::vector<double> x_vec(problem.x.begin(), problem.x.end());
  auto callback = [](std::span<const double>, std::span<const double>,
                     std::span<const double>) -> std::vector<bool> {
    return std::vector<bool>{true, false};
  };

  BOOST_CHECK_THROW(
      ADOLC::abs_normal_reduced(problem.tapeId, x_vec, anf, callback),
      ADOLCError::ADOLCError);
}

BOOST_AUTO_TEST_CASE(ReducedAbsNormalForm_RejectsShapeMismatch) {
  NestedAbsProblem problem{};
  taping(problem);

  auto anf = ADOLC::ReducedAbsNormalForm::fromTape(problem.tapeId);
  anf.resize(problem.dimOut, problem.dimIn, 0, problem.numSwitches - 1);
  std::vector<double> x_vec(problem.x.begin(), problem.x.end());
  auto callback = [](std::span<const double>, std::span<const double>,
                     std::span<const double>) -> std::vector<bool> {
    return std::vector<bool>{};
  };

  BOOST_CHECK_THROW(
      ADOLC::abs_normal_reduced(problem.tapeId, x_vec, anf, callback),
      ADOLCError::ADOLCError);
}

BOOST_AUTO_TEST_CASE(ReducedAbsNormalForm_UpdateConstsFalse) {
  NestedAbsProblem problem{};
  taping(problem);

  auto anf = ADOLC::ReducedAbsNormalForm::fromTape(problem.tapeId);
  anf.resize(problem.dimOut, problem.dimIn, problem.numSwitches,
             problem.numSwitches);
  std::fill(anf.cy.begin(), anf.cy.end(), 123.0);
  std::fill(anf.cz.begin(), anf.cz.end(), 456.0);

  std::vector<double> x_vec(problem.x.begin(), problem.x.end());
  auto callback = [](std::span<const double>, std::span<const double>,
                     std::span<const double> z) -> std::vector<bool> {
    return std::vector<bool>(z.size(), true);
  };

  const int rc = ADOLC::abs_normal_reduced<ADOLC::UpdateConsts::False>(
      problem.tapeId, x_vec, anf, callback);

  BOOST_TEST(rc == 0);
  checkCloseContainer(anf.cy, std::array<double, 1>{123.0}, "cy");
  checkCloseContainer(anf.cz, std::array<double, 3>{456.0, 456.0, 456.0}, "cz");
}

BOOST_AUTO_TEST_CASE(ReducedAbsNormalForm_NoSwitches) {
  const short tapeId = createNewTape();
  setCurrentTape(tapeId);
  currentTape().enableMinMaxUsingAbs();
  trace_on(tapeId);
  {
    adouble a;
    a <<= 0.5;
    adouble f = a * a + 1.0;
    double out;
    f >>= out;
  }
  trace_off();

  BOOST_TEST(get_num_switches(tapeId) == 0);

  auto anf = ADOLC::ReducedAbsNormalForm::fromTape(tapeId);
  std::vector<double> x{0.5};
  bool called = false;
  auto callback = [&](std::span<const double> x, std::span<const double> y,
                      std::span<const double> z) -> std::vector<bool> {
    called = true;
    BOOST_TEST(x.size() == 1);
    BOOST_TEST(y.size() == 1);
    BOOST_TEST(z.empty());
    return std::vector<bool>{};
  };

  BOOST_TEST(ADOLC::abs_normal_reduced(tapeId, x, anf, callback) == 0);
  BOOST_TEST(called);
  BOOST_TEST(anf.dims().m == 1);
  BOOST_TEST(anf.dims().n == 1);
  BOOST_TEST(anf.dims().s == 0);
  BOOST_TEST(anf.dims().s_full == 0);
  checkCloseContainer(anf.y, std::array<double, 1>{1.25}, "y");
  checkCloseContainer(anf.cy, std::array<double, 1>{1.25}, "cy");
  BOOST_TEST(anf.z.empty());
  BOOST_TEST(anf.z_full.empty());
}

BOOST_AUTO_TEST_SUITE_END()
