#define BOOST_TEST_DYN_LINK
#include "../const.h"
#include <adolc/adolc.h>
#include <adolc/valuetape/taperegistry.h>
#include <adolc/valuetape/valuetape.h>
#include <array>
#include <boost/test/unit_test.hpp>

BOOST_AUTO_TEST_SUITE(Test_Retaping)

namespace tt = boost::test_tools;

namespace {

constexpr size_t bufferSize = 64;
constexpr int largeTraceIterations = 100;

void traceLarge(short tapeId) {
  trace_on(tapeId);
  {
    adouble x;
    adouble y;
    double output = 0.0;
    x <<= 0.7;
    y = x;
    for (int i = 0; i < largeTraceIterations; ++i) {
      adouble constant(0.5 + 0.01 * static_cast<double>(i));
      y = y * x + constant;
    }
    y >>= output;
  }
  trace_off();
}

void traceSmall(short tapeId) {
  trace_on(tapeId);
  {
    adouble x;
    adouble y;
    double output = 0.0;
    x <<= 2.0;
    y = x * x;
    y >>= output;
  }
  trace_off();
}

} // namespace

/*
 * Retaping a tag must not inherit the file-access flags of the previous tape.
 * The large trace overflows all buffers and is therefore stored on disk.
 * Without resetting OP_FILE_ACCESS, LOC_FILE_ACCESS and VAL_FILE_ACCESS in
 * start_trace(), the following small in-memory trace would still advertise
 * disk-backed storage. Its evaluation would then open and read stale files
 * from the large trace instead of using the newly recorded in-memory buffers,
 * producing mismatched operation/location tapes or crashing.
 */
BOOST_AUTO_TEST_CASE(
    RetapingInMemoryTapeAfterFileBackedTapeClearsFileAccessFlags) {
  const short tapeId = createNewTape();
  ValueTape &tape = findTape(tapeId);
  tape.operationBufferSize(bufferSize);
  tape.locationBufferSize(bufferSize);
  tape.valueBufferSize(bufferSize);
  tape.taylorBufferSize(bufferSize);

  // First recording overflows all buffers and sets the file-access flags.
  traceLarge(tapeId);
  const auto fileBackedStats = tapestats(tapeId);
  BOOST_REQUIRE_EQUAL(fileBackedStats[TapeInfos::OP_FILE_ACCESS], size_t{1});
  BOOST_REQUIRE_EQUAL(fileBackedStats[TapeInfos::LOC_FILE_ACCESS], size_t{1});
  BOOST_REQUIRE_EQUAL(fileBackedStats[TapeInfos::VAL_FILE_ACCESS], size_t{1});

  const std::array<double, 1> point{2.0};
  const std::array<double, 1> direction{1.0};
  std::array<double, 1> largeValue{};
  std::array<double, 1> largeDerivative{};
  BOOST_REQUIRE_GE(fos_forward(tapeId, 1, 1, 0, point.data(), direction.data(),
                               largeValue.data(), largeDerivative.data()),
                   0);

  // Retaping the same tag with a small function keeps all data in memory, so
  // the stale file-access flags must have been cleared by start_trace().
  traceSmall(tapeId);
  const auto inMemoryStats = tapestats(tapeId);
  BOOST_REQUIRE_EQUAL(inMemoryStats[TapeInfos::OP_FILE_ACCESS], size_t{0});
  BOOST_REQUIRE_EQUAL(inMemoryStats[TapeInfos::LOC_FILE_ACCESS], size_t{0});
  BOOST_REQUIRE_EQUAL(inMemoryStats[TapeInfos::VAL_FILE_ACCESS], size_t{0});

  std::array<double, 1> value{};
  std::array<double, 1> derivative{};
  BOOST_REQUIRE_GE(fos_forward(tapeId, 1, 1, 0, point.data(), direction.data(),
                               value.data(), derivative.data()),
                   0);
  BOOST_TEST(value[0] == 4.0, tt::tolerance(tol));
  BOOST_TEST(derivative[0] == 4.0, tt::tolerance(tol));
}

BOOST_AUTO_TEST_SUITE_END()
