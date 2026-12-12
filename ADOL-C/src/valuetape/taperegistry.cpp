#include <adolc/adolcerror.h>
#include <adolc/adolcexport.h>
#include <adolc/tape_interface.h>
#include <adolc/valuetape/taperegistry.h>
#include <adolc/valuetape/valuetape.h>
#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <vector>

namespace {

struct TapeRegistry {
  std::shared_mutex mutex;
  std::vector<std::unique_ptr<ValueTape>> tapes;
  int nextTapeId{0};

  // The caller holds the registry lock for the lifetime of the iterator.
  auto find(short tapeId) {
    return std::find_if(tapes.begin(), tapes.end(), [tapeId](const auto &tape) {
      return tape->tapeId() == tapeId;
    });
  }
};

TapeRegistry &registry() {
  static TapeRegistry tapeRegistry;
  return tapeRegistry;
}

} // namespace

ADOLC_API std::vector<std::unique_ptr<ValueTape>> &tapeBuffer() {
  return registry().tapes;
}

ADOLC_API ValueTape *findTapePtr(short tapeId) {
  auto &reg = registry();
  std::shared_lock lock(reg.mutex);
  const auto tapeIter = reg.find(tapeId);
  if (tapeIter == reg.tapes.end())
    ADOLCError::fail(ADOLCError::ErrorType::NO_TAPE_ID, CURRENT_LOCATION,
                     ADOLCError::FailInfo{.info1 = tapeId});
  return tapeIter->get();
}

ADOLC_API ValueTape &findTape(short tapeId) { return *findTapePtr(tapeId); }

ADOLC_API void setCurrentTape(short tapeId) {
  currentTapePtr() = findTapePtr(tapeId);
}

ADOLC_API short createNewTape() {
  auto &reg = registry();
  std::unique_lock lock(reg.mutex);
  if (reg.nextTapeId > std::numeric_limits<short>::max())
    throw std::overflow_error("No unused tape IDs remain");

  const short tapeId = static_cast<short>(reg.nextTapeId);
  reg.tapes.emplace_back(std::make_unique<ValueTape>(tapeId));
  ++reg.nextTapeId;
  if (currentTapePtr() == nullptr)
    setCurrentTape(reg.tapes.back().get());
  return tapeId;
}

ADOLC_API void cachedTraceTags(std::vector<short> &result) {
  std::shared_lock lock(registry().mutex);
  result.clear();
  result.reserve(tapeBuffer().size());
  for (const auto &tape : tapeBuffer())
    result.push_back(tape->tapeId());
}

ADOLC_API size_t eraseTape(short tapeId) {
  auto &reg = registry();
  std::unique_lock lock(reg.mutex);
  const auto tapeIter = reg.find(tapeId);
  if (tapeIter == reg.tapes.end())
    return 0;

  const ValueTape *tapePtr = tapeIter->get();
  const auto &stack = currentTapeStack();
  if (currentTapePtr() == tapePtr ||
      std::any_of(stack.begin(), stack.end(),
                  [tapePtr](const RecordingFrame &frame) {
                    return frame.prev == tapePtr || frame.current == tapePtr;
                  }))
    ADOLCError::fail(ADOLCError::ErrorType::TAPING_TAPE_STILL_IN_USE,
                     CURRENT_LOCATION, ADOLCError::FailInfo{.info1 = tapeId});

  reg.tapes.erase(tapeIter);
  return 1;
}
