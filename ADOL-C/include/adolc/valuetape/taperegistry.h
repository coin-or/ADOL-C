#ifndef ADOLC_TAPE_REGISTRY_H
#define ADOLC_TAPE_REGISTRY_H

#include <adolc/adolcexport.h>
#include <cassert>
#include <cstddef>
#include <memory>
#include <vector>

// forward declaration to use as pointer
class ValueTape;

/**
 * @brief One entry in the thread-local stack of nested recordings.
 *
 * `trace_on()` stores the previously selected tape and the tape being recorded;
 * `trace_off()` uses the frame to restore the earlier selection. The stack is
 * thread-local, while the registry that owns the tapes is process-wide.
 */
struct RecordingFrame {
  ValueTape *prev{nullptr};
  ValueTape *current{nullptr};
};

/**
 * @brief Returns the process-wide vector that owns all ValueTape instances.
 *
 * Creation, lookup and erasure synchronize access to the registry internally.
 * Direct access to this vector bypasses that synchronization. Pointers to a
 * tape remain valid until that tape is erased.
 *
 * @return Reference to the process-wide vector ValueTape pointers.
 */
ADOLC_API std::vector<std::unique_ptr<ValueTape>> &tapeBuffer();

/**
 * @brief Returns a thread-local stack holding pointers to ValueTape instances.
 *
 * This stack is modified in trace_on and trace_off. In trace_on the pointer of
 * a possible previous current tape is pushed onto the stack. Then, the tape
 * to be used is set to be the currentTape. Inside trace_off the pointer of the
 * old tape is popped from the stack, and set as current tape again. This
 * allows the nesting of trace_on ... trace_off calls.
 *
 * @return Reference to the thread-local stack of tape pointers.
 */
inline std::vector<RecordingFrame> &currentTapeStack() {
  thread_local std::vector<RecordingFrame> cTStack{RecordingFrame{}};
  return cTStack;
}

/**
 * @brief Returns a pointer to a ValueTape by tape ID, or throws an error if not
 * found.
 *
 * Performs a synchronized lookup in the process-wide tape registry.
 * If no matching tape is found, an ADOLCError is thrown.
 *
 * @param tapeId The ID of the tape to locate.
 * @return A borrowed pointer valid until eraseTape() removes this tape.
 *
 * @throws ADOLCError::ErrorType::NO_TAPE_ID if the specified tape does not
 * exist.
 */
ADOLC_API ValueTape *findTapePtr(short tapeId);

/**
 * @brief Returns a reference to a ValueTape by tapeId, or throws an error if
 * not found.
 *
 * This is a convenience wrapper around findTapePtr that dereferences the
 * pointer.
 *
 * @param tapeId The ID of the tape to retrieve.
 * @return A borrowed reference valid until eraseTape() removes this tape.
 *
 * @throws ADOLCError::ErrorType::NO_TAPE_ID if the specified tape does not
 * exist.
 */
ADOLC_API ValueTape &findTape(short tapeId);

/**
 * @brief Returns a thread-local reference to the pointer to the current
 * ValueTape.
 *
 * This pointer is specific to the thread and denotes the current tape. The
 * current tape is used for creating new tape_locations, free locations, storing
 * traced operations, etc...
 *
 * @return Reference to the thread-local ValueTape pointer.
 */
inline ADOLC_API ValueTape *&currentTapePtr() {
  thread_local ValueTape *currTapePtr = nullptr;
  return currTapePtr;
}
/**
 * @brief Returns a reference to the current ValueTape.
 *
 * The current tape is used for creating new tape_locations, free locations,
 * storing traced operations, etc...
 *
 * @return Reference to the current ValueTape.
 *
 * @note Asserts if the current tape pointer is null.
 */
inline ValueTape &currentTape() {
  assert(currentTapePtr() && "Current Tape is nullptr!");
  return *currentTapePtr();
}

/**
 * @brief Sets the current tape pointer to the given tape.
 *
 * @param tape The tape to set as the current one
 */
inline void setCurrentTape(ValueTape *tape) noexcept {
  currentTapePtr() = tape;
}
/**
 * @brief Sets the current tape pointer to the pointer of the tape with the
 * specified ID.
 *
 * @param tapeId The ID of the tape to set as current.
 *
 * @throws ADOLCError::ErrorType::NO_TAPE_ID if the specified tape does not
 * exist.
 */
ADOLC_API void setCurrentTape(short tapeId);
/**
 * @brief Creates a new tape and returns its ID.
 *
 * Allocates a process-wide unique tape ID and inserts the new tape into the
 * global registry.
 * If the calling thread has no current tape, the newly created tape becomes
 * that thread's current tape.
 *
 * @return The ID of the new created tape.
 */
ADOLC_API short createNewTape();

/**
 * @brief Remove a tape from the process-wide registry.
 *
 * Erasing a tape invalidates all pointers and references to it. Its ID is
 * never reused. Other tapes remain valid.
 *
 * @pre Destroy all active variables belonging to the tape before erasing it.
 * @pre The caller must synchronize with other threads so that none is using
 * the tape, has it selected or saved in a recording frame, or will use a
 * previously obtained pointer or reference after erasure.
 *
 * @return 1 if the tape was erased, or 0 if the ID was absent.
 * @throws ADOLCError::ErrorType::TAPING_TAPE_STILL_IN_USE if the tape is
 * current or appears in any recording frame of the calling thread.
 */
ADOLC_API size_t eraseTape(short tapeId);

#endif // ADOLC_TAPE_REGISTRY_H
