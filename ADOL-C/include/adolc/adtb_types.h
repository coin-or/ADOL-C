/*----------------------------------------------------------------------------
 ADOL-C -- Automatic Differentiation by Overloading in C++
 File:     adtb_types.h
 Revision: $Id$
 Contents: adtb_types.h contains the declarations of tape_location, adouble and
pdouble.

 Copyright (c) Andrea Walther, Andreas Griewank, Andreas Kowarz,
               Hristo Mitev, Sebastian Schlenkrich, Jean Utke, Olaf Vogel,
               Benjamin Letschert, Kshitij Kulshreshtha

 This file is part of ADOL-C. This software is provided as open source.
 Any use, reproduction, or distribution of the software constitutes
 recipient's acceptance of the terms of the accompanying license file.

---------------------------------------------------------------------------*/

#ifndef ADOLC_AD_TYPES_H
#define ADOLC_AD_TYPES_H

#include <adolc/adolcerror.h>
#include <adolc/adolcexport.h>
#include <adolc/tape_interface.h>
#include <adolc/valuetape/valuetape.h>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <span>
#include <type_traits>

// Forward declarations for concept
class adouble;
class pdouble;

/**
 * @brief Concept to check if a type is either `adouble` or `pdouble`.
 *
 * @tparam T The type to check.
 */
template <typename T>
concept adouble_or_pdouble =
    std::is_same_v<T, adouble> || std::is_same_v<T, pdouble>;

/**
 * @class tape_location
 * @brief RAII type for a location in the current tape's value store.
 *
 * `adouble` and `pdouble` use this helper to allocate, transfer, borrow, and
 * release locations. It stores only the location index, so construction,
 * destruction, and use must occur while the corresponding `ValueTape` is
 * current. User code should not call `next_loc()` or `free_loc()` directly.
 *
 * @tparam T Either `adouble` or `pdouble`.
 */

template <adouble_or_pdouble T> class tape_location {
  size_t loc_{0}; ///< Location on the tape.

  /**
   * @brief Ownership state: invalid, owning, or borrowed.
   */
  int valid_{1};

  /**
   * @brief Determines the next available location on the tape.
   *
   * The active type selects either the ordinary active-value store or the
   * parameter store of `currentTape()`.
   *
   * @return Newly allocated location index.
   */
  size_t next_loc() {
    if constexpr (std::is_same_v<T, adouble>)
      return currentTape().next_loc();
    else
      return currentTape().p_next_loc();
  }

  /**
   * @brief Return an `adouble` location to the current tape's allocator.
   *
   * Parameter locations are released by the tape after recording.
   */
  void free_loc() {
    assert(currentTapePtr() != nullptr &&
           "Tape was deleted before all adoubles are destroyed!");
    if constexpr (std::is_same_v<T, adouble>)
      currentTape().free_loc(loc());

    // currently freeing the location of pdouble leads to errors
    // need to revisit the issue
    // currentTape().p_free_loc(loc());
  }

public:
  /**
   * State model:
   * - OWNING: usable token, frees tape location in destructor.
   * - BORROWED: usable token, does not free tape location.
   * - INVALID: unusable token (e.g., moved-from / release_loc source).
   *
   * This separation is required to prevent "use-after-release" while still
   * allowing borrowed bridge objects from the C interface to participate in
   * operations.
   */
  enum ownership_mode {
    INVALID = 0,
    OWNING = 1,
    BORROWED = 2,
  };

  /**
   * @brief Release an owned active-value location; leave borrowed locations
   * alone.
   */
  ~tape_location() {
    if (owns_location()) {
      free_loc();
    }
  }

  /**
   * @brief Constructs a `tape_location` with the next available location on the
   * tape.
   */
  tape_location() : loc_(next_loc()) {}

  /**
   * @brief Constructs a tape location from an existing location.
   *
   * @param loc Existing tape location.
   * @param mode Ownership mode (owning or borrowed).
   */
  explicit tape_location(size_t loc, ownership_mode mode = OWNING)
      : loc_(loc), valid_(mode) {}

  /** @brief Deleted copy constructor. */
  tape_location(const tape_location &) = delete;

  /** @brief Deleted copy assignment operator. */
  tape_location &operator=(const tape_location &) = delete;

  /**
   * @brief Transfer the location and its ownership state; invalidate the
   * source.
   *
   * @param other The `tape_location` to move from.
   */
  tape_location(tape_location &&other) noexcept
      : loc_(other.loc_), valid_(other.valid_) {
    other.valid_ = INVALID;
  };

  /**
   * @brief Release the old owned location and transfer the source state.
   *
   * @param other The `tape_location` to move from.
   * @return Reference to the updated `tape_location`.
   */
  tape_location &operator=(tape_location &&other) noexcept {
    if (this == &other)
      return *this;

    // free location of *this
    if (owns_location())
      free_loc();

    // Transfer ownership
    loc_ = other.loc_;
    valid_ = other.valid_;

    other.valid_ = INVALID;
    return *this;
  };

  /**
   * @brief Retrieves the tape location.
   *
   * @return The index of the location on the tape.
   */
  size_t loc() const { return loc_; }

  /**
   * @brief Returns whether this location owns tape memory.
   */
  bool owns_location() const { return valid_ == OWNING; }
  bool is_valid() const { return valid_ != INVALID; }

  /**
   * @brief Return the location index and invalidate this token.
   *
   * The location remains allocated. The caller is responsible for its lifetime.
   */
  size_t release() {
    assert(is_valid());
    valid_ = INVALID;
    return loc_;
  }
};

/**
 * @brief Taped active scalar for reusable forward and reverse differentiation.
 *
 * Each `adouble` owns or borrows a location in the current `ValueTape`.
 * Double-like overloads compute the primal result immediately and, while
 * tracing, append the operation and its operand/result locations to the tape.
 * The recorded function can later be evaluated by first- or higher-order
 * forward and reverse sweeps.
 */
class ADOLC_API adouble {
  /** @brief Stores the location of the `adouble` on the tape. */
  tape_location<adouble> tape_loc_;

  explicit adouble(tape_location<adouble> &&loc) : tape_loc_(std::move(loc)) {}

public:
  /** @brief Default destructor. */
  ~adouble() = default;

  /**
   * @brief Allocate an active-value location on the current tape.
   *
   * If `ADOLC_ADOUBLE_STDCZERO` is defined, initialize its value to zero.
   * Otherwise, assign a value before reading it.
   */
  adouble();

  /**
   * @brief Allocate a location on the current tape and initialize its value.
   *
   * @param coval Value that is stored on the tape at the new location.
   */
  adouble(double coval);

  /**
   * @brief Copy constructor.
   *
   * Allocate a location on the current tape and copy the source value.
   * Record the assignment while tracing. The source must belong to this tape.
   *
   * @param a The `adouble` to copy.
   */
  adouble(const adouble &a);

  /**
   * @brief Move constructor.
   *
   * Transfers the location from the input `adouble`.
   *
   * @param other The `adouble` to transfer.
   */
  adouble(adouble &&other) noexcept : tape_loc_(std::move(other.tape_loc_)) {};

  /**
   * @brief Constructs an adouble borrowing an existing tape location.
   *
   * The resulting adouble does not own the location and therefore does not
   * free it on destruction.
   */
  static adouble borrow_location(size_t loc) {
    return adouble(
        tape_location<adouble>(loc, tape_location<adouble>::BORROWED));
  }

  /**
   * @brief Releases ownership of this adouble's location.
   *
   * The returned location can be re-wrapped via borrow_location(). The source
   * adouble is invalid after this call.
   */
  size_t release_loc() { return tape_loc_.release(); }
  bool is_valid() const { return tape_loc_.is_valid(); }

  // Assignment Operators

  /**
   * @brief Assign a passive value and record the assignment while tracing.
   *
   * @param coval The value to assign.
   * @return Reference to `*this`.
   */
  adouble &operator=(const double coval);

  /**
   * @brief Copy an active value and record the assignment while tracing.
   *
   * @param a The `adouble` to assign.
   * @return Reference to `*this`.
   */
  adouble &operator=(const adouble &a);

  /**
   * @brief Move assignment.
   *
   * Transfers the location from the input `adouble`.
   *
   * @param other The `adouble` to transfer.
   * @return Reference to `*this`.
   */
  adouble &operator=(adouble &&other) noexcept {
    if (this == &other) {
      return *this;
    }
    tape_loc_ = std::move(other.tape_loc_);
    return *this;
  }
  /**
   * @brief Registers the assignment of the `pdouble` to the `adouble`.
   * @param p The `pdouble` to assign.
   * @return Reference to `*this`.
   */
  adouble &operator=(const pdouble &p);

  // Accessors
  /**
   * @brief Retrieves the current value stored at the tape location.
   * @return The value of the `adouble` from the tape.
   *
   * Central validity guard: operator implementations call value()/loc(), so we
   * keep validity assertions here instead of duplicating checks per operator.
   */
  double value() const {
    assert(is_valid());
    return currentTape().get_ad_value(loc());
  }

  /**
   * @brief Retrieves the location of the `adouble` on the tape.
   * @return The location on the tape.
   */
  size_t loc() const {
    assert(is_valid());
    return tape_loc_.loc();
  }

  // Mutators
  /**
   * @brief Updates the value stored at the tape location.
   * @param coval the new value to assign.
   */
  void value(const double coval) {
    assert(is_valid());
    currentTape().set_ad_value(loc(), coval);
  }

  // Type Conversions

  /**
   * @brief Converts the `adouble` to a `double` by returning its corresponding
   * `double` value from the tape.
   * @return The value of the `adouble` at the tape location.
   */
  explicit operator double() const { return value(); }

  // Arithmetic assignment Operators

  adouble &operator+=(const double coval);
  adouble &operator+=(const adouble &a);
  adouble &operator+=(adouble &&a);
  inline adouble &operator+=(const pdouble &p);

  adouble &operator-=(const double coval);
  adouble &operator-=(const adouble &a);
  adouble &operator-=(adouble &&a);
  inline adouble &operator-=(const pdouble &p);

  adouble &operator*=(const double coval);
  adouble &operator*=(const adouble &a);
  inline adouble &operator*=(const pdouble &p);

  inline adouble &operator/=(const double coval);
  inline adouble &operator/=(const adouble &a);
  inline adouble &operator/=(adouble &&a);
  inline adouble &operator/=(const pdouble &p);

  // Postfix and Prefix Increment and Decrement Operators

  adouble operator++(int);
  adouble operator--(int);

  adouble &operator++();
  adouble &operator--();

  // Independent and Dependent Markers

  /**
   * @brief Registers the assignment of the input value to the `adouble` and
   * marks the `adouble` as an independent variable.
   *
   * Use the span overload below to register several contiguous independent
   * variables in one call while preserving their order on the tape.
   *
   * @param input Value that is assigned to the `adouble`.
   * @return A reference to the `adouble`.
   */
  adouble &operator<<=(const double input);

  /**
   * @brief Stores the value of `adouble` in the provided reference and marks
   * the `adouble` as a dependent variable.
   *
   * Use the span overload below to register several contiguous dependent
   * variables in one call while preserving their order on the tape.
   *
   * @param out Receives the dependent value.
   * @return A reference to the `adouble`.
   */
  adouble &operator>>=(double &out);

  /** @brief Declares the `adouble` as an independent variable on the tape */
  void declareIndependent();

  /** @brief Declares the `adouble` as a dependent variable on the tape */
  void declareDependent();
};

/**
 * @brief Mutable passive parameter stored on a recorded tape.
 *
 * A `pdouble` participates in taped expressions but is not an independent
 * variable, so derivatives are never taken with respect to it. Unlike a
 * literal `double`, its recorded value can be replaced with
 * `ValueTape::setParamVec()` and the same operation tape can then be evaluated
 * again without retaping.
 *
 * Updating parameters invalidates saved Taylor coefficients.
 * Therefore, any subsequent reverse sweep must be preceded by a forward sweep
 * with `keep >= 1`.
 */
class ADOLC_API pdouble {
  /** @brief Stores the location of the `pdouble` on the tape. */
  tape_location<pdouble> tape_loc_;

public:
  /** @brief Default destructor. */
  ~pdouble() = default;

  /** @brief Deleted default constructor. */
  pdouble() = delete;

  /** @brief Deleted copy constructor and assignment. */
  pdouble(const pdouble &) = delete;
  pdouble &operator=(const pdouble &) = delete;

  /**
   * @brief Move constructor.
   *
   * Transfers the location from the input `pdouble`.
   *
   * @param other The `pdouble` to transfer.
   */
  pdouble(pdouble &&other) noexcept : tape_loc_{std::move(other.tape_loc_)} {};

  /**
   * @brief Move assignment.
   *
   * Transfers the location from the input `pdouble`.
   *
   * @param other The `pdouble` to transfer.
   * @return Reference to `*this`.
   */
  pdouble &operator=(pdouble &&other) noexcept {
    if (this == &other)
      return *this;

    tape_loc_ = std::move(other.tape_loc_);
    return *this;
  }

  /**
   * @brief Allocate a parameter location on the current tape and set its value.
   *
   * @param pval The initial value for the `pdouble` on the parameter tape.
   */
  explicit pdouble(const double pval);

  /**
   * @brief Copy the parameter into a new active-value location.
   *
   * Record the parameter assignment while tracing.
   * @return An `adouble` with associated value of the `pdouble` on the tape.
   */
  explicit operator adouble() const;

  /**
   * @brief Retrieves the location on the tape of the `pdouble`.
   * @return The location on the tape.
   */
  size_t loc() const { return tape_loc_.loc(); }

  /**
   * @brief Retrieves the current value stored at the tape location.
   * @return The value of the `pdouble`.
   */
  double value() const { return currentTape().get_pd_value(loc()); }

  /**
   * @brief Updates the value stored at the tape location.
   * @param pval The new value to assign.
   */
  void value(const double pval) { currentTape().set_pd_value(loc(), pval); }
};

/**
 * @brief Assigns passive values to a contiguous sequence of `adouble`s and
 * marks them as independent variables.
 *
 * This is a bulk shorthand for applying scalar `<<=` element-wise in span
 * order. The ordering of entries still determines the ordering of
 * independents on the tape.
 *
 * @param indeps Active variables to register as independents.
 * @param inputs Passive values to assign to the corresponding active
 * variables.
 * @pre `indeps.size() == inputs.size()`
 */
ADOLC_API inline void operator<<=(std::span<adouble> indeps,
                                  std::span<const double> inputs) {
  assert(indeps.size() == inputs.size() && "Size mismatch!");
  for (size_t i = 0; i < indeps.size(); ++i) {
    indeps[i] <<= inputs[i];
  }
}

/**
 * @brief Stores a contiguous sequence of `adouble` values into passive storage
 * and marks them as dependent variables.
 *
 * This is a bulk shorthand for applying scalar `>>=` element-wise in span
 * order. The ordering of entries still determines the ordering of dependents
 * on the tape.
 *
 * @param deps Active variables to register as dependents.
 * @param outputs Passive values that receive the corresponding active values.
 * @pre `deps.size() == outputs.size()`
 */
ADOLC_API inline void operator>>=(std::span<adouble> deps,
                                  std::span<double> outputs) {
  assert(deps.size() == outputs.size() && "Size mismatch!");
  for (size_t i = 0; i < deps.size(); ++i) {
    deps[i] >>= outputs[i];
  }
}

ADOLC_API std::ostream &operator<<(std::ostream &, const adouble &);
ADOLC_API std::istream &operator>>(std::istream &, const adouble &);

/**
 * ADOUBLE ARTIHEMTICS
 */

/*--------------------------------------------------------------------------*/
/* sign operators */
ADOLC_API adouble operator+(const adouble &a);
ADOLC_API adouble operator+(adouble &&a);

ADOLC_API adouble operator-(const adouble &a);
ADOLC_API adouble operator-(adouble &&a);

/*--------------------------------------------------------------------------*/
/* binary operators */

/*--------------------------------------------------------------------------*/
ADOLC_API adouble operator+(const adouble &a, const adouble &b);
ADOLC_API adouble operator+(adouble &&a, const adouble &b);
ADOLC_API inline adouble operator+(const adouble &a, adouble &&b) {
  return std::move(b) + a;
}
ADOLC_API inline adouble operator+(adouble &&a, adouble &&b) {
  return std::move(a) + b;
}
ADOLC_API adouble operator+(const double coval, const adouble &a);
ADOLC_API adouble operator+(const double coval, adouble &&a);
inline adouble operator+(const adouble &a, const double coval) {
  return coval + a;
}
inline adouble operator+(adouble &&a, const double coval) {
  return coval + std::move(a);
}
/*--------------------------------------------------------------------------*/

ADOLC_API adouble operator-(const adouble &a, const adouble &b);
ADOLC_API adouble operator-(adouble &&a, const adouble &b);
ADOLC_API inline adouble operator-(const adouble &a, adouble &&b) {
  return -(std::move(b)) + a;
}
ADOLC_API inline adouble operator-(adouble &&a, adouble &&b) {
  return std::move(a) - b;
}
ADOLC_API adouble operator-(const double coval, const adouble &a);
ADOLC_API adouble operator-(const double coval, adouble &&a);
ADOLC_API inline adouble operator-(const adouble &a, const double coval) {
  return (-coval) + a;
}
ADOLC_API inline adouble operator-(adouble &&a, const double coval) {
  return (-coval) + std::move(a);
}

/*--------------------------------------------------------------------------*/

ADOLC_API adouble operator*(const adouble &a, const adouble &b);
ADOLC_API adouble operator*(adouble &&a, const adouble &b);
ADOLC_API inline adouble operator*(const adouble &a, adouble &&b) {
  return std::move(b) * a;
}
ADOLC_API inline adouble operator*(adouble &&a, adouble &&b) {
  return std::move(a) * b;
}
ADOLC_API adouble operator*(const double coval, const adouble &a);
ADOLC_API adouble operator*(const double coval, adouble &&a);
ADOLC_API inline adouble operator*(const adouble &a, const double coval) {
  return coval * a;
}
ADOLC_API inline adouble operator*(adouble &&a, const double coval) {
  return coval * std::move(a);
}

/*--------------------------------------------------------------------------*/

ADOLC_API adouble operator/(const adouble &a, const adouble &b);
ADOLC_API adouble operator/(adouble &&a, const adouble &b);
ADOLC_API adouble operator/(const adouble &a, adouble &&b);
ADOLC_API inline adouble operator/(adouble &&a, adouble &&b) {
  return std::move(a) / b;
}
ADOLC_API adouble operator/(const double coval, const adouble &a);
ADOLC_API adouble operator/(const double coval, adouble &&a);
ADOLC_API inline adouble operator/(const adouble &a, const double coval) {
  return a * (1.0 / coval);
}
ADOLC_API inline adouble operator/(adouble &&a, const double coval) {
  return std::move(a) * (1.0 / coval);
}

/*--------------------------------------------------------------------------*/
/* Inlined Arithmetic assignments  */
ADOLC_API inline adouble &adouble::operator/=(const double coval) {
  *this *= 1.0 / coval;
  return *this;
}
ADOLC_API inline adouble &adouble::operator/=(const adouble &a) {
  *this *= 1.0 / a;
  return *this;
}
ADOLC_API inline adouble &adouble::operator/=(adouble &&a) {
  *this *= 1.0 / std::move(a);
  return *this;
}
/*--------------------------------------------------------------------------*/
/* Comparison  */

ADOLC_API bool operator!=(const adouble &a, const double coval);
ADOLC_API bool operator!=(const double coval, const adouble &a);

ADOLC_API bool operator==(const double coval, const adouble &a);
ADOLC_API bool operator==(const adouble &a, const double coval);

ADOLC_API bool operator<=(const double coval, const adouble &a);
ADOLC_API bool operator<=(const adouble &a, const double coval);

ADOLC_API bool operator>=(const double coval, const adouble &a);
ADOLC_API bool operator>=(const adouble &a, const double coval);

ADOLC_API bool operator<(const double coval, const adouble &a);
ADOLC_API bool operator<(const adouble &a, const double coval);

ADOLC_API bool operator>(const double coval, const adouble &a);
ADOLC_API bool operator>(const adouble &a, const double coval);

#ifdef ADOLC_ADVANCED_BRANCHING

ADOLC_API adouble operator!=(const adouble &a, const adouble &b);
ADOLC_API adouble operator!=(adouble &&a, const adouble &b);
ADOLC_API adouble operator!=(const adouble &a, adouble &&b);
ADOLC_API inline adouble operator!=(adouble &&a, adouble &&b) {
  return std::move(a) != b;
}
inline bool operator!=(adouble &&a, double b) { return a != b; }
inline bool operator!=(double a, adouble &&b) { return b != a; }

ADOLC_API adouble operator==(const adouble &a, const adouble &b);
ADOLC_API adouble operator==(adouble &&a, const adouble &b);
ADOLC_API adouble operator==(const adouble &a, adouble &&b);
ADOLC_API inline adouble operator==(adouble &&a, adouble &&b) {
  return std::move(a) == b;
}
inline bool operator==(adouble &&a, double b) { return a == b; }
inline bool operator==(double a, adouble &&b) { return b == a; }

ADOLC_API adouble operator<=(const adouble &a, const adouble &b);
ADOLC_API adouble operator<=(adouble &&a, const adouble &b);
ADOLC_API adouble operator<=(const adouble &a, adouble &&b);
ADOLC_API inline adouble operator<=(adouble &&a, adouble &&b) {
  return std::move(a) <= b;
}
inline bool operator<=(adouble &&a, double b) { return a <= b; }
inline bool operator<=(double a, adouble &&b) { return b >= a; }

ADOLC_API adouble operator>=(const adouble &a, const adouble &b);
ADOLC_API adouble operator>=(adouble &&a, const adouble &b);
ADOLC_API adouble operator>=(const adouble &a, adouble &&b);
ADOLC_API inline adouble operator>=(adouble &&a, adouble &&b) {
  return std::move(a) >= b;
}
inline bool operator>=(adouble &&a, double b) { return a >= b; }
inline bool operator>=(double a, adouble &&b) { return b <= a; }

ADOLC_API adouble operator<(const adouble &a, const adouble &b);
ADOLC_API adouble operator<(adouble &&a, const adouble &b);
ADOLC_API adouble operator<(const adouble &a, adouble &&b);
ADOLC_API inline adouble operator<(adouble &&a, adouble &&b) {
  return std::move(a) < b;
}
inline bool operator<(adouble &&a, double b) { return a < b; }
inline bool operator<(double a, adouble &&b) { return b > a; }

ADOLC_API adouble operator>(const adouble &a, const adouble &b);
ADOLC_API adouble operator>(adouble &&a, const adouble &b);
ADOLC_API adouble operator>(const adouble &a, adouble &&b);
ADOLC_API inline adouble operator>(adouble &&a, adouble &&b) {
  return std::move(a) > b;
}
inline bool operator>(adouble &&a, double b) { return a > b; }
inline bool operator>(double a, adouble &&b) { return b < a; }

#else // ADOLC_ADVANCED_BRANCHING

ADOLC_API inline bool operator!=(const adouble &a, const adouble &b) {
  return (a - b != 0.0);
}
ADOLC_API inline bool operator==(const adouble &a, const adouble &b) {
  return (a - b == 0.0);
}
ADOLC_API inline bool operator<=(const adouble &a, const adouble &b) {
  return (a - b <= 0.0);
}
ADOLC_API inline bool operator>=(const adouble &a, const adouble &b) {
  return (a - b >= 0.0);
}
ADOLC_API inline bool operator>(const adouble &a, const adouble &b) {
  return (a - b > 0.0);
}
ADOLC_API inline bool operator<(const adouble &a, const adouble &b) {
  return (a - b < 0.0);
}

#endif // ADOLC_ADVANCED_BRANCHING

/** @brief This is an overload of std::isnormal for adoubles and not traced on
 * the tape. The value of the adouble on the current tape is passed to
 * std::isnormal.
 * @param a adouble to check whether its value on the tape is normal
 * @return whether the adouble value is normal
 */
ADOLC_API inline bool isnormal(const adouble &a) {
  return std::isnormal(a.value());
}

/** @brief This is an overload of std::isnan for adoubles and not traced on
 * the tape. The value of the adouble on the current tape is passed to
 * std::isnan.
 * @param a adouble to check whether its value on the tape is nan
 * @return whether the adouble value is nan
 */
ADOLC_API inline bool isnan(const adouble &a) { return std::isnan(a.value()); }

/** @brief This is an overload of std::isinf for adoubles and not traced on
 * the tape. The value of the adouble on the current tape is passed to
 * std::isinf.
 * @param a adouble to check whether its value on the tape is inf
 * @return whether the adouble value is inf
 */
ADOLC_API inline bool isinf(const adouble &a) { return std::isinf(a.value()); }

/** @brief This is an overload of std::isfinite for adoubles and not traced on
 * the tape. The value of the adouble on the current tape is passed to
 * std::isfinite.
 * @param a adouble to check whether its value on the tape is finite
 * @return whether the adouble value is finite
 */
ADOLC_API inline bool isfinite(const adouble &a) {
  return std::isfinite(a.value());
}

/*--------------------------------------------------------------------------*/
/* unary operators */
ADOLC_API adouble exp(const adouble &a);
ADOLC_API adouble exp(adouble &&a);

ADOLC_API adouble log(const adouble &a);
ADOLC_API adouble log(adouble &&a);

ADOLC_API inline adouble log10(const adouble &a) {
  return log(a) / ADOLC_MATH_NSP::log(10.0);
}
ADOLC_API inline adouble log10(adouble &&a) {
  return log(std::move(a)) / ADOLC_MATH_NSP::log(10.0);
}

ADOLC_API adouble sqrt(const adouble &a);
ADOLC_API adouble sqrt(adouble &&a);

ADOLC_API adouble cbrt(const adouble &a);
ADOLC_API adouble cbrt(adouble &&a);

ADOLC_API adouble sin(const adouble &a);
ADOLC_API adouble sin(adouble &&a);

ADOLC_API adouble cos(const adouble &a);
ADOLC_API adouble cos(adouble &&a);

ADOLC_API inline adouble tan(const adouble &a) { return sin(a) / cos(a); }
ADOLC_API inline adouble tan(adouble &&a) { return sin(a) / cos(a); }

ADOLC_API adouble asin(const adouble &a);
ADOLC_API adouble asin(adouble &&a);

ADOLC_API adouble acos(const adouble &a);
ADOLC_API adouble acos(adouble &&a);

ADOLC_API adouble atan(const adouble &a);
ADOLC_API adouble atan(adouble &&a);

/*--------------------------------------------------------------------------*/
ADOLC_API inline adouble sinh(const adouble &a) {
  if (a.value() < 0.0) {
    adouble temp = exp(a);
    return 0.5 * (temp - 1.0 / temp);
  } else {
    adouble temp = exp(-a);
    return 0.5 * (1.0 / temp - temp);
  }
}
ADOLC_API inline adouble sinh(adouble &&a) {
  if (a.value() < 0.0) {
    adouble temp = exp(std::move(a));
    return 0.5 * (temp - 1.0 / temp);
  } else {
    adouble temp = exp(-std::move(a));
    return 0.5 * (1.0 / temp - temp);
  }
}
/*--------------------------------------------------------------------------*/

ADOLC_API inline adouble cosh(const adouble &a) {
  adouble temp = (a.value() < 0.0) ? exp(a) : exp(-a);
  return 0.5 * (temp + 1.0 / temp);
}
ADOLC_API inline adouble cosh(adouble &&a) {
  adouble temp = (a.value() < 0.0) ? exp(std::move(a)) : exp(-std::move(a));
  return 0.5 * (temp + 1.0 / temp);
}
/*--------------------------------------------------------------------------*/

ADOLC_API inline adouble tanh(const adouble &a) {
  if (a.value() < 0.0) {
    adouble temp = exp(2.0 * a);
    return (temp - 1.0) / (temp + 1.0);
  } else {
    adouble temp = exp((-2.0) * a);
    return (1.0 - temp) / (temp + 1.0);
  }
}
ADOLC_API inline adouble tanh(adouble &&a) {
  if (a.value() < 0.0) {
    adouble temp = exp(2.0 * std::move(a));
    return (temp - 1.0) / (temp + 1.0);
  } else {
    adouble temp = exp((-2.0) * std::move(a));
    return (1.0 - temp) / (temp + 1.0);
  }
}
/*--------------------------------------------------------------------------*/

ADOLC_API adouble asinh(const adouble &a);
ADOLC_API adouble asinh(adouble &&a);

ADOLC_API adouble acosh(const adouble &a);
ADOLC_API adouble acosh(adouble &&a);

ADOLC_API adouble atanh(const adouble &a);
ADOLC_API adouble atanh(adouble &&a);

ADOLC_API adouble erf(const adouble &a);
ADOLC_API adouble erf(adouble &&a);

ADOLC_API adouble erfc(const adouble &a);
ADOLC_API adouble erfc(adouble &&a);

ADOLC_API adouble ceil(const adouble &a);
ADOLC_API adouble ceil(adouble &&a);

ADOLC_API adouble floor(const adouble &a);
ADOLC_API adouble floor(adouble &&a);

ADOLC_API adouble fabs(const adouble &a);
ADOLC_API adouble fabs(adouble &&a);

ADOLC_API inline adouble abs(const adouble &a) { return fabs(a); }
ADOLC_API inline adouble abs(adouble &&a) { return fabs(std::move(a)); }

/*--------------------------------------------------------------------------*/
/* Min and Max */

ADOLC_API adouble fmin(const adouble &a, const adouble &b);
ADOLC_API adouble fmin(adouble &&a, const adouble &b);
ADOLC_API adouble fmin(const adouble &a, adouble &&b);
ADOLC_API inline adouble fmin(adouble &&a, adouble &&b) {
  return fmin(std::move(a), b);
}
ADOLC_API inline adouble fmin(const double coval, const adouble &a) {
  return fmin(adouble(coval), a);
}
ADOLC_API inline adouble fmin(const double coval, adouble &&a) {
  return fmin(adouble(coval), std::move(a));
}
ADOLC_API inline adouble fmin(const adouble &a, const double coval) {
  return fmin(a, adouble(coval));
}
ADOLC_API inline adouble fmin(adouble &&a, const double coval) {
  return fmin(std::move(a), adouble(coval));
}

ADOLC_API inline adouble min(const adouble &a, const adouble &b) {
  return fmin(a, b);
}
ADOLC_API inline adouble min(adouble &&a, const adouble &b) {
  return fmin(std::move(a), b);
}
ADOLC_API inline adouble min(const adouble &a, adouble &&b) {
  return fmin(a, std::move(b));
}
ADOLC_API inline adouble min(adouble &&a, adouble &&b) {
  return fmin(std::move(a), b);
}
ADOLC_API inline adouble min(const double coval, const adouble &a) {
  return fmin(coval, a);
}
ADOLC_API inline adouble min(const double coval, adouble &&a) {
  return fmin(coval, std::move(a));
}
ADOLC_API inline adouble min(const adouble &a, const double coval) {
  return fmin(a, coval);
}
ADOLC_API inline adouble min(adouble &&a, const double coval) {
  return fmin(std::move(a), coval);
}

/*--------------------------------------------------------------------------*/

ADOLC_API inline adouble fmax(const adouble &a, const adouble &b) {
  return (-fmin(-a, -b));
}
ADOLC_API inline adouble fmax(adouble &&a, const adouble &b) {
  return (-fmin(-std::move(a), -b));
}
ADOLC_API inline adouble fmax(const adouble &a, adouble &&b) {
  return (-fmin(-a, -std::move(b)));
}
ADOLC_API inline adouble fmax(adouble &&a, adouble &&b) {
  return fmax(std::move(a), b);
}
ADOLC_API inline adouble fmax(const double coval, const adouble &a) {
  return (-fmin(-coval, -a));
}
ADOLC_API inline adouble fmax(const double coval, adouble &&a) {
  return (-fmin(-coval, -std::move(a)));
}
ADOLC_API inline adouble fmax(const adouble &a, const double coval) {
  return (-fmin(-a, -coval));
}
ADOLC_API inline adouble fmax(adouble &&a, const double coval) {
  return (-fmin(-std::move(a), -coval));
}

ADOLC_API inline adouble max(const adouble &a, const adouble &b) {
  return fmax(a, b);
}

ADOLC_API inline adouble max(adouble &&a, const adouble &b) {
  return fmax(std::move(a), b);
}
ADOLC_API inline adouble max(const adouble &a, adouble &&b) {
  return fmax(a, std::move(b));
}

ADOLC_API inline adouble max(adouble &&a, adouble &&b) {
  return fmax(std::move(a), b);
}
ADOLC_API inline adouble max(const double coval, const adouble &a) {
  return fmax(coval, a);
}
ADOLC_API inline adouble max(const double coval, adouble &&a) {
  return fmax(coval, std::move(a));
}
ADOLC_API inline adouble max(const adouble &a, const double coval) {
  return fmax(a, coval);
}
ADOLC_API inline adouble max(adouble &&a, const double coval) {
  return fmax(std::move(a), coval);
}

/*--------------------------------------------------------------------------*/
/* ldexp and frexp */

ADOLC_API inline adouble ldexp(const adouble &a, const int exp) {
  return a * ldexp(1.0, exp);
}
ADOLC_API inline adouble ldexp(adouble &&a, const int exp) {
  return a * ldexp(1.0, exp);
}

/*--------------------------------------------------------------------------*/

ADOLC_API inline adouble frexp(const adouble &a, int *exp) {
  double coval = std::frexp(a.value(), exp);
  return adouble(coval);
}

/*---------------------------------------------------------------*/
/* Conditional assignments */

ADOLC_API void condassign(adouble &res, const adouble &cond,
                          const adouble &arg1, const adouble &arg2);
ADOLC_API inline void condassign(double &res, const double &cond,
                                 const double &arg1, const double &arg2) {
  res = cond > 0 ? arg1 : arg2;
}
/*---------------------------------------------------------------*/
ADOLC_API void condassign(adouble &res, const adouble &cond,
                          const adouble &arg);
ADOLC_API inline void condassign(double &res, const double &cond,
                                 const double &arg) {
  res = cond > 0 ? arg : res;
}
/*---------------------------------------------------------------*/
ADOLC_API void condeqassign(adouble &res, const adouble &cond,
                            const adouble &arg1, const adouble &arg2);
ADOLC_API inline void condeqassign(double &res, const double &cond,
                                   const double &arg1, const double &arg2) {
  res = cond >= 0 ? arg1 : arg2;
}
/*---------------------------------------------------------------*/
ADOLC_API inline void condeqassign(double &res, const double &cond,
                                   const double &arg) {
  res = cond >= 0 ? arg : res;
}
ADOLC_API void condeqassign(adouble &res, const adouble &cond,
                            const adouble &arg);

/*---------------------------------------------------------------*/
/* power function */
ADOLC_API adouble pow(const adouble &a, const double exp);
ADOLC_API adouble pow(adouble &&a, const double exp);
ADOLC_API inline adouble pow(double coval, const adouble &a) {
  adouble ret;
  if (coval <= 0)
    ADOLCError::fail(ADOLCError::ErrorType::NONPOSITIVE_BASIS,
                     CURRENT_LOCATION);

  condassign(ret, adouble{coval}, exp(a * ADOLC_MATH_NSP::log(coval)),
             adouble{ADOLC_MATH_NSP::pow(coval, a.value())});

  return ret;
}
ADOLC_API inline adouble pow(const adouble &a, const adouble &b) {
  assert((a.value() >= 0) && "\nADOL-C message: negative basis deactivated\n ");
  assert(a.value() != 0 && "\nADOL-C message: zero basis deactivated\n ");

  adouble a1, a2, ret;

  condassign(a1, -b, adouble{ADOLC_MATH_NSP::pow(a.value(), b.value())},
             pow(a, b.value()));
  condassign(a2, fabs(a), pow(a, b.value()), a1);
  condassign(ret, a, exp(b * log(a)), a2);
  return ret;
}

/*---------------------------------------------------------------*/
/* atan(x, y) */
ADOLC_API inline adouble atan2(const adouble &a, const adouble &b) {
  adouble a1, a2, ret, sy;
  const double pihalf = ADOLC_MATH_NSP::asin(1.0);
  condassign(sy, a, adouble{1.0}, adouble{-1.0});
  condassign(a1, b, atan(a / b), atan(a / b) + sy * 2 * pihalf);
  condassign(a2, fabs(a), sy * pihalf - atan(b / a), adouble{0.0});
  condassign(ret, fabs(b) - fabs(a), a1, a2);
  return ret;
}

/*---------------------------------------------------------------*/
/* Advector functions  */
// copies src to dest; both should be of size "size"
void ADOLC_API adolc_vec_copy(adouble *const dest, const adouble *const src,
                              size_t size);

// computes canonical scalarproduct, src and dest must have size "size"
void ADOLC_API adolc_vec_dot(adouble *const dest, const adouble *const src,
                             size_t size);

// res = a*vec_a + vec_b, vec_a and vec_b must have same size "size"
void ADOLC_API adolc_vec_axpy(adouble *const res, const adouble &a,
                              const adouble *const vec_a,
                              const adouble *const vec_b, size_t size);

/**
 * PDOUBLE ARTIHEMTICS
 */

/*--------------------------------------------------------------------------*/
/* Arithmetic assignments */
ADOLC_API inline adouble &adouble::operator+=(const pdouble &p) {
  return *this += adouble(p);
}
ADOLC_API inline adouble &adouble::operator-=(const pdouble &p) {
  return *this -= adouble(p);
}
ADOLC_API inline adouble &adouble::operator*=(const pdouble &p) {
  return *this *= adouble(p);
}
ADOLC_API inline adouble &adouble::operator/=(const pdouble &p) {
  return *this /= adouble(p);
}

/*--------------------------------------------------------------------------*/
/* sign operators */
ADOLC_API inline adouble operator-(const pdouble &p) { return -adouble(p); }
ADOLC_API inline adouble operator+(const pdouble &p) { return adouble(p); };

/*--------------------------------------------------------------------------*/
/* Binary Operations */
ADOLC_API inline adouble operator+(const pdouble &p, const adouble &a) {
  return a + adouble(p);
};
ADOLC_API inline adouble operator+(const adouble &a, const pdouble &p) {
  return a + adouble(p);
};
ADOLC_API inline adouble operator+(const pdouble &p, const double coval) {
  return coval + adouble(p);
}
ADOLC_API inline adouble operator+(const double coval, const pdouble &p) {
  return coval + adouble(p);
}
/*--------------------------------------------------------------------------*/
ADOLC_API inline adouble operator-(const adouble &a, const pdouble &p) {
  return a - adouble(p);
}
ADOLC_API inline adouble operator-(const pdouble &p, const adouble &a) {
  return (-a) + adouble(p);
}
ADOLC_API inline adouble operator-(const pdouble &p, const double coval) {
  return adouble(p) - coval;
}
ADOLC_API inline adouble operator-(const double coval, const pdouble &p) {
  return coval - adouble(p);
}
/*--------------------------------------------------------------------------*/
ADOLC_API inline adouble operator*(const adouble &a, const pdouble &p) {
  return a * adouble(p);
}
ADOLC_API inline adouble operator*(const pdouble &p, const adouble &a) {
  return a * adouble(p);
}
ADOLC_API inline adouble operator*(const pdouble &p, const double coval) {
  return coval * adouble(p);
}
ADOLC_API inline adouble operator*(const double coval, const pdouble &p) {
  return coval * adouble(p);
}
/*--------------------------------------------------------------------------*/
ADOLC_API inline adouble operator/(const pdouble &p, const adouble &a) {
  return adouble(p) / a;
}
ADOLC_API inline adouble operator/(const adouble &a, const pdouble &p) {
  return a / adouble(p);
}
ADOLC_API inline adouble operator/(const pdouble &p, const double coval) {
  return adouble(p) / coval;
}
ADOLC_API inline adouble operator/(const double coval, const pdouble &p) {
  return coval / adouble(p);
}

/*--------------------------------------------------------------------------*/
/* Comparions */
#ifdef ADOLC_ADVANCED_BRANCHING
ADOLC_API inline adouble operator!=(const adouble &a, const pdouble &p) {
  return a != adouble(p);
}
ADOLC_API inline adouble operator!=(const pdouble &p, const adouble &a) {
  return adouble(p) != a;
}

ADOLC_API inline adouble operator==(const adouble &a, const pdouble &p) {
  return a == adouble(p);
}
ADOLC_API inline adouble operator==(const pdouble &p, const adouble &a) {
  return adouble(p) == a;
}

ADOLC_API inline adouble operator<=(const adouble &a, const pdouble &p) {
  return a <= adouble(p);
}
ADOLC_API inline adouble operator<=(const pdouble &p, const adouble &a) {
  return adouble(p) <= a;
}

ADOLC_API inline adouble operator>=(const adouble &a, const pdouble &p) {
  return a >= adouble(p);
}
ADOLC_API inline adouble operator>=(const pdouble &p, const adouble &a) {
  return adouble(p) >= a;
}

ADOLC_API inline adouble operator>(const adouble &a, const pdouble &p) {
  return a > adouble(p);
}
ADOLC_API inline adouble operator>(const pdouble &p, const adouble &a) {
  return adouble(p) > a;
}
ADOLC_API inline adouble operator<(const adouble &a, const pdouble &p) {
  return a < adouble(p);
}
ADOLC_API inline adouble operator<(const pdouble &p, const adouble &a) {
  return adouble(p) < a;
}
#else // ADOLC_ADVANCED_BRANCHING

ADOLC_API inline bool operator!=(const adouble &a, const pdouble &p) {
  return a != adouble(p);
}
ADOLC_API inline bool operator!=(const pdouble &p, const adouble &a) {
  return adouble(p) != a;
}

ADOLC_API inline bool operator==(const adouble &a, const pdouble &p) {
  return a == adouble(p);
}
ADOLC_API inline bool operator==(const pdouble &p, const adouble &a) {
  return adouble(p) == a;
}

ADOLC_API inline bool operator<=(const adouble &a, const pdouble &p) {
  return a <= adouble(p);
}
ADOLC_API inline bool operator<=(const pdouble &p, const adouble &a) {
  return adouble(p) <= a;
}

ADOLC_API inline bool operator>=(const adouble &a, const pdouble &p) {
  return a >= adouble(p);
}
ADOLC_API inline bool operator>=(const pdouble &p, const adouble &a) {
  return adouble(p) >= a;
}

ADOLC_API inline bool operator>(const adouble &a, const pdouble &p) {
  return a > adouble(p);
}
ADOLC_API inline bool operator>(const pdouble &p, const adouble &a) {
  return adouble(p) > a;
}

ADOLC_API inline bool operator<(const adouble &a, const pdouble &p) {
  return a < adouble(p);
}
ADOLC_API inline bool operator<(const pdouble &p, const adouble &a) {
  return adouble(p) < a;
}

#endif // ADOLC_ADVANCED_BRANCHING

/** @brief This is an overload of std::isnormal for pdoubles and not traced on
 * the tape. The value of the pdouble on the current tape is passed to
 * std::isnormal.
 * @param p pdouble to check whether its value on the tape is normal
 * @return whether the pdouble value is normal
 */
ADOLC_API inline bool isnormal(const pdouble &p) {
  return std::isnormal(p.value());
}

/** @brief This is an overload of std::isnan for pdoubles and not traced on
 * the tape. The value of the pdouble on the current tape is passed to
 * std::isnan.
 * @param p pdouble to check whether its value on the tape is nan
 * @return whether the pdouble value is nan
 */
ADOLC_API inline bool isnan(const pdouble &p) { return std::isnan(p.value()); }

/** @brief This is an overload of std::isinf for pdoubles and not traced on
 * the tape. The value of the pdouble on the current tape is passed to
 * std::isinf.
 * @param p pdouble to check whether its value on the tape is inf
 * @return whether the pdouble value is inf
 */
ADOLC_API inline bool isinf(const pdouble &p) { return std::isinf(p.value()); }

/** @brief This is an overload of std::isfinite for pdoubles and not traced on
 * the tape. The value of the pdouble on the current tape is passed to
 * std::isfinite.
 * @param p pdouble to check whether its value on the tape is finite
 * @return whether the pdouble value is finite
 */
ADOLC_API inline bool isfinite(const pdouble &p) {
  return std::isfinite(p.value());
}

/*--------------------------------------------------------------------------*/
/* unary operators */
ADOLC_API inline adouble exp(const pdouble &p) { return exp(adouble(p)); }
ADOLC_API inline adouble log(const pdouble &p) { return log(adouble(p)); }
ADOLC_API inline adouble log10(const pdouble &p) { return log10(adouble(p)); }
ADOLC_API inline adouble sqrt(const pdouble &p) { return sqrt(adouble(p)); }
ADOLC_API inline adouble cbrt(const pdouble &p) { return cbrt(adouble(p)); }
ADOLC_API inline adouble sin(const pdouble &p) { return sin(adouble(p)); }
ADOLC_API inline adouble cos(const pdouble &p) { return cos(adouble(p)); }
ADOLC_API inline adouble tan(const pdouble &p) { return tan(adouble(p)); }
ADOLC_API inline adouble asin(const pdouble &p) { return asin(adouble(p)); }
ADOLC_API inline adouble acos(const pdouble &p) { return acos(adouble(p)); }
ADOLC_API inline adouble atan(const pdouble &p) { return atan(adouble(p)); }
ADOLC_API inline adouble sinh(const pdouble &p) { return sinh(adouble(p)); }
ADOLC_API inline adouble cosh(const pdouble &p) { return cosh(adouble(p)); }
ADOLC_API inline adouble tanh(const pdouble &p) { return tanh(adouble(p)); }
ADOLC_API inline adouble asinh(const pdouble &p) { return asinh(adouble(p)); }
ADOLC_API inline adouble acosh(const pdouble &p) { return acosh(adouble(p)); }
ADOLC_API inline adouble atanh(const pdouble &p) { return atanh(adouble(p)); }
ADOLC_API inline adouble erf(const pdouble &p) { return erf(adouble(p)); }
ADOLC_API inline adouble erfc(const pdouble &p) { return erfc(adouble(p)); }
ADOLC_API inline adouble fabs(const pdouble &p) { return fabs(adouble(p)); }
ADOLC_API inline adouble abs(const pdouble &p) { return fabs(adouble(p)); }
ADOLC_API inline adouble ceil(const pdouble &p) { return ceil(adouble(p)); }
ADOLC_API inline adouble floor(const pdouble &p) { return floor(adouble(p)); }

/*--------------------------------------------------------------------------*/
/* Min and Max */
ADOLC_API inline adouble fmin(const adouble &a, const pdouble &p) {
  return fmin(a, adouble(p));
}
ADOLC_API inline adouble fmin(const pdouble &p, const adouble &a) {
  return fmin(adouble(p), a);
}
ADOLC_API inline adouble fmin(const pdouble &p, const pdouble &q) {
  return fmin(adouble(p), adouble(q));
}
ADOLC_API inline adouble fmin(const double coval, const pdouble &p) {
  return fmin(coval, adouble(p));
}
ADOLC_API inline adouble fmin(const pdouble &p, const double coval) {
  return fmin(adouble(p), coval);
}

ADOLC_API inline adouble min(const adouble &a, const pdouble &p) {
  return fmin(a, p);
}
ADOLC_API inline adouble min(const pdouble &p, const adouble &a) {
  return fmin(p, a);
}
ADOLC_API inline adouble min(const pdouble &p, const pdouble &q) {
  return fmin(p, q);
}
ADOLC_API inline adouble min(const double coval, const pdouble &p) {
  return fmin(coval, p);
}
ADOLC_API inline adouble min(const pdouble &p, const double coval) {
  return fmin(p, coval);
}

/*--------------------------------------------------------------------------*/
ADOLC_API inline adouble fmax(const adouble &a, const pdouble &p) {
  return fmax(a, adouble(p));
}
ADOLC_API inline adouble fmax(const pdouble &p, const adouble &a) {
  return fmax(adouble(p), a);
}
ADOLC_API inline adouble fmax(const pdouble &p, const pdouble &q) {
  return fmax(adouble(p), adouble(q));
}
ADOLC_API inline adouble fmax(const double coval, const pdouble &p) {
  return fmax(coval, adouble(p));
}
ADOLC_API inline adouble fmax(const pdouble &p, const double coval) {
  return fmax(adouble(p), coval);
}

ADOLC_API inline adouble max(const adouble &a, const pdouble &p) {
  return fmax(a, p);
}
ADOLC_API inline adouble max(const pdouble &p, const adouble &a) {
  return fmax(p, a);
}
ADOLC_API inline adouble max(const pdouble &p, const pdouble &q) {
  return fmax(p, q);
}
ADOLC_API inline adouble max(const double coval, const pdouble &p) {
  return fmax(coval, p);
}
ADOLC_API inline adouble max(const pdouble &p, const double coval) {
  return fmax(p, coval);
}

/*--------------------------------------------------------------------------*/
/* ldexp and frexp */
ADOLC_API inline adouble ldexp(const pdouble &p, const int exp) {
  return ldexp(adouble(p), exp);
}
ADOLC_API inline adouble frexp(const pdouble &p, int *exp) {
  return frexp(adouble(p), exp);
}
/*--------------------------------------------------------------------------*/
/* power function */
ADOLC_API inline adouble pow(const adouble &a, const pdouble &p) {
  return pow(a, adouble(p));
}
ADOLC_API inline adouble pow(const pdouble &p, const adouble &a) {
  return pow(adouble(p), a);
}
ADOLC_API inline adouble pow(const pdouble &p, const double coval) {
  return pow(adouble(p), coval);
}

/*--------------------------------------------------------------------------*/
/* atan(x, y) */
ADOLC_API inline adouble atan2(const pdouble &p, const adouble &a) {
  return atan2(adouble(p), a);
}
ADOLC_API inline adouble atan2(const adouble &a, const pdouble &p) {
  return atan2(a, adouble(p));
}

//-----------------------------------------------------------
/* User defined version of logarithm to test extend_quad macro */
ADOLC_API double myquad(double x);

/**
 * @brief Numeric limits for taped active scalars.
 *
 * All methods return `double` because these constants never depend on the
 * independent variables.
 */
template <> struct ADOLC_API std::numeric_limits<adouble> {
  static constexpr bool is_specialized = true;

  static constexpr double min() noexcept {
    return std::numeric_limits<double>::min();
  }

  static constexpr double max() noexcept {
    return std::numeric_limits<double>::max();
  }

  static constexpr double lowest() noexcept {
    return std::numeric_limits<double>::lowest();
  }

  static constexpr int digits = std::numeric_limits<double>::digits;
  static constexpr int digits10 = std::numeric_limits<double>::digits10;
  static constexpr int max_digits10 = std::numeric_limits<double>::max_digits10;
  static constexpr bool is_signed = std::numeric_limits<double>::is_signed;
  static constexpr bool is_integer = std::numeric_limits<double>::is_integer;
  static constexpr bool is_exact = std::numeric_limits<double>::is_exact;
  static constexpr int radix = std::numeric_limits<double>::radix;

  static constexpr double epsilon() noexcept {
    return std::numeric_limits<double>::epsilon();
  }

  static constexpr double round_error() noexcept {
    return std::numeric_limits<double>::round_error();
  }

  static constexpr int min_exponent = std::numeric_limits<double>::min_exponent;
  static constexpr int min_exponent10 =
      std::numeric_limits<double>::min_exponent10;
  static constexpr int max_exponent = std::numeric_limits<double>::max_exponent;
  static constexpr int max_exponent10 =
      std::numeric_limits<double>::max_exponent10;

  static constexpr bool has_infinity =
      std::numeric_limits<double>::has_infinity;
  static constexpr bool has_quiet_NaN =
      std::numeric_limits<double>::has_quiet_NaN;
  static constexpr bool has_signaling_NaN =
      std::numeric_limits<double>::has_signaling_NaN;
  static constexpr float_denorm_style has_denorm =
      std::numeric_limits<double>::has_denorm;
  static constexpr bool has_denorm_loss =
      std::numeric_limits<double>::has_denorm_loss;

  static constexpr double infinity() noexcept {
    return std::numeric_limits<double>::infinity();
  }

  static constexpr double quiet_NaN() noexcept {
    return std::numeric_limits<double>::quiet_NaN();
  }

  static constexpr double signaling_NaN() noexcept {
    return std::numeric_limits<double>::signaling_NaN();
  }

  static constexpr double denorm_min() noexcept {
    return std::numeric_limits<double>::denorm_min();
  }

  static constexpr bool is_iec559 = std::numeric_limits<double>::is_iec559;
  static constexpr bool is_bounded = std::numeric_limits<double>::is_bounded;
  static constexpr bool is_modulo = std::numeric_limits<double>::is_modulo;

  static constexpr bool traps = std::numeric_limits<double>::traps;
  static constexpr bool tinyness_before =
      std::numeric_limits<double>::tinyness_before;
  static constexpr float_round_style round_style =
      std::numeric_limits<double>::round_style;
};

#endif // ADOLC_AD_TYPES_H
