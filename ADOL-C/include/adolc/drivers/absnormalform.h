#ifndef ADOLC_ABSNORMALFORM_H
#define ADOLC_ABSNORMALFORM_H

#include <adolc/adolcexport.h>
#include <adolc/drivers/absnormalformconcept.h>
#include <adolc/tape_interface.h>
#include <cmath>
#include <cstddef>
#include <vector>

namespace ADOLC {

/**
 * @brief Stores the principal dimensions of a dense abs-normal form.
 *
 * The three entries record the sizes of the abs-normal form blocks:
 * - `m`: number of dependent variables
 * - `n`: number of independent variables
 * - `s`: number of switching variables
 */
struct DenseShape : ANFShape {
  size_t m{};
  size_t n{};
  size_t s{};

  constexpr DenseShape() = default;
  constexpr DenseShape(size_t m, size_t n, size_t s) : m(m), n(n), s(s) {}
};

DenseShape getShapeFromTape(short tapeId);

/**
 * @brief Stores dimensions for a reduced abs-normal form.
 *
 * Extends `DenseShape` with `s_full`, the total number of switching variables
 * recorded on the tape.
 */
struct ReducedDenseShape : DenseShape {
  size_t s_full{};

  constexpr ReducedDenseShape() = default;
  constexpr ReducedDenseShape(size_t m, size_t n, size_t s, size_t s_full)
      : DenseShape(m, n, s), s_full(s_full) {}
};

/**
 * @brief Dense abs-normal form container backed by contiguous storage.
 *
 * The flat `*_storage` vectors own the matrix entries, while `Y`, `J`, `Z`,
 * and `L` provide row-pointer views compatible with the existing driver
 * interfaces.
 */
struct AbsNormalForm {
  using Shape = DenseShape;

  /// Principal dimensions of the represented abs-normal form.
  Shape shape{};

  /// Row-pointer view of the `m x n` block `Y`.
  std::vector<double *> Y;
  /// Row-pointer view of the `m x s` block `J`.
  std::vector<double *> J;
  /// Row-pointer view of the `s x n` block `Z`.
  std::vector<double *> Z;
  /// Row-pointer view of the `s x s` block `L`.
  std::vector<double *> L;

  /// Owning contiguous storage for `Y`.
  std::vector<double> Y_storage;
  /// Owning contiguous storage for `J`.
  std::vector<double> J_storage;
  /// Owning contiguous storage for `Z`.
  std::vector<double> Z_storage;
  /// Owning contiguous storage for `L`.
  std::vector<double> L_storage;

  /// Constant term of the switching equations.
  std::vector<double> cz;
  /// Constant term of the dependent equations.
  std::vector<double> cy;
  /// Dependent values at the evaluation point.
  std::vector<double> y;
  /// Switching-variable values at the evaluation point.
  std::vector<double> z;

  ~AbsNormalForm() = default;
  AbsNormalForm() = default;

  /**
   * @brief Construct a dense abs-normal form with the requested principal
   * dimensions.
   *
   * Storage is allocated immediately using the same semantics as `resize()`.
   */
  explicit AbsNormalForm(Shape dims) { resize(dims); }

  AbsNormalForm(AbsNormalForm &&) = default;
  AbsNormalForm &operator=(AbsNormalForm &&) = default;

  AbsNormalForm(const AbsNormalForm &) = delete;
  AbsNormalForm &operator=(const AbsNormalForm &) = delete;

  /**
   * @brief Allocate an abs-normal form using the dimensions of a recorded tape.
   *
   * @param tapeId Tape identifier whose dependent, independent, and switching
   * counts determine the returned principal dimensions.
   */
  static AbsNormalForm fromTape(short tapeId) {
    return AbsNormalForm(getShapeFromTape(tapeId));
  }

  /**
   * @brief Report whether all principal dimensions are zero.
   *   */
  bool empty() const { return shape.m == 0 && shape.n == 0 && shape.s == 0; }

  /**
   * @brief Clear all stored data and reset the principal dimensions to
   * `{0, 0, 0}`.
   *
   * All owning buffers and row-pointer views become empty.
   */
  void clear();

  /// @brief Return the principal abs-normal form dimensions.
  Shape dims() const { return shape; }

  /** @brief Compute `cy = y - J|z|` from the current data. */
  void updateCy() {
    cy = y;
    for (size_t depRow = 0; depRow < dims().m; ++depRow) {
      for (size_t col = 0; col < dims().s; ++col) {
        cy[depRow] -= J[depRow][col] * std::fabs(z[col]);
      }
    }
  }

  /** @brief Compute `cz = z - L|z|` from the current data. */
  void updateCz() {
    cz = z;
    for (size_t switchRow = 0; switchRow < dims().s; ++switchRow) {
      for (size_t col = 0; col < dims().s; ++col) {
        cz[switchRow] -= L[switchRow][col] * std::fabs(z[col]);
      }
    }
  }

  /**
   * @brief Resize the abs-normal form to the given principal
   * dimensions.
   *
   * All owning buffers are resized with vector semantics, and the row-pointer
   * views are rebuilt to point into the resized contiguous storage.
   */
  void resize(Shape dims);
};

/**
 * @brief Dense reduced abs-normal form.
 *
 * `z` stores only the kept switching variables, while `z_full` stores all
 * switching variables recorded on the tape. The selector passed to
 * `abs_normal_reduced` determines which entries are kept.
 */
struct ReducedAbsNormalForm : AbsNormalForm {
  using Shape = ReducedDenseShape;

  /// Principal dimensions including the full switching count.
  Shape shape{};

  /// Full switching-variable values at the evaluation point.
  std::vector<double> z_full;

  ~ReducedAbsNormalForm() = default;
  ReducedAbsNormalForm() = default;

  /**
   * @brief Construct a dense reduced ABS-normal form.
   */
  explicit ReducedAbsNormalForm(Shape dims) { resize(dims); }

  ReducedAbsNormalForm(ReducedAbsNormalForm &&) = default;
  ReducedAbsNormalForm &operator=(ReducedAbsNormalForm &&) = default;

  ReducedAbsNormalForm(const ReducedAbsNormalForm &) = delete;
  ReducedAbsNormalForm &operator=(const ReducedAbsNormalForm &) = delete;

  /**
   * @brief Factory method that constructs a reduced Abs-normal form from an
   * existing tape.
   *
   * Reads `s_full` directly from the tape's switch count and defaults the
   * active switch count `s` to 0.
   */
  static ReducedAbsNormalForm fromTape(short tapeId);

  /**
   * @brief Clear all stored data, including full switching states.
   */
  void clear();

  /// @brief Return the principal and reduced abs-normal form dimensions.
  Shape dims() const { return shape; }

  /**
   * @brief Resize using a Shape struct.
   */
  void resize(Shape dims);

  /**
   * @brief Resize the dense reduced abs-normal form explicitly with 4
   * parameters.
   */
  void resize(size_t m, size_t n, size_t s, size_t s_full);
};

} // namespace ADOLC

#endif // ADOLC_ABSNORMALFORM_H
