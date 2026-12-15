#include <adolc/drivers/absnormalform.h>

namespace ADOLC {

DenseShape getShapeFromTape(short tapeId) {
  const ValueTape &tape = findTape(tapeId);
  return DenseShape{tape.tapestats(TapeInfos::NUM_DEPENDENTS),
                    tape.tapestats(TapeInfos::NUM_INDEPENDENTS),
                    tape.tapestats(TapeInfos::NUM_SWITCHES)};
}
void AbsNormalForm::clear() {
  shape = {};

  Y.clear();
  J.clear();
  Z.clear();
  L.clear();

  Y_storage.clear();
  J_storage.clear();
  Z_storage.clear();
  L_storage.clear();

  y.clear();
  z.clear();
  cy.clear();
  cz.clear();
}

void AbsNormalForm::resize(AbsNormalForm::Shape dims) {
  shape = dims;

  Y_storage.resize(dims.m * dims.n, 0.0);
  J_storage.resize(dims.m * dims.s, 0.0);
  Z_storage.resize(dims.s * dims.n, 0.0);
  L_storage.resize(dims.s * dims.s, 0.0);

  Y.resize(dims.m);
  J.resize(dims.m);
  Z.resize(dims.s);
  L.resize(dims.s);

  for (size_t i = 0; i < dims.m; ++i) {
    Y[i] = dims.n == 0 ? nullptr : Y_storage.data() + (i * dims.n);
  }
  for (size_t i = 0; i < dims.m; ++i) {
    J[i] = dims.s == 0 ? nullptr : J_storage.data() + (i * dims.s);
  }
  for (size_t i = 0; i < dims.s; ++i) {
    Z[i] = dims.n == 0 ? nullptr : Z_storage.data() + (i * dims.n);
  }
  for (size_t i = 0; i < dims.s; ++i) {
    L[i] = dims.s == 0 ? nullptr : L_storage.data() + (i * dims.s);
  }

  y.resize(dims.m, 0.0);
  z.resize(dims.s, 0.0);
  cy.resize(dims.m, 0.0);
  cz.resize(dims.s, 0.0);
}

void ReducedAbsNormalForm::clear() {
  AbsNormalForm::clear();
  shape = {};
  z_full.clear();
}

void ReducedAbsNormalForm::resize(ReducedAbsNormalForm::Shape dims) {
  // Pass the dense base shape to the parent class for the standard buffers.
  AbsNormalForm::resize(static_cast<AbsNormalForm::Shape>(dims));

  shape = dims;
  z_full.resize(dims.s_full, 0.0);
}

void ReducedAbsNormalForm::resize(size_t m, size_t n, size_t s, size_t s_full) {
  resize(Shape(m, n, s, s_full));
}

ReducedAbsNormalForm ReducedAbsNormalForm::fromTape(short tape_id) {
  const ValueTape &tape = findTape(tape_id);

  Shape dims;
  dims.m = tape.tapestats(TapeInfos::NUM_DEPENDENTS);
  dims.n = tape.tapestats(TapeInfos::NUM_INDEPENDENTS);
  dims.s_full = tape.tapestats(TapeInfos::NUM_SWITCHES);
  // The reduced active switch count `s` starts at 0.
  dims.s = 0;

  return ReducedAbsNormalForm(dims);
}

} // namespace ADOLC