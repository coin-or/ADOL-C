/*----------------------------------------------------------------------------
 ADOL-C -- Automatic Differentiation by Overloading in C++
 File:     drivers/psdrivers.cpp
 Revision: $Id$
 Contents: Easy to use drivers for piecewise smooth functions
           (with C and C++ callable interfaces including Fortran
            callable versions).

 Copyright (c) Andrea Walther, Sabrina Fiege

 This file is part of ADOL-C. This software is provided as open source.
 Any use, reproduct ion, or distribution of the software constitutes
 recipient's acceptance of the terms of the accompanying license file.

----------------------------------------------------------------------------*/
#include <adolc/adalloc.h>
#include <adolc/adolcerror.h>
#include <adolc/drivers/psdrivers.h>
#include <adolc/dvlparms.h>
#include <adolc/interfaces.h>
#include <adolc/internal/common.h>
#include <adolc/tape_interface.h>
#include <cmath>
#include <span>
#include <vector>

using ADOLC::Matrix;

BEGIN_C_DECLS

/****************************************************************************/
/*                                                 DRIVERS FOR PS FUNCTIONS */

/*--------------------------------------------------------------------------*/
/*                                                          abs-normal form */
int abs_normal(short tag,       /* tape identifier */
               int m,           /* number od dependents   */
               int n,           /* number of independents */
               int swchk,       /* number of switches (check) */
               const double *x, /* base point */
               double *y,       /* function value */
               double *z,       /* switching variables */
               double **Y,      /* m times n */
               double **J,      /* m times s */
               double **Z,      /* s times n */
               double **L)      /* s times s (lowtri) */
{

  const size_t s = get_num_switches(tag);
  /* This check is required because the user is probably allocating his
   * arrays sigma, cz, Z, L, Y, J according to swchk */
  if (s != to_size_t(swchk))
    ADOLCError::fail(
        ADOLCError::ErrorType::SWITCHES_MISMATCH, CURRENT_LOCATION,
        ADOLCError::FailInfo{.info1 = tag, .info3 = swchk, .info6 = s});

  zos_pl_forward(tag, m, n, 1, x, y, z);

  // Build (lagrange) weights of size (m+s)xm and (m+s)xs such that they combine
  // to an identity of size (m+s)x(m+s) to obtain all entries of Y,J,Z,L at
  // once. Fill in the row pointers provided by the user to the respective
  // results. Notice that the weight row vectors are ordered [dep vars, switch
  // vars]. Therefore the first m rows of the results/resultsSwitch are for Y
  // and J, while the following s rows are for Z and L.
  std::vector<double> lagrange_mem((m + s) * (m), 0.0);
  std::vector<double *> lagrange(m + s);
  std::vector<double> lagrangeSwitch_mem((m + s) * (s), 0.0);
  std::vector<double *> lagrangeSwitch(m + s);
  std::vector<double *> results(m + s);
  std::vector<double *> resultsSwitch(m + s);
  for (size_t depRow = 0; depRow < static_cast<size_t>(m); depRow++) {
    lagrange[depRow] = lagrange_mem.data() + depRow * m;
    lagrange[depRow][depRow] = 1.0;
    lagrangeSwitch[depRow] = lagrangeSwitch_mem.data() + depRow * s;
    results[depRow] = Y[depRow];
    resultsSwitch[depRow] = J[depRow];
  }
  for (size_t switchRow = 0; switchRow < s; switchRow++) {
    lagrange[m + switchRow] = lagrange_mem.data() + (m + switchRow) * m;
    lagrangeSwitch[m + switchRow] =
        lagrangeSwitch_mem.data() + (m + switchRow) * s;
    lagrangeSwitch[m + switchRow][switchRow] = 1.0;
    results[m + switchRow] = Z[switchRow];
    resultsSwitch[m + switchRow] = L[switchRow];
  }

  fov_pl_reverse(tag, m, n, static_cast<int>(s), m + static_cast<int>(s),
                 lagrange.data(), lagrangeSwitch.data(), results.data(),
                 resultsSwitch.data());
  return 0;
}

/*--------------------------------------------------------------------------*/
/*                                              directional_active_gradient */
/*                                                                          */
int directional_active_gradient(short tag,       /* trace identifier */
                                int n,           /* number of independents */
                                const double *x, /* value of independents */
                                const double *d, /* direction */
                                double *g,     /* directional active gradient */
                                short *sigma_g /* sigma of g */
) {
  int max_dk, keep;
  double max_entry, y, by;
  /* double *z;
  double **E, **grad, **gradu; */

  keep = 1;
  by = 1;

  const size_t s = get_num_switches(tag);
  std::vector<double> z(s);

  Matrix<double> grad{1, to_size_t(n)};
  Matrix<double> gradu = s > 0 ? Matrix<double>(s, n) : Matrix<double>();
  Matrix<double> E{to_size_t(n)};

  max_dk = 0;
  max_entry = -1;
  for (int i = 0; i < n; i++) {
    E[i][0] = d[i];
    if (max_entry < fabs(d[i])) {
      max_dk = i;
      max_entry = fabs(d[i]);
    }
  }

  int k = 1;
  bool done = 0;
  int j = 0;

  while ((k < 6) && (done == 0)) {
    fov_pl_forward(tag, 1, n, k, x, E.data(), &y, grad.data(), z.data(),
                   gradu.data(), sigma_g);

    size_t sum = 0;
    for (size_t i = 0; i < s; i++) {
      sum += abs(sigma_g[i]);
    }

    if (sum == s) {
      zos_pl_forward(tag, 1, n, keep, x, &y, z.data());
      // the cast is necessary since the type signature uses "int". Its now
      // explicit.
      fos_pl_sig_reverse(tag, 1, n, static_cast<int>(s), sigma_g, &by, g);
      done = 1;
    } else {
      if (j == max_dk)
        j++;
      E[j][k] = 1;
      j++;
      k++;
    }
  }

  if (done == 0)
    ADOLCError::fail(ADOLCError::ErrorType::DIRGRAD_NOT_ENOUGH_DIRS,
                     CURRENT_LOCATION);
  return 0;
}

END_C_DECLS

namespace ADOLC {
template <>
int abs_normal<UpdateConsts::True>(short tapeId, std::span<const double> x,
                                   AbsNormalForm &anf) {
  int rc = ::abs_normal(
      tapeId, static_cast<int>(anf.dims().m), static_cast<int>(anf.dims().n),
      static_cast<int>(anf.dims().s), x.data(), anf.y.data(), anf.z.data(),
      anf.Y.data(), anf.J.data(), anf.Z.data(), anf.L.data());
  anf.updateCy();
  anf.updateCz();
  return rc;
}

template <>
int abs_normal<UpdateConsts::False>(short tapeId, std::span<const double> x,
                                    AbsNormalForm &anf) {
  int rc = ::abs_normal(
      tapeId, static_cast<int>(anf.dims().m), static_cast<int>(anf.dims().n),
      static_cast<int>(anf.dims().s), x.data(), anf.y.data(), anf.z.data(),
      anf.Y.data(), anf.J.data(), anf.Z.data(), anf.L.data());
  return rc;
}

/**
 * @brief Internal helper that fills a reduced dense abs-normal form.
 *
 * Evaluates the tape at @p x to obtain the dependent values and all switching
 * variables, calls @p selectKeptSwitches to obtain the mask of abs-linearized
 * switches, validates the mask against the tape, and recovers the reduced
 * blocks and values. The caller is responsible for the optional update of
 * `cy` and `cz`.
 */
int _abs_normal_reduced(
    short tapeId, std::span<const double> x, ReducedAbsNormalForm &anf,
    std::function<std::vector<bool>(std::span<const double> x,
                                    std::span<const double> y,
                                    std::span<const double> z)>
        selectKeptSwitches) {

  const auto shapes = anf.dims();
  const size_t s = get_num_switches(tapeId);
  if (s != shapes.s_full)
    ADOLCError::fail(
        ADOLCError::ErrorType::SWITCHES_MISMATCH, CURRENT_LOCATION,
        ADOLCError::FailInfo{.info1 = tapeId,
                             .info3 = static_cast<int>(shapes.s_full),
                             .info6 = s});

  zos_pl_forward(tapeId, static_cast<int>(shapes.m), static_cast<int>(shapes.n),
                 1, x.data(), anf.y.data(), anf.z_full.data());

  std::vector<bool> isKeptSwitch = selectKeptSwitches(x, anf.y, anf.z_full);
  if (isKeptSwitch.size() != s)
    ADOLCError::fail(
        ADOLCError::ErrorType::SWITCHES_MISMATCH, CURRENT_LOCATION,
        ADOLCError::FailInfo{.info1 = tapeId,
                             .info3 = static_cast<int>(isKeptSwitch.size()),
                             .info6 = s});
  size_t numKeptSwitches =
      std::count(isKeptSwitch.begin(), isKeptSwitch.end(), true);

  anf.resize(shapes.m, shapes.n, numKeptSwitches, s);

  {
    size_t activeIdx = 0;
    for (size_t i = 0; i < s; ++i) {
      if (isKeptSwitch[i]) {
        anf.z[activeIdx++] = anf.z_full[i];
      }
    }
  }

  std::vector<double> lagrange_mem((shapes.m + numKeptSwitches) * (shapes.m),
                                   0.0);
  std::vector<double *> lagrange(shapes.m + numKeptSwitches);

  std::vector<double> lagrangeSwitch_mem(
      (shapes.m + numKeptSwitches) * (numKeptSwitches), 0.0);
  std::vector<double *> lagrangeSwitch(shapes.m + numKeptSwitches);

  std::vector<double *> results(shapes.m + numKeptSwitches);
  std::vector<double *> resultsSwitch(shapes.m + numKeptSwitches);

  for (size_t depRow = 0; depRow < static_cast<size_t>(shapes.m); depRow++) {
    lagrange[depRow] = lagrange_mem.data() + depRow * shapes.m;
    lagrange[depRow][depRow] = 1.0;
    lagrangeSwitch[depRow] =
        lagrangeSwitch_mem.data() + depRow * numKeptSwitches;
    results[depRow] = anf.Y[depRow];
    resultsSwitch[depRow] = anf.J[depRow];
  }

  for (size_t switchRow = 0; switchRow < numKeptSwitches; switchRow++) {
    lagrange[shapes.m + switchRow] =
        lagrange_mem.data() + (shapes.m + switchRow) * shapes.m;
    lagrangeSwitch[shapes.m + switchRow] =
        lagrangeSwitch_mem.data() + (shapes.m + switchRow) * numKeptSwitches;
    lagrangeSwitch[shapes.m + switchRow][switchRow] = 1.0;
    results[shapes.m + switchRow] = anf.Z[switchRow];
    resultsSwitch[shapes.m + switchRow] = anf.L[switchRow];
  }

  fov_pl_reverse_reduced(
      tapeId, static_cast<int>(shapes.m), static_cast<int>(shapes.n),
      static_cast<int>(s), static_cast<int>(shapes.m + numKeptSwitches),
      lagrange.data(), lagrangeSwitch.data(), results.data(),
      resultsSwitch.data(), static_cast<int>(numKeptSwitches), isKeptSwitch);

  return 0;
}

template <>
int abs_normal_reduced<UpdateConsts::True>(
    short tapeId, std::span<const double> x, ReducedAbsNormalForm &anf,
    std::function<std::vector<bool>(std::span<const double> x,
                                    std::span<const double> y,
                                    std::span<const double> z)>
        selectKeptSwitches) {
  int rc = _abs_normal_reduced(tapeId, x, anf, selectKeptSwitches);
  anf.updateCy();
  anf.updateCz();
  return rc;
}

template <>
int abs_normal_reduced<UpdateConsts::False>(
    short tapeId, std::span<const double> x, ReducedAbsNormalForm &anf,
    std::function<std::vector<bool>(std::span<const double> x,
                                    std::span<const double> y,
                                    std::span<const double> z)>
        selectKeptSwitches) {
  return _abs_normal_reduced(tapeId, x, anf, selectKeptSwitches);
}
} // namespace ADOLC
