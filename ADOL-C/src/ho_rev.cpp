/*----------------------------------------------------------------------------
 ADOL-C -- Automatic Differentiation by Overloading in C++
 File:     ho_rev.cpp
 Revision: $Id$
 Contents: Contains the routines :
           hos_reverse (higher-order-scalar reverse mode):
              define _HOS_
           hos_ov_reverse (higher-order-scalar reverse mode on vectors):
              define _HOS_OV_
           hov_reverse (higher-order-vector reverse mode):
              define _HOV_

 Copyright (c) Andrea Walther, Andreas Griewank, Andreas Kowarz,
               Hristo Mitev, Sebastian Schlenkrich, Jean Utke, Olaf Vogel,
               Kshitij Kulshreshtha

 This file is part of ADOL-C. This software is provided as open source.
 Any use, reproduction, or distribution of the software constitutes
 recipient's acceptance of the terms of the accompanying license file.

----------------------------------------------------------------------------*/

/*****************************************************************************

  There are four basic versions of the procedure `reverse', which
  are optimized for the cases of scalar or vector reverse sweeps
  with first or higher derivatives, respectively. In the calling
  sequence this distinction is apparent from the type of the
  parameters `lagrange' and `results'. The former may be left out
  and the integer parameters `depen', `indep', `degre', and `nrows'
  must be set or default according to the following matrix of
  calling cases.

           no lagrange         double* lagrange     double** lagrange

double*   gradient of scalar   weight vector times    infeasible
results   valued function      Jacobian product       combination

          ( depen = 1 ,         ( depen > 0 ,
            degre = 0 ,           degre = 0 ,              ------
            nrows = 1 )           nrows = 1 )

double**  Jacobian of vector   weight vector times     weight matrix
results   valued function      Taylor-Jacobians        times Jacobian

          ( 0 < depen           ( depen > 0 ,          ( depen > 0 ,
              = nrows ,           degre > 0 ,            degre = 0 ,
            degre = 0 )           nrows = 1 )            nrows > 0 )

double*** full family of         ------------          weight matrix x
results   Taylor-Jacobians       ------------          Taylor Jacobians

*****************************************************************************/

/****************************************************************************/
/*                                                                   MACROS */
#undef _ADOLC_VECTOR_

/*--------------------------------------------------------------------------*/
#ifdef _HOS_
#define GENERATED_FILENAME "hos_reverse"

#define RESULTS(l, indexi, k) results[indexi][k]
#define LAGRANGE(l, indexd, k) lagrange[indexd][k]

#define HOV_INC(T, degree)                                                     \
  {                                                                            \
  }
#define HOS_OV_INC(T, degree)                                                  \
  {                                                                            \
  }

#define GET_TAYL(loc, depth, p)                                                \
  {                                                                            \
    UPDATE_TAYLORREAD(depth)                                                   \
    evalCtx.get_taylors(rpp_T[loc], depth,                                     \
                        tape.tapestats(TapeInfos::TAY_BUFFER_SIZE));           \
  }

/*--------------------------------------------------------------------------*/
#elif _HOS_OV_
#define GENERATED_FILENAME "hos_ov_reverse"

#define RESULTS(l, indexi, k) results[l][indexi][k]
#define LAGRANGE(l, indexd, k) lagrange[indexd][k]

#define HOV_INC(T, degree) T += degree;
#define HOS_OV_INC(T, degree) T += degree;

// clang-format off
#define GET_TAYL(loc, depth, p)                                                \
  {                                                                            \
    UPDATE_TAYLORREAD(depth * p)                                               \
    evalCtx.get_taylors_p(rpp_T[loc], depth, p,                                \
                          tape.tapestats(TapeInfos::TAY_BUFFER_SIZE));         \
  }
// clang-format on
/*--------------------------------------------------------------------------*/
#elif _HOV_
#define GENERATED_FILENAME "hov_reverse"

#define _ADOLC_VECTOR_

#define RESULTS(l, indexi, k) results[l][indexi][k]
#define LAGRANGE(l, indexd, k) lagrange[l][indexd][k]

#define IF_HOV_
#define ENDIF_HOV_

#define HOV_INC(T, degree) T += degree;
#define HOS_OV_INC(T, degree)

#define GET_TAYL(loc, depth, p)                                                \
  {                                                                            \
    UPDATE_TAYLORREAD(depth)                                                   \
    evalCtx.get_taylors(rpp_T[loc], depth,                                     \
                        tape.tapestats(TapeInfos::TAY_BUFFER_SIZE));           \
  }

#else
#error Error ! Define [_HOS_ | _HOS_OV_ | _HOV_]
#endif

/*--------------------------------------------------------------------------*/
/*                                                     access to variables  */

#if _HOS_OV_
#define ARES *Ares
#define AARG *Aarg
#define AARG1 *Aarg1
#define AARG2 *Aarg2

#define ARES_INC *Ares++
#define AARG_INC *Aarg++
#define AARG1_INC *Aarg1++
#define AARG2_INC *Aarg2++

#define ARES_INC_O Ares++
#define AARG_INC_O Aarg++
#define AARG1_INC_O Aarg1++
#define AARG2_INC_O Aarg2++

#define ASSIGN_A(a, b) a = b;
#define HOS_OV_ASSIGN_A(a, b) a = b;

#else /* _FOV_, _HOS_, _HOV_ */
#define ARES *Ares
#define AARG *Aarg
#define AARG1 *Aarg1
#define AARG2 *Aarg2

#define ARES_INC *Ares++
#define AARG_INC *Aarg++
#define AARG1_INC *Aarg1++
#define AARG2_INC *Aarg2++

#define ARES_INC_O Ares++
#define AARG_INC_O Aarg++
#define AARG1_INC_O Aarg1++
#define AARG2_INC_O Aarg2++

#define ASSIGN_A(a, b) a = b;
#endif

/*--------------------------------------------------------------------------*/
/*                                                              loop stuff  */

#ifdef _HOV_
#define FOR_0_LE_l_LT_pk1 for (int l = 0; l < pk1; l++)
#define FOR_0_LE_l_LT_pk for (int l = 0; l < k; l++)
#elif _FOV_
#define FOR_0_LE_l_LT_pk1 for (int l = 0; l < p; l++)
#define FOR_0_LE_l_LT_pk for (int l = 0; l < k; l++)
#elif _HOS_
#define FOR_0_LE_l_LT_pk1 for (int l = 0; l < k1; l++)
#define FOR_0_LE_l_LT_pk for (int l = 0; l < k; l++)
#elif _HOS_OV_
#define FOR_0_LE_l_LT_pk1 for (int l = 0; l < pk1; l++)
#define FOR_0_LE_l_LT_pk for (int l = 0; l < p * k; l++)
#else
#define FOR_0_LE_l_LT_pk1
#define FOR_0_LE_l_LT_pk
#endif

/*--------------------------------------------------------------------------*/
/*                                                         VEC_COMPUTED_* */
#ifdef _ADOLC_VECTOR
#define VEC_COMPUTED_INIT computed = 0;
#define VEC_COMPUTED_CHECK                                                     \
  if (computed == 0) {                                                         \
    computed = 1;
#define VEC_COMPUTED_END }
#else
#define VEC_COMPUTED_INIT
#define VEC_COMPUTED_CHECK
#define VEC_COMPUTED_END
#endif

/* END Macros */

/****************************************************************************/
/*                                                       NECESSARY INCLUDES */
#include <adolc/adalloc.h>
#include <adolc/adolcerror.h>
#include <adolc/convolut.h>
#include <adolc/dvlparms.h>
#include <adolc/externfcts.h>
#include <adolc/interfaces.h>
#include <adolc/internal/common.h>
#include <adolc/oplate.h>
#include <adolc/tape_interface.h>
#include <adolc/valuetape/infotype.h>
#include <adolc/valuetape/valuetape.h>
#include <cassert>
#include <cmath>
#include <shared_mutex>
#include <utility>

#if defined(ADOLC_DEBUG)
#include <string.h>
#endif /* ADOLC_DEBUG */

using ADOLC::Matrix;
using ADOLC::Tensor;

BEGIN_C_DECLS

/*--------------------------------------------------------------------------*/
/*                                                   Local Static Variables */

#ifdef _HOS_
/***************************************************************************/
/* Higher Order Scalar Reverse Pass.                                       */
/***************************************************************************/
int hos_reverse(short tnum,             /* tape id */
                int depen,              /* consistency chk on # of deps */
                int indep,              /* consistency chk on # of indeps */
                int degre,              /* highest derivative degree  */
                const double *lagrange, /* range weight vector       */
                double **results)       /* matrix of coefficient vectors */
{
  Matrix<double> L{static_cast<size_t>(depen), static_cast<size_t>(degre + 1)};
  for (int i = 0; i < depen; ++i) {
    L[i][0] = lagrange[i];
    for (int j = 1; j <= degre; ++j)
      L[i][j] = 0.0;
  }
  int rc = hos_ti_reverse(tnum, depen, indep, degre, L.data(), results);
  return rc;
}

int hos_ti_reverse(short tnum, /* tape id */
                   int depen,  /* consistency chk on # of deps */
                   int indep,  /* consistency chk on # of indeps */
                   int degre,  /* highest derivative degre  */
                   const double *const *lagrange, /* range weight vectors */
                   double **results) /* matrix of coefficient vectors */

#elif _HOS_OV_

/***************************************************************************/
/* Higher Order Scalar Reverse Pass, Vector Keep.                          */
/***************************************************************************/
int hos_ov_reverse(short tnum, /* tape id */
                   int depen,  /* consistency chk on # of deps */
                   int indep,  /* consistency chk on # of indeps */
                   int degre,  /* highest derivative degre  */
                   int nrows,  /* # of Jacobian rows calculated */
                   const double *const *lagrange, /* range weight vector */
                   double ***results) /* matrix of coefficient vectors */

#elif _HOV_
/***************************************************************************/
/* Higher Order Vector Reverse Pass.                                       */
/***************************************************************************/
int hov_reverse(short tnum, /* tape id */
                int depen,  /* consistency chk on # of deps */
                int indep,  /* consistency chk on # of indeps */
                int degre,  /* highest derivative degre */
                int nrows,  /* # of Jacobian rows calculated */
                const double *const *lagrange, /* domain weight vector */
                double ***results, /* matrix of coefficient vectors */
                short **nonzero)   /* structural sparsity  pattern  */
{
  Tensor<double> L{static_cast<size_t>(nrows), static_cast<size_t>(depen),
                   static_cast<size_t>(degre + 1)};
  for (int k = 0; k < nrows; ++k)
    for (int i = 0; i < depen; ++i) {
      L[k][i][0] = lagrange[k][i];
      for (int j = 1; j <= degre; ++j)
        L[k][i][j] = 0.0;
    }
  int rc = hov_ti_reverse(tnum, depen, indep, degre, nrows, L.data(), results,
                          nonzero);
  return rc;
}

int hov_ti_reverse(
    short tnum,                           /* tape id */
    int depen,                            /* consistency chk on # of deps */
    int indep,                            /* consistency chk on # of indeps */
    int degre,                            /* highest derivative degre */
    int nrows,                            /* # of Jacobian rows calculated */
    const double *const *const *lagrange, /* domain weight vectors */
    double ***results,                    /* matrix of coefficient vectors */
    short **nonzero)                      /* structural sparsity  pattern  */

#endif

{
  using ValInfo = ADOLC::detail::ValInfo<TapeEvaluationContext, ErrorType>;
  using LocInfo = ADOLC::detail::LocInfo<TapeEvaluationContext, ErrorType>;
  using OpInfo = ADOLC::detail::OpInfo<TapeEvaluationContext, ErrorType>;
  ValueTape &tape = findTape(tnum);
  /************************************************************************/
  /*                                                       ALL VARIABLES  */
  unsigned char operation; /* operation code */
  int dc, ret_c = 3;

  locint size = 0;
  locint res = 0;
  locint arg = 0;
  locint arg1 = 0;
  locint arg2 = 0;

  double coval = 0;

  size_t indexi = 0, indexd = 0;

  /* other necessary variables */
  /* double *x = nullptr;
  size_t *jj = nullptr; */
  std::vector<double> x;
  std::vector<size_t> jj;

  /*----------------------------------------------------------------------*/
  /* Taylor stuff */
  double *Tres = nullptr;
  double *Targ = nullptr;
  double *Targ1 = nullptr;
  double *Targ2 = nullptr;
  /* double *rp_Ttemp = nullptr; */
  std::vector<double> rp_Ttemp;
  /* double *rp_Ttemp2 = nullptr; */
  std::vector<double> rp_Ttemp2;
  /* double **rpp_T = nullptr; */
  Matrix<double> rpp_T{};

  /*----------------------------------------------------------------------*/
  /* Adjoint stuff */
  double *Ares = nullptr;
  double *Aarg = nullptr;
  double *Aarg1 = nullptr;
  double *Aarg2 = nullptr;
  /* double *rp_Atemp = nullptr;
  double *rp_Atemp2 = nullptr; */
  std::vector<double> rp_Atemp;
  std::vector<double> rp_Atemp2;
  /* double **rpp_A = nullptr; */
  Matrix<double> rpp_A{};
  double *AP1 = nullptr;
  double *AP2 = nullptr;

  /*----------------------------------------------------------------------*/
  const int k = degre + 1;
  const int k1 = k + 1;
  revreal comp;

#ifdef _HOV_
  const int p = nrows;
  const int pk1 = p * k1;
  const int q = 1;
#elif _HOS_OV_
  const int p = nrows;
  const int pk1 = p * k1;
  const int q = p;
#else
  // We want to store number of directions in edfct. Since we have scalar and
  // vector methods in the same file we have to define nrows for the case that
  // its not declared by the function signature.
  int nrows = 0;
  const int q = 1;
  const int p = 1;
#endif

  /****************************************************************************/
  /*                                          extern diff. function variables */
#if defined(_HOS_)
#define ADOLC_EXT_FCT_U dpp_U
#define ADOLC_EXT_FCT_Z dpp_Z
#define ADOLC_EXT_FCT_POINTER hos_ti_reverse
#define ADOLC_EXT_FCT_COMPLETE                                                 \
  hos_ti_reverse(edfct->tapeId, static_cast<int>(m), static_cast<int>(n),      \
                 degre, dpp_U, dpp_Z, dpp_x, dpp_y)
#else
#define ADOLC_EXT_FCT_U ext_Uq
#define ADOLC_EXT_FCT_Z ext_Zqd
#define ADOLC_EXT_FCT_POINTER hov_reverse
#define ADOLC_EXT_FCT_COMPLETE                                                 \
  hov_reverse(edfct->tapeId, static_cast<int>(m), static_cast<int>(n), degre,  \
              p, ext_Uq, ext_Zqd, ext_nz, dpp_x, dpp_y)
#endif

#if defined(ADOLC_DEBUG)
  /************************************************************************/
  /*                                                       DEBUG MESSAGES */
  fprintf(DIAG_OUT, "Call of %s(..) with tag: %d, n: %d, m %d,\n",
          GENERATED_FILENAME, tnum, indep, depen);

  fprintf(DIAG_OUT, "                    degree: %d\n", degre);
#ifdef _ADOLC_VECTOR_
  fprintf(DIAG_OUT, "                    p: %d\n\n", nrows);
#endif

#endif

  /************************************************************************/
  /*                                                                INITs */

  /*----------------------------------------------------------------------*/
  /* Set up stuff for the tape */

  /* Initialize the Reverse Sweep */
  auto evalCtx = tape.init_sweep<ValueTape::Reverse>();

  if ((to_size_t(depen) != tape.tapestats(TapeInfos::NUM_DEPENDENTS)) ||
      (to_size_t(indep) != tape.tapestats(TapeInfos::NUM_INDEPENDENTS)))
    ADOLCError::fail(ADOLCError::ErrorType::REVERSE_COUNTS_MISMATCH,
                     CURRENT_LOCATION,
                     ADOLCError::FailInfo{
                         .info1 = tape.tapeId(),
                         .info3 = depen,
                         .info4 = indep,
                         .info5 = tape.tapestats(TapeInfos::NUM_DEPENDENTS),
                         .info6 = tape.tapestats(TapeInfos::NUM_INDEPENDENTS)});

  indexi = tape.tapestats(TapeInfos::NUM_INDEPENDENTS) - 1;
  indexd = tape.tapestats(TapeInfos::NUM_DEPENDENTS) - 1;

  /************************************************************************/
  /*                                              MEMORY ALLOCATION STUFF */

  /*----------------------------------------------------------------------*/
#ifdef _HOS_ /* HOS */
  /* Matrix<double> rpp_A_data{tape.tapestats(TapeInfos::NUM_MAX_LIVES),
                            static_cast<size_t>(k1)};
  rpp_A = rpp_A_data.data();
  Matrix<double> rpp_T_data{tape.tapestats(TapeInfos::NUM_MAX_LIVES),
                            static_cast<size_t>(k)};
  rpp_T = rpp_T_data.data(); */
  rpp_A = Matrix<double>(tape.tapestats(TapeInfos::NUM_MAX_LIVES),
                         static_cast<size_t>(k1));
  rpp_T = Matrix<double>(tape.tapestats(TapeInfos::NUM_MAX_LIVES),
                         static_cast<size_t>(k));
  /* std::vector<double> rp_Atemp_data(k1);
  rp_Atemp = rp_Atemp_data.data();
  std::vector<double> rp_Atemp2_data(k1);
  rp_Atemp2 = rp_Atemp2_data.data();
  std::vector<double> rp_Ttemp2_data(k);
  rp_Ttemp2 = rp_Ttemp2_data.data(); */
  rp_Atemp = std::vector<double>(k1);
  rp_Atemp2 = std::vector<double>(k1);
  rp_Ttemp2 = std::vector<double>(k);

  int n, m;
  ext_diff_fct *edfct = nullptr;
  /*----------------------------------------------------------------------*/
#elif _HOV_    /* HOV */
  /* Matrix<double> rpp_A_mat{tape.tapestats(TapeInfos::NUM_MAX_LIVES),
                           static_cast<size_t>(pk1)};
  rpp_A = rpp_A_mat.data();
  Matrix<double> rpp_T_mat{tape.tapestats(TapeInfos::NUM_MAX_LIVES),
                           static_cast<size_t>(k)};
  rpp_T = rpp_T_mat.data(); */
  rpp_A = Matrix<double>(tape.tapestats(TapeInfos::NUM_MAX_LIVES),
                         static_cast<size_t>(pk1));
  rpp_T = Matrix<double>(tape.tapestats(TapeInfos::NUM_MAX_LIVES),
                         static_cast<size_t>(k));
  /* std::vector<double> rp_Atemp_data(pk1);
  rp_Atemp = rp_Atemp_data.data();
  std::vector<double> rp_Atemp2_data(pk1);
  rp_Atemp2 = rp_Atemp2_data.data();
  std::vector<double> rp_Ttemp2_data(k);
  rp_Ttemp2 = rp_Ttemp2_data.data(); */
  rp_Atemp = std::vector<double>(pk1);
  rp_Atemp2 = std::vector<double>(pk1);
  rp_Ttemp2 = std::vector<double>(k);
  /*----------------------------------------------------------------------*/
#elif _HOS_OV_ /* HOS_OV */
  /* Matrix<double> rpp_A_mat{tape.tapestats(TapeInfos::NUM_MAX_LIVES),
                           static_cast<size_t>(pk1)};
  rpp_A = rpp_A_mat.data();
  Matrix<double> rpp_T_mat{tape.tapestats(TapeInfos::NUM_MAX_LIVES),
                           static_cast<size_t>(p * k)};
  rpp_T = rpp_T_mat.data(); */
  rpp_A = Matrix<double>(tape.tapestats(TapeInfos::NUM_MAX_LIVES),
                         static_cast<size_t>(pk1));
  rpp_T = Matrix<double>(tape.tapestats(TapeInfos::NUM_MAX_LIVES),
                         static_cast<size_t>(p * k));
  /* std::vector<double> rp_Atemp_data(pk1);
  rp_Atemp = rp_Atemp_data.data();
  std::vector<double> rp_Atemp2_data(pk1);
  rp_Atemp2 = rp_Atemp2_data.data();
  std::vector<double> rp_Ttemp2_data(p * k);
  rp_Ttemp2 = rp_Ttemp2_data.data(); */
  rp_Atemp = std::vector<double>(pk1);
  rp_Atemp2 = std::vector<double>(pk1);
  rp_Ttemp2 = std::vector<double>(p * k);
#endif
  /* std::vector<double> rp_Ttemp_data(k);
  rp_Ttemp = rp_Ttemp_data.data();
  std::vector<double> x_data(q);
  x = x_data.data();
  std::vector<size_t> jj_data(q);
  jj = jj_data.data(); */
  rp_Ttemp = std::vector<double>(k);
  x = std::vector<double>(q);
  jj = std::vector<size_t>(q);

  /************************************************************************/
  /*                                                TAYLOR INITIALIZATION */
  evalCtx.taylor_back(tape.tapestats(TapeInfos::TAY_BUFFER_SIZE), tape.tapeId(),
                      tape.tay_fileName());

  if (tape.deg_save() != degre)
    ADOLCError::fail(ADOLCError::ErrorType::REVERSE_NO_FOWARD, CURRENT_LOCATION,
                     ADOLCError::FailInfo{.info3 = degre, .info4 = degre + 1});

  if ((tape.tay_numDeps() != to_size_t(depen)) ||
      (tape.tay_numInds() != to_size_t(indep)))
    ADOLCError::fail(ADOLCError::ErrorType::REVERSE_TAYLOR_COUNTS_MISMATCH,
                     CURRENT_LOCATION, ADOLCError::FailInfo{.info1 = tnum});

  /************************************************************************/
  /*                                                        REVERSE SWEEP */

#if defined(ADOLC_DEBUG)
  int v = 0;
  unsigned int countPerOperation[256], taylorPerOperation[256];
  memset(countPerOperation, 0, 1024);
  memset(taylorPerOperation, 0, 1024);
#define UPDATE_TAYLORREAD(X) taylorPerOperation[operation] += X;
#else
#define UPDATE_TAYLORREAD(X)
#endif /* ADOLC_DEBUG */

  operation =
      evalCtx.loadNextReverse<OpInfo>(tape.tapestats(OpInfo::bufferSize));
#if defined(ADOLC_DEBUG)
  ++countPerOperation[operation];
#endif /* ADOLC_DEBUG */

  while (operation != start_of_tape) {
    /* Switch statement to execute the operations in Reverse */
    switch (operation) {

      /************************************************************/
      /*                                                  MARKERS */

      /*----------------------------------------------------------*/
    case end_of_op: /* end_of_op */
      evalCtx.loadBlockIntoBufferReverse<OpInfo>(
          tape.tapestats(OpInfo::bufferSize));
      operation =
          evalCtx.loadNextReverse<OpInfo>(tape.tapestats(OpInfo::bufferSize));
      /* Skip next operation, it's another end_of_op */
      break;

      /*----------------------------------------------------------*/
    case end_of_int: /* end_of_int */
      evalCtx.loadBlockIntoBufferReverse<LocInfo>(
          tape.tapestats(LocInfo::bufferSize)); /* Get the next int block */
      break;

      /*----------------------------------------------------------*/
    case end_of_val: /* end_of_val */
      evalCtx.loadBlockIntoBufferReverse<ValInfo>(
          tape.tapestats(ValInfo::bufferSize)); /* Get the next val block */
      break;

      /*----------------------------------------------------------*/
    case start_of_tape: /* start_of_tape */
      break;
    case end_of_tape: /* end_of_tape */
      evalCtx.discard_params_r(tape.tapestats(TapeInfos::VAL_BUFFER_SIZE),
                               tape.tapestats(TapeInfos::NUM_PARAM));
      break;

      /************************************************************/
      /*                                               COMPARISON */

      /*----------------------------------------------------------*/
    case eq_zero: /* eq_zero */
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ret_c = 0;
      break;

      /*----------------------------------------------------------*/
    case neq_zero: /* neq_zero */
    case gt_zero:  /* gt_zero */
    case lt_zero:  /* lt_zero */
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      break;

      /*----------------------------------------------------------*/
    case ge_zero: /* ge_zero */
    case le_zero: /* le_zero */
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      if (*rpp_T[arg] == 0)
        ret_c = 0;
      break;

      /************************************************************/
      /*                                              ASSIGNMENTS */

      /*----------------------------------------------------------*/
    case assign_a: /* assign an adouble variable an    assign_a */
      /* adouble value. (=) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Aarg, rpp_A[arg])
      ASSIGN_A(Ares, rpp_A[res])

      for (int l = 0; l < p; l++)
        if (0 == ARES) {
          HOV_INC(Aarg, k1)
          HOV_INC(Ares, k1)
        } else {
          MAXDEC(AARG, ARES);
          AARG_INC_O;
          ARES_INC = 0.0;
          for (int i = 0; i < k; i++) { /* ! no temporary */
            AARG_INC += ARES;
            ARES_INC = 0.0;
          }
        }

      GET_TAYL(res, k, p)
      break;

      /*----------------------------------------------------------*/
    case assign_d: /* assign an adouble variable a    assign_d */
      /* double value. (=) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      ASSIGN_A(Ares, rpp_A[res])

      FOR_0_LE_l_LT_pk1 ARES_INC = 0.0;

      GET_TAYL(res, k, p)
      break;

    case assign_p: /* assign an adouble variable a    assign_d */
      /* double value. (=) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      coval = evalCtx.paramstore[arg];

      ASSIGN_A(Ares, rpp_A[res])

      FOR_0_LE_l_LT_pk1 ARES_INC = 0.0;

      GET_TAYL(res, k, p)
      break;

      /*----------------------------------------------------------*/
    case assign_d_zero: /* assign an adouble a        assign_d_zero */
    case assign_d_one:  /* double value. (=)           assign_d_one */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Ares, rpp_A[res])

      FOR_0_LE_l_LT_pk1 ARES_INC = 0.0;

      GET_TAYL(res, k, p)
      break;

      /*--------------------------------------------------------------------------*/
    case assign_ind: /* assign an adouble variable an    assign_ind */
      /* independent double value (<<=) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Ares, rpp_A[res])

      for (int l = 0; l < p; l++) {
#ifdef _HOV_
        if (nonzero) /* ??? question: why here? */
          nonzero[l][indexi] = static_cast<short>(ARES);
#endif /* _HOV_ */
        ARES_INC_O;
        for (int i = 0; i < k; i++)
          RESULTS(l, indexi, i) = ARES_INC;
      }

      GET_TAYL(res, k, p)
      indexi--;
      break;

      /*--------------------------------------------------------------------------*/
    case assign_dep: /* assign a float variable a    assign_dep */
      /* dependent adouble value. (>>=) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg, rpp_A[res]) /* just a helpful pointers */

      for (int l = 0; l < p; l++) {
        ARES_INC_O;
        dc = -1;
        for (int i = 0; i < k; i++) {
          ARES_INC = LAGRANGE(l, indexd, i);
          if (LAGRANGE(l, indexd, i) != 0.0)
            dc = i;
        }
        AARG = (dc < 0) ? 0.0 : (dc > 0) ? 2.0 : 1.0;
        HOV_INC(Aarg, k1)
      }
      indexd--;
      break;

      /****************************************************************************/
      /*                                                   OPERATION +
       * ASSIGNMENT */

      /*--------------------------------------------------------------------------*/
    case eq_plus_d: /* Add a floating point to an    eq_plus_d */
      /* adouble. (+=) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      GET_TAYL(res, k, p)
      break;

      /*--------------------------------------------------------------------------*/
    case eq_plus_a: /* Add an adouble to another    eq_plus_a */
      /* adouble. (+=) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg, rpp_A[arg]);

      for (int l = 0; l < p; l++)
        if (0 == ARES) {
          HOV_INC(Ares, k1)
          HOV_INC(Aarg, k1)
        } else {
          MAXDEC(AARG, ARES);
          AARG_INC_O;
          ARES_INC_O;
          for (int i = 0; i < k; i++)
            AARG_INC += ARES_INC;
        }

      GET_TAYL(res, k, p)
      break;

      /*--------------------------------------------------------------------------*/
    case eq_min_d: /* Subtract a floating point from an    eq_min_d */
      /* adouble. (-=) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      GET_TAYL(res, k, p)
      break;

      /*--------------------------------------------------------------------------*/
    case eq_min_a: /* Subtract an adouble from another    eq_min_a */
      /* adouble. (-=) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg, rpp_A[arg])

      for (int l = 0; l < p; l++)
        if (0 == ARES) {
          HOV_INC(Ares, k1)
          HOV_INC(Aarg, k1)
        } else {
          MAXDEC(AARG, ARES);
          AARG_INC_O;
          ARES_INC_O;
          for (int i = 0; i < k; i++)
            AARG_INC -= ARES_INC;
        }

      GET_TAYL(res, k, p)
      break;

      /*--------------------------------------------------------------------------*/
    case eq_mult_d: /* Multiply an adouble by a    eq_mult_d */
      /* floating point. (*=) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      ASSIGN_A(Ares, rpp_A[res])

      for (int l = 0; l < p; l++)
        if (0 == ARES_INC)
          HOV_INC(Ares, k) else for (int i = 0; i < k; i++) ARES_INC *= coval;

      GET_TAYL(res, k, p)
      break;

      /*--------------------------------------------------------------------------*/
    case eq_mult_a: /* Multiply one adouble by another    eq_mult_a */
      /* (*=) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      GET_TAYL(res, k, p)

      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg, rpp_A[arg])
      Tres = rpp_T[res];
      Targ = rpp_T[arg];

      for (int l = 0; l < p; l++) {
        if (0 == ARES) {
          HOV_INC(Aarg, k1)
          HOV_INC(Ares, k1)
        } else {
          MAXDEC(ARES, 2.0);
          MAXDEC(AARG, ARES);
          AARG_INC_O;
          ARES_INC_O;
          conv(k, Ares, Targ, rp_Atemp.data());
          if (arg != res) {
            inconv(k, Ares, Tres, Aarg);
            for (int i = 0; i < k; i++)
              ARES_INC = rp_Atemp[i];
          } else
            for (int i = 0; i < k; i++)
              ARES_INC = 2.0 * rp_Atemp[i];
          HOV_INC(Aarg, k)
          HOS_OV_INC(Tres, k)
          HOS_OV_INC(Targ, k)
        }
      }
      break;

      /*--------------------------------------------------------------------------*/
    case incr_a: /* Increment an adouble    incr_a */
    case decr_a: /* Increment an adouble    decr_a */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      GET_TAYL(res, k, p)
      break;

      /****************************************************************************/
      /*                                                        BINARY
       * OPERATIONS */

      /*--------------------------------------------------------------------------*/
    case plus_a_a: /* : Add two adoubles. (+)    plus a_a */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg1, rpp_A[arg1])
      ASSIGN_A(Aarg2, rpp_A[arg2])

      for (int l = 0; l < p; l++)
        if (0 == ARES) {
          HOV_INC(Ares, k1)
          HOV_INC(Aarg1, k1)
          HOV_INC(Aarg2, k1)
        } else {
          double aTmp = ARES;
          ARES_INC = 0.0;
          MAXDEC(AARG1, aTmp);
          MAXDEC(AARG2, aTmp);
          AARG2_INC_O;
          AARG1_INC_O;
          for (int i = 0; i < k; i++) {
            aTmp = ARES;
            ARES_INC = 0.0;
            AARG1_INC += aTmp;
            AARG2_INC += aTmp;
          }
        }

      GET_TAYL(res, k, p)
      break;
      /*--------------------------------------------------------------------------*/
    case plus_d_a: /* Add an adouble and a double    plus_d_a */
      /* (+) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg, rpp_A[arg])

      for (int l = 0; l < p; l++)
        if (0 == ARES) {
          HOV_INC(Ares, k1)
          HOV_INC(Aarg, k1)
        } else {
          double aTmp = ARES;
          ARES_INC = 0.0;
          MAXDEC(AARG, aTmp);
          AARG_INC_O;
          for (int i = 0; i < k; i++) {
            aTmp = ARES;
            ARES_INC = 0.0;
            AARG_INC += aTmp;
          }
        }

      GET_TAYL(res, k, p)
      break;

      /*--------------------------------------------------------------------------*/
    case min_a_a: /* Subtraction of two adoubles    min_a_a */
      /* (-) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg1, rpp_A[arg1])
      ASSIGN_A(Aarg2, rpp_A[arg2])

      for (int l = 0; l < p; l++)
        if (0 == ARES) {
          HOV_INC(Ares, k1)
          HOV_INC(Aarg1, k1)
          HOV_INC(Aarg2, k1)
        } else {
          double aTmp = ARES;
          ARES_INC = 0.0;
          MAXDEC(AARG1, aTmp);
          MAXDEC(AARG2, aTmp);
          AARG2_INC_O;
          AARG1_INC_O;
          for (int i = 0; i < k; i++) {
            aTmp = ARES;
            ARES_INC = 0.0;
            AARG1_INC += aTmp;
            AARG2_INC -= aTmp;
          }
        }

      GET_TAYL(res, k, p)
      break;

      /*--------------------------------------------------------------------------*/
    case min_d_a: /* Subtract an adouble from a    min_d_a */
      /* double (-) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg, rpp_A[arg])

      for (int l = 0; l < p; l++)
        if (0 == ARES) {
          HOV_INC(Ares, k1)
          HOV_INC(Aarg, k1)
        } else {
          double aTmp = ARES;
          ARES_INC = 0.0;
          MAXDEC(AARG, aTmp);
          AARG_INC_O;
          for (int i = 0; i < k; i++) {
            aTmp = ARES;
            ARES_INC = 0.0;
            AARG_INC -= aTmp;
          }
        }

      GET_TAYL(res, k, p)
      break;

      /*--------------------------------------------------------------------------*/
    case mult_a_a: /* Multiply two adoubles (*)    mult_a_a */
      /* Obtain indices for result and argument variables. */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      /* Read Taylor polynomial into rpp_T. */
      GET_TAYL(res, k, p)

      /* Set pointer to result and argument variables. */
      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg2, rpp_A[arg2])
      ASSIGN_A(Aarg1, rpp_A[arg1])

      /* Set pointer to Taylor polynomial for argument variables. */
      Targ1 = rpp_T[arg1];
      Targ2 = rpp_T[arg2];

      /* Loop over all input weight vectors (in vector mode).
         In scalar mode this loop is trivial. */
      for (int l = 0; l < p; l++)
        if (0 == ARES) {
          /* This branch is taken if the input of this operation is
           * independent of the independent variables.  For example if it is
           * some constant that happens to be stored as an adouble.  The
           * derivative of that is zero.
           */
          HOV_INC(Aarg1, k1)
          HOV_INC(Aarg2, k1)
          HOV_INC(Ares, k1)
        } else {
          /* The output includes the functional relation between
             input and output.  For multiplication this is at
             least polynomial unless the input already has a more
             generic relation on its own inputs (e.g., rational,
             trancendental or non-smooth).
             See the parameter `nz` of `hov_reverse` and the table of values
             in page 44 of the manual.
             */
          comp = (ARES > 2.0) ? ARES : 2.0;
          ARES_INC = 0.0;
          MAXDEC(AARG1, comp);
          MAXDEC(AARG2, comp);
          /* Skip first value of input: these again represent
             functional relation. */
          AARG1_INC_O;
          AARG2_INC_O;

          /* Copy to a temporary variables in case one of the
             arguments uses the same storage as the result. */
          copyAndZeroset(k, Ares, rp_Atemp.data());

          // Aarg2 += convolution of rp_Atemp with Targ1
          inconv(k, rp_Atemp.data(), Targ1, Aarg2);

          // Aarg1 += convolution of rp_Atemp with Targ2
          inconv(k, rp_Atemp.data(), Targ2, Aarg1);

          /* Vector mode: update pointers for next loop iteration
             (see loop above) */
          HOV_INC(Ares, k)
          HOV_INC(Aarg1, k)
          HOV_INC(Aarg2, k)
          HOS_OV_INC(Targ1, k)
          HOS_OV_INC(Targ2, k)
        }
      break;

      /*--------------------------------------------------------------------------*/
      /* olvo 991122: new op_code with recomputation */
    case eq_plus_prod: /* increment a product of           eq_plus_prod */
      /* two adoubles (*) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg2, rpp_A[arg2])
      ASSIGN_A(Aarg1, rpp_A[arg1])
      Targ1 = rpp_T[arg1];
      Targ2 = rpp_T[arg2];

      /* RECOMPUTATION */
      Tres = rpp_T[res];
#if !defined(_HOS_OV_)
      deconv1(k, Targ1, Targ2, Tres);
#endif

      for (int l = 0; l < p; l++) {
#if defined(_HOS_OV_)
        deconv1(k, Targ1, Targ2, Tres);
#endif
        if (0 == ARES) {
          HOV_INC(Aarg1, k1)
          HOV_INC(Aarg2, k1)
          HOV_INC(Ares, k1)
        } else {
          comp = (ARES > 2.0) ? ARES : 2.0;
          ARES_INC = comp;
          MAXDEC(AARG1, comp);
          MAXDEC(AARG2, comp);
          AARG1_INC_O;
          AARG2_INC_O;

          inconv(k, Ares, Targ1, Aarg2);
          inconv(k, Ares, Targ2, Aarg1);

          HOV_INC(Ares, k)
          HOV_INC(Aarg1, k)
          HOV_INC(Aarg2, k)
          HOS_OV_INC(Targ1, k)
          HOS_OV_INC(Targ2, k)
          HOS_OV_INC(Tres, k)
        }
      }
      break;

      /*--------------------------------------------------------------------------*/
      /* olvo 991122: new op_code with recomputation */
    case eq_min_prod: /* decrement a product of             eq_min_prod */
      /* two adoubles (*) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg2, rpp_A[arg2])
      ASSIGN_A(Aarg1, rpp_A[arg1])
      Targ1 = rpp_T[arg1];
      Targ2 = rpp_T[arg2];

      /* RECOMPUTATION */
      Tres = rpp_T[res];
#if !defined(_HOS_OV_)
      inconv1(k, Targ1, Targ2, Tres);
#endif

      for (int l = 0; l < p; l++) {
#if defined(_HOS_OV_)
        inconv1(k, Targ1, Targ2, Tres);
#endif
        if (0 == ARES) {
          HOV_INC(Aarg1, k1)
          HOV_INC(Aarg2, k1)
          HOV_INC(Ares, k1)
        } else {
          comp = (ARES > 2.0) ? ARES : 2.0;
          ARES_INC = comp;
          MAXDEC(AARG1, comp);
          MAXDEC(AARG2, comp);
          AARG1_INC_O;
          AARG2_INC_O;

          deconv1(k, Ares, Targ1, Aarg2);
          deconv1(k, Ares, Targ2, Aarg1);

          HOV_INC(Ares, k)
          HOV_INC(Aarg1, k)
          HOV_INC(Aarg2, k)
          HOS_OV_INC(Targ1, k)
          HOS_OV_INC(Targ2, k)
          HOS_OV_INC(Tres, k)
        }
      }
      break;

      /*--------------------------------------------------------------------------*/
    case mult_d_a: /* Multiply an adouble by a double    mult_d_a */
      /* (*) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg, rpp_A[arg])

      for (int l = 0; l < p; l++)
        if (0 == ARES) {
          HOV_INC(Ares, k1)
          HOV_INC(Aarg, k1)
        } else {
          double aTmp = ARES;
          ARES_INC = 0.0;
          MAXDEC(AARG, aTmp);
          AARG_INC_O;
          for (int i = 0; i < k; i++) {
            aTmp = ARES;
            ARES_INC = 0.0;
            AARG_INC += coval * aTmp;
          }
        }

      GET_TAYL(res, k, p)
      break;

      /*--------------------------------------------------------------------------*/
    case div_a_a: /* Divide an adouble by an adouble    div_a_a */
      /* (/) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg2, rpp_A[arg2])
      ASSIGN_A(Aarg1, rpp_A[arg1])
      Tres = rpp_T[res];
      Targ2 = rpp_T[arg2];

      /* olvo 980922 allows reflexive operation */
      if (arg2 == res) {
        FOR_0_LE_l_LT_pk rp_Ttemp2[l] = Tres[l];
        Tres = rp_Ttemp2.data();
        GET_TAYL(res, k, p)
      }

      VEC_COMPUTED_INIT
      for (int l = 0; l < p; l++) {
        if (0 == ARES) {
          HOV_INC(Ares, k1)
          HOV_INC(Aarg1, k1)
          HOV_INC(Aarg2, k1)
        } else {
          double aTmp = ARES;
          ARES_INC = 0.0;
          MAXDEC(AARG1, 3.0);
          MAXDEC(AARG1, aTmp);
          MAXDEC(AARG2, 3.0);
          MAXDEC(AARG2, aTmp);
          AARG1_INC_O;
          AARG2_INC_O;

          VEC_COMPUTED_CHECK
          recipr(k, 1.0, Targ2, rp_Ttemp.data());
          conv0(k, rp_Ttemp.data(), Tres, rp_Atemp2.data());
          VEC_COMPUTED_END
          copyAndZeroset(k, Ares, rp_Atemp.data());
          inconv(k, rp_Atemp.data(), rp_Ttemp.data(), Aarg1);
          deconv(k, rp_Atemp.data(), rp_Atemp2.data(), Aarg2);

          HOV_INC(Ares, k)
          HOV_INC(Aarg1, k)
          HOV_INC(Aarg2, k)
          HOS_OV_INC(Tres, k)
          HOS_OV_INC(Targ2, k)
        }
      }

      if (res != arg2)
        GET_TAYL(res, k, p)
      break;

      /*--------------------------------------------------------------------------*/
    case div_d_a: /* Division double - adouble (/)    div_d_a */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg, rpp_A[arg])
      Tres = rpp_T[res];
      Targ = rpp_T[arg];

      /* olvo 980922 allows reflexive operation */
      if (arg == res) {
        FOR_0_LE_l_LT_pk rp_Ttemp2[l] = Tres[l];
        Tres = rp_Ttemp2.data();
        GET_TAYL(arg, k, p)
      }

      VEC_COMPUTED_INIT
      for (int l = 0; l < p; l++) {
        if (0 == ARES) {
          HOV_INC(Ares, k1)
          HOV_INC(Aarg, k1)
        } else {
          double aTmp = ARES;
          ARES_INC = 0.0;
          MAXDEC(AARG, aTmp);
          MAXDEC(AARG, 3.0);
          AARG_INC_O;

          VEC_COMPUTED_CHECK
          recipr(k, 1.0, Targ, rp_Ttemp.data());
          conv0(k, rp_Ttemp.data(), Tres, rp_Atemp.data());
          VEC_COMPUTED_END
          deconv0(k, Ares, rp_Atemp.data(), Aarg);

          HOV_INC(Ares, k)
          HOV_INC(Aarg, k)
          HOS_OV_INC(Tres, k)
          HOS_OV_INC(Targ, k)
        }
      }

      if (arg != res)
        GET_TAYL(res, k, p)
      break;

      /****************************************************************************/
      /*                                                         SIGN
       * OPERATIONS
       */

      /*--------------------------------------------------------------------------*/
    case pos_sign_a: /* pos_sign_a */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg, rpp_A[arg])

      for (int l = 0; l < p; l++)
        if (0 == ARES) {
          HOV_INC(Ares, k1)
          HOV_INC(Aarg, k1)
        } else {
          double aTmp = ARES;
          ARES_INC = 0.0;
          MAXDEC(AARG, aTmp);
          AARG_INC_O;
          for (int i = 0; i < k; i++) {
            aTmp = ARES;
            ARES_INC = 0.0;
            AARG_INC += aTmp;
          }
        }

      GET_TAYL(res, k, p)
      break;

      /*--------------------------------------------------------------------------*/
    case neg_sign_a: /* neg_sign_a */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg, rpp_A[arg])

      for (int l = 0; l < p; l++)
        if (0 == ARES) {
          HOV_INC(Ares, k1)
          HOV_INC(Aarg, k1)
        } else {
          double aTmp = ARES;
          ARES_INC = 0.0;
          MAXDEC(AARG, aTmp);
          AARG_INC_O;
          for (int i = 0; i < k; i++) {
            aTmp = ARES;
            ARES_INC = 0.0;
            AARG_INC -= aTmp;
          }
        }

      GET_TAYL(res, k, p)
      break;

      /****************************************************************************/
      /*                                                         UNARY
       * OPERATIONS */

      /*--------------------------------------------------------------------------*/
    case exp_op: /* exponent operation    exp_op */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg, rpp_A[arg])
      Tres = rpp_T[res];
      Targ = rpp_T[arg];

      for (int l = 0; l < p; l++) {
        if (0 == ARES) {
          HOV_INC(Aarg, k1)
          HOV_INC(Ares, k1)
        } else {
          double aTmp = ARES;
          ARES_INC = 0.0;
          MAXDEC(AARG, aTmp);
          MAXDEC(AARG, 4.0);
          AARG_INC_O;

          inconv0(k, Ares, Tres, Aarg);

          HOV_INC(Ares, k)
          HOV_INC(Aarg, k)
          HOS_OV_INC(Tres, k)
        }
      }

      GET_TAYL(res, k, p)
      break;

      /*--------------------------------------------------------------------------*/
    case sin_op: /* sine operation    sin_op */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg1, rpp_A[arg1])
      Targ2 = rpp_T[arg2];

      for (int l = 0; l < p; l++) {
        if (0 == ARES) {
          HOV_INC(Aarg1, k1)
          HOV_INC(Ares, k1)
        } else {
          double aTmp = ARES;
          ARES_INC = 0.0;
          MAXDEC(AARG1, aTmp);
          MAXDEC(AARG1, 4.0);
          AARG1_INC_O;

          inconv0(k, Ares, Targ2, Aarg1);

          HOV_INC(Ares, k)
          HOV_INC(Aarg1, k)
          HOS_OV_INC(Targ2, k)
        }
      }

      GET_TAYL(res, k, p)
      GET_TAYL(arg2, k, p) /* olvo 980710 covalue */
      /* NOTE: rpp_A[arg2] should be 0 already */
      break;

      /*--------------------------------------------------------------------------*/
    case cos_op: /* cosine operation    cos_op */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg1, rpp_A[arg1])
      Targ2 = rpp_T[arg2];

      for (int l = 0; l < p; l++) {
        if (0 == ARES) {
          HOV_INC(Aarg1, k1)
          HOV_INC(Ares, k1)
        } else {
          double aTmp = ARES;
          ARES_INC = 0.0;
          MAXDEC(AARG1, aTmp);
          MAXDEC(AARG1, 4.0);
          AARG1_INC_O;

          deconv0(k, Ares, Targ2, Aarg1);

          HOV_INC(Ares, k)
          HOV_INC(Aarg1, k)
          HOS_OV_INC(Targ2, k)
        }
      }

      GET_TAYL(res, k, p)
      GET_TAYL(arg2, k, p) /* olvo 980710 covalue */
      /* NOTE: rpp_A[arg2] should be 0 already */
      break;
      /*xxx*/
      /*--------------------------------------------------------------------------*/
    case atan_op:  /* atan_op  */
    case asin_op:  /* asin_op  */
    case acos_op:  /* acos_op  */
    case asinh_op: /* asinh_op */
    case acosh_op: /* acosh_op */
    case atanh_op: /* atanh_op */
    case erf_op:   /* erf_op   */
    case erfc_op:  /* erfc_op  */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      GET_TAYL(res, k, p)

      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg1, rpp_A[arg1])
      Targ2 = rpp_T[arg2];

      for (int l = 0; l < p; l++) {
        if (0 == ARES) {
          HOV_INC(Aarg1, k1)
          HOV_INC(Ares, k1)
        } else {
          double aTmp = ARES;
          ARES_INC = 0.0;
          MAXDEC(AARG1, aTmp);
          MAXDEC(AARG1, 4.0);
          AARG1_INC_O;

          inconv0(k, Ares, Targ2, Aarg1);

          HOV_INC(Aarg1, k)
          HOV_INC(Ares, k)
          HOS_OV_INC(Targ2, k)
        }
      }
      break;

      /*--------------------------------------------------------------------------*/
    case log_op: /* log_op */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      GET_TAYL(res, k, p)

      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg, rpp_A[arg])
      Targ = rpp_T[arg];

      VEC_COMPUTED_INIT
      for (int l = 0; l < p; l++) {
        if (0 == ARES) {
          HOV_INC(Aarg, k1)
          HOV_INC(Ares, k1)
        } else {
          double aTmp = ARES;
          ARES_INC = 0.0;
          MAXDEC(AARG, aTmp);
          MAXDEC(AARG, 4.0);
          AARG_INC_O;

          VEC_COMPUTED_CHECK
          recipr(k, 1.0, Targ, rp_Ttemp.data());
          VEC_COMPUTED_END
          inconv0(k, Ares, rp_Ttemp.data(), Aarg);

          HOV_INC(Ares, k)
          HOV_INC(Aarg, k)
          HOS_OV_INC(Targ, k)
        }
      }
      break;

      /*--------------------------------------------------------------------------*/
    case pow_op: /* pow_op */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      Targ = rpp_T[arg];
      Tres = rpp_T[res];
      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg, rpp_A[arg])

      /* olvo 980921 allows reflexive operation */
      if (arg == res) {
        FOR_0_LE_l_LT_pk rp_Ttemp2[l] = Tres[l];
        Tres = rp_Ttemp2.data();
        GET_TAYL(arg, k, p)
      }

      VEC_COMPUTED_INIT
      for (int l = 0; l < p; l++)
        if (0 == ARES) {
          HOV_INC(Aarg, k1)
          HOV_INC(Ares, k1)
        } else {
          double aTmp = ARES;
          ARES_INC = 0.0;
          MAXDEC(AARG, aTmp);
          MAXDEC(AARG, 4.0);
          AARG_INC_O;

          VEC_COMPUTED_CHECK
          if (fabs(Targ[0]) > ADOLC_EPS) {
            divide(k, Tres, Targ, rp_Ttemp.data());
            for (int i = 0; i < k; i++) {
              rp_Ttemp[i] *= coval;
              /*                 printf(" EPS i %d %f\n",i,rp_Ttemp[i]); */
            }
            inconv0(k, Ares, rp_Ttemp.data(), Aarg);
          } else {
            if (coval <= 0.0) {
              for (int i = 0; i < k; i++) {
                Aarg[i] = tape.make_nan();
                Ares[i] = 0;
              }
            } else {
              /* coval not a whole number */
              if (coval - floor(coval) != 0) {
                for (int i = 0; i < k; i++) {
                  if (coval - i > 1) {
                    Aarg[i] = 0;
                    Ares[i] = 0;
                  }
                  if ((coval - i < 1) && (coval - i > 0)) {
                    Aarg[i] = tape.make_inf();
                    Ares[i] = 0;
                  }
                  if (coval - i < 0) {
                    Aarg[i] = tape.make_nan();
                    Ares[i] = 0;
                  }
                }
              } else {
                if (coval == 1) {
                  /* For a reflexive operation (arg == res) the identity map
                     must pass the adjoint through unchanged.  Aarg and Ares
                     then point to the same storage, so adding Ares to Aarg
                     and clearing Ares would double and then erase it. */
                  if (arg != res) {
                    for (int i = 0; i < k; i++) { /* ! no temporary */
                      Aarg[i] += Ares[i];
                      Ares[i] = 0.0;
                    }
                  }
                } else {
                  /* coval is an int > 1 */
                  /* the following is not efficient but at least it works */
                  /* it reformulates x^n into x* ... *x n times */

                  copyAndZeroset(k, Ares, rp_Atemp.data());
                  inconv(k, rp_Atemp.data(), Targ, Aarg);
                  inconv(k, rp_Atemp.data(), Targ, Aarg);
                  if (coval == 3) {
                    conv(k, Aarg, Targ, rp_Atemp.data());
                    for (int i = 0; i < k; i++)
                      Aarg[i] = 2.0 * rp_Atemp[i];
                  }
                }
              }
            }
          }
          VEC_COMPUTED_END

          HOV_INC(Ares, k)
          HOV_INC(Aarg, k)
          HOS_OV_INC(Tres, k)
          HOS_OV_INC(Targ, k)
        }

      if (arg != res)
        GET_TAYL(res, k, p)
      break;

      /*--------------------------------------------------------------------------*/
    case sqrt_op: /* sqrt_op */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg, rpp_A[arg])
      Tres = rpp_T[res];

      VEC_COMPUTED_INIT
      for (int l = 0; l < p; l++)
        if (0 == ARES) {
          HOV_INC(Aarg, k1)
          HOV_INC(Ares, k1)
        } else {
          double aTmp = ARES;
          ARES_INC = 0.0;
          MAXDEC(AARG, aTmp);
          MAXDEC(AARG, 4.0);
          AARG_INC_O;

          VEC_COMPUTED_CHECK
          recipr(k, 0.5, Tres, rp_Ttemp.data());
          VEC_COMPUTED_END
          inconv0(k, Ares, rp_Ttemp.data(), Aarg);

          HOV_INC(Ares, k)
          HOV_INC(Aarg, k)
          HOS_OV_INC(Tres, k)
        }

      GET_TAYL(res, k, p)
      break;

      /*--------------------------------------------------------------------------*/
    case cbrt_op: /* cbrt_op */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      ADOLCError::fail(ADOLCError::ErrorType::HO_OP_NOT_IMPLEMENTED,
                       CURRENT_LOCATION,
                       ADOLCError::FailInfo{.info7 = operation});

      break;

      /*--------------------------------------------------------------------------*/
    case gen_quad: /* gen_quad */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg1, rpp_A[arg1])
      Targ2 = rpp_T[arg2];

      for (int l = 0; l < p; l++)
        if (0 == ARES) {
          HOV_INC(Aarg1, k1)
          HOV_INC(Ares, k1)
        } else {
          double aTmp = ARES;
          ARES_INC = 0.0;
          MAXDEC(AARG1, aTmp);
          MAXDEC(AARG1, 4.0);
          AARG1_INC_O;

          inconv0(k, Ares, Targ2, Aarg1);

          HOV_INC(Aarg1, k)
          HOV_INC(Ares, k)
          HOS_OV_INC(Targ2, k)
        }

      GET_TAYL(res, k, p)
      break;

      /*--------------------------------------------------------------------------*/
    case min_op: /* min_op */

      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      GET_TAYL(res, k, p)

      ASSIGN_A(Aarg1, rpp_A[arg1])
      ASSIGN_A(Aarg2, rpp_A[arg2])
      ASSIGN_A(Ares, rpp_A[res])
      Targ1 = rpp_T[arg1];
      Targ2 = rpp_T[arg2];
      ASSIGN_A(AP1, NULL)
      ASSIGN_A(AP2, Ares)

      if (Targ1[0] > Targ2[0]) {
        for (int l = 0; l < p; l++) {
          if ((coval != 0.0) && (*AP2 != 0.0))
            MINDEC(ret_c, 2);

          // increment the adjoint of res
          HOV_INC(AP2, k1)
        }

        // select the adjoint of the minimum
        AP1 = Aarg2;

        // used to indicate that we can decide which value is smaller
        arg = 0;
      } else if (Targ1[0] < Targ2[0]) {
        for (int l = 0; l < p; l++) {
          if ((coval == 0.0) && (*AP2 != 0.0))
            MINDEC(ret_c, 2);

          // increment the adjoint of res
          HOV_INC(AP2, k1)
        }

        // select the adjoint of the minimum
        AP1 = Aarg1;

        // used to indicate that we can decide which value is smaller
        arg = 0;

      }
      // both input args are equal
      // for hos_ov we have to select the taylors for every direction
      else {
#ifdef _HOS_OV_
        printf("TIE POINT HOS_OV IS NOT SUPPORTED");
        ADOLCError::fail(ADOLCError::ErrorType::HO_OP_NOT_IMPLEMENTED,
                         CURRENT_LOCATION,
                         ADOLCError::FailInfo{.info7 = min_op});
#endif
        for (int i = 1; i < k; i++) {
          if (Targ1[i] > Targ2[i]) {
            for (int l = 0; l < p; l++) {
              if (*AP2 != 0.0)
                MINDEC(ret_c, 1);
              HOV_INC(AP2, k1)
            }
            AP1 = Aarg2;

            // used to indicate that we have a tie in input args but can decide
            // based on taylors
            arg = i + 1;
          } else if (Targ1[i] < Targ2[i]) {
            for (int l = 0; l < p; l++) {
              if (*AP2 != 0.0)
                MINDEC(ret_c, 1);
              HOV_INC(AP2, k1)
            }
            AP1 = Aarg1;

            // used to indicate that we have a tie in input args but can decide
            // based on taylors
            arg = i + 1;
          }
          if (AP1 != NULL)
            break;
        }
      }
      // we selected a minimum
      if (AP1 != NULL)
        for (int l = 0; l < p; l++) {
          if (0 == ARES) {
            HOV_INC(AP1, k1)
            HOV_INC(Ares, k1);
          } else {
            double aTmp = ARES;
            ARES_INC = 0.0;

            // we are at the tie in input args but can decide based on taylors
            if (arg)
              *AP1 = 5.0;
            else
              MAXDEC(*AP1, aTmp);
            AP1++;
            for (int i = 0; i < k; i++) {
              aTmp = ARES;
              ARES_INC = 0.0;
              *AP1++ += aTmp;
            }
          }
        }
      // both input arg and tangent are identical
      else {
        for (int l = 0; l < p; l++) {
          if (0 == ARES) {
            HOV_INC(Aarg1, k1)
            HOV_INC(Aarg2, k1)
            HOV_INC(Ares, k1)
          } else {
            double aTmp = ARES;
            ARES_INC = 0.0;
            MAXDEC(AARG1, aTmp); /*assume sthg like fmin(x,x) */
            MAXDEC(AARG2, aTmp);
            AARG1_INC_O;
            AARG2_INC_O;
            for (int i = 0; i < k; i++) {
              aTmp = ARES;
              ARES_INC = 0.0;
              AARG1_INC += aTmp / 2;
              AARG2_INC += aTmp / 2;
            }
          }
        }
        if (arg1 != arg2)
          MINDEC(ret_c, 1);
      }
      break;

      /*--------------------------------------------------------------------------*/
    case abs_val: /* abs_val */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));
      /* must be changed for hos_ov, but how? */
      /* seems to influence the return value  */
      GET_TAYL(res, k, p)

      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg, rpp_A[arg])
      Targ = rpp_T[arg];

      for (int l = 0; l < q; ++l) {
        x[l] = 0.0;
        jj[l] = 0;
        for (int i = 0; i < k; i++)
          if ((x[l] == 0.0) && (Targ[i] != 0.0)) {
            jj[l] = i;
            if (Targ[i] < 0.0)
              x[l] = -1.0;
            else
              x[l] = 1.0;
          }
        HOS_OV_INC(Targ, k)
      }
      Targ = rpp_T[arg];
      for (int l = 0; l < p; l++) {
        if (0 == ARES) {
          HOV_INC(Aarg, k1)
          HOV_INC(Ares, k1)
        } else {
          if (Targ[0] == 0.0) {
            ARES_INC = 0.0;
            AARG_INC = 5.0;
          } else {
            double aTmp = ARES;
            ARES_INC = 0.0;
            MAXDEC(AARG, aTmp);
            AARG_INC_O;
          }
          if (Targ[0] == 0.0)
            MINDEC(ret_c, 1);
          for (size_t i = 0; i < jj[l]; i++)
            ARES_INC = 0.0;
          Aarg += jj[l];
          for (size_t i = jj[l]; i < to_size_t(k); i++) {
            double aTmp = ARES;
            ARES_INC = 0.0;
            if ((coval != 0.0) && (x[l] < 0) && (aTmp != 0.0))
              MINDEC(ret_c, 2);
            if ((coval == 0.0) && (x[l] > 0) && (aTmp != 0.0))
              MINDEC(ret_c, 2);
            AARG_INC += x[l] * aTmp;
          }
        }
        HOS_OV_INC(Targ, k)
      }
      break;

      /*--------------------------------------------------------------------------*/
    case ceil_op: /* ceil_op */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      GET_TAYL(res, k, p)

      coval = (coval != ceil(*rpp_T[arg]));

      ASSIGN_A(Ares, rpp_A[res])

      for (int l = 0; l < p; l++)
        if (0 == ARES) {
          HOV_INC(Aarg, k1)
          HOV_INC(Ares, k1)
        } else {
          ARES_INC = 0.0;
          AARG_INC = 5.0;
          for (int i = 0; i < k; i++) {
            if ((coval != 0.0) && (ARES != 0.0))
              MINDEC(ret_c, 2);
            ARES_INC = 0.0;
          }
          HOV_INC(Aarg, k)
        }
      break;

      /*--------------------------------------------------------------------------*/
    case floor_op: /* floor_op */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      GET_TAYL(res, k, p)

      coval = (coval != floor(*rpp_T[arg]));

      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg, rpp_A[arg])

      for (int l = 0; l < p; l++)
        if (0 == ARES) {
          HOV_INC(Aarg, k1)
          HOV_INC(Ares, k1)
        } else {
          ARES = 0.0;
          AARG_INC = 5.0;
          for (int i = 0; i < k; i++) {
            if ((coval != 0.0) && (ARES != 0.0))
              MINDEC(ret_c, 2);
            ARES_INC = 0.0;
          }
          HOV_INC(Aarg, k)
        }
      break;

      /****************************************************************************/
      /*                                                             CONDITIONALS
       */

      /*--------------------------------------------------------------------------*/
    case cond_assign: /* cond_assign */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      GET_TAYL(res, k, p)

      ASSIGN_A(Aarg1, rpp_A[arg1])
      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg2, rpp_A[arg2])
      Targ = rpp_T[arg];

      /* olvo 980925 changed code a little bit */
      if (*Targ > 0.0) {
        if (res != arg1)
          for (int l = 0; l < p; l++) {
            if (0 == ARES) {
              HOV_INC(Ares, k1)
              HOV_INC(Aarg1, k1)
            } else {
              if (coval <= 0.0)
                MINDEC(ret_c, 2);
              MAXDEC(AARG1, ARES);
              ARES_INC = 0.0;
              AARG1_INC_O;
              for (int i = 0; i < k; i++) {
                AARG1_INC += ARES;
                ARES_INC = 0;
              }
            }
          }
        else
          for (int l = 0; l < p; l++) {
            if ((coval <= 0.0) && (ARES != 0.0))
              MINDEC(ret_c, 2);
            HOV_INC(Ares, k1)
          }
      } else /* TARG <= 0.0 */
      {
        if (res != arg2)
          for (int l = 0; l < p; l++) {
            if (0 == ARES) {
              HOV_INC(Ares, k1)
              HOV_INC(Aarg2, k1)
            } else {
              if (*Targ == 0.0) /* we are at the tie */
              {
                MINDEC(ret_c, 0);
                AARG1 = 5.0;
                AARG2_INC = 5.0;
              } else {
                if (coval <= 0.0)
                  MINDEC(ret_c, 2);
                MAXDEC(AARG2, ARES);
                AARG2_INC_O;
              }
              ARES_INC = 0.0;

              for (int i = 0; i < k; i++) {
                AARG2_INC += ARES;
                ARES_INC = 0;
              }
            }
            HOV_INC(Aarg1, k1)
          }
        else
          for (int l = 0; l < p; l++) {
            if (ARES != 0.0) {
              if (*Targ == 0.0) /* we are at the tie */
              {
                MINDEC(ret_c, 0);
                AARG1 = 5.0;
                AARG2 = 5.0;
              } else if (coval <= 0.0)
                MINDEC(ret_c, 2);
            }
            HOV_INC(Ares, k1)
            HOV_INC(Aarg1, k1)
            HOV_INC(Aarg2, k1)
          }
      }
      break;

    case cond_eq_assign: /* cond_eq_assign */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      GET_TAYL(res, k, p)

      ASSIGN_A(Aarg1, rpp_A[arg1])
      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg2, rpp_A[arg2])
      Targ = rpp_T[arg];

      /* olvo 980925 changed code a little bit */
      if (*Targ >= 0.0) {
        if (res != arg1)
          for (int l = 0; l < p; l++) {
            if (0 == ARES) {
              HOV_INC(Ares, k1)
              HOV_INC(Aarg1, k1)
            } else {
              if (coval < 0.0)
                MINDEC(ret_c, 2);
              MAXDEC(AARG1, ARES);
              ARES_INC = 0.0;
              AARG1_INC_O;
              for (int i = 0; i < k; i++) {
                AARG1_INC += ARES;
                ARES_INC = 0;
              }
            }
          }
        else
          for (int l = 0; l < p; l++) {
            if ((coval < 0.0) && (ARES != 0.0))
              MINDEC(ret_c, 2);
            HOV_INC(Ares, k1)
          }
      } else /* TARG < 0.0 */
      {
        if (res != arg2)
          for (int l = 0; l < p; l++) {
            if (0 == ARES) {
              HOV_INC(Ares, k1)
              HOV_INC(Aarg2, k1)
            } else {
              if (coval < 0.0)
                MINDEC(ret_c, 2);
              MAXDEC(AARG2, ARES);
              AARG2_INC_O;
              ARES_INC = 0.0;

              for (int i = 0; i < k; i++) {
                AARG2_INC += ARES;
                ARES_INC = 0;
              }
            }
            HOV_INC(Aarg1, k1)
          }
        else
          for (int l = 0; l < p; l++) {
            if (ARES != 0.0) {
              if (coval < 0.0)
                MINDEC(ret_c, 2);
            }
            HOV_INC(Ares, k1)
            HOV_INC(Aarg1, k1)
            HOV_INC(Aarg2, k1)
          }
      }
      break;

      /*--------------------------------------------------------------------------*/
    case cond_assign_s: /* cond_assign_s */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      GET_TAYL(res, k, p)

      ASSIGN_A(Aarg1, rpp_A[arg1])
      ASSIGN_A(Ares, rpp_A[res])
      Targ = rpp_T[arg];

      /* olvo 980925 changed code a little bit */
      if (*Targ == 0.0) /* we are at the tie */
      {
        for (int l = 0; l < p; l++) {
          if (ARES != 0.0)
            AARG1 = 5.0;
          HOV_INC(Aarg1, k1)
          HOV_INC(Ares, k1)
        }
        MINDEC(ret_c, 0);
      } else if (*Targ > 0.0) {
        if (res != arg1)
          for (int l = 0; l < p; l++) {
            if (0 == ARES) {
              HOV_INC(Ares, k1)
              HOV_INC(Aarg1, k1)
            } else {
              if (coval <= 0.0)
                MINDEC(ret_c, 2);
              MAXDEC(AARG1, ARES);
              ARES_INC = 0.0;
              AARG1_INC_O;
              for (int i = 0; i < k; i++) {
                (AARG1_INC) += ARES;
                ARES_INC = 0;
              }
            }
          }
        else
          for (int l = 0; l < p; l++) {
            if ((coval <= 0.0) && (ARES != 0.0))
              MINDEC(ret_c, 2);
            HOV_INC(Ares, k1)
          }
      }
      break;
    case cond_eq_assign_s: /* cond_eq_assign_s */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      GET_TAYL(res, k, p)

      ASSIGN_A(Aarg1, rpp_A[arg1])
      ASSIGN_A(Ares, rpp_A[res])
      Targ = rpp_T[arg];

      /* olvo 980925 changed code a little bit */
      if (*Targ >= 0.0) {
        if (res != arg1)
          for (int l = 0; l < p; l++) {
            if (0 == ARES) {
              HOV_INC(Ares, k1)
              HOV_INC(Aarg1, k1)
            } else {
              if (coval < 0.0)
                MINDEC(ret_c, 2);
              MAXDEC(AARG1, ARES);
              ARES_INC = 0.0;
              AARG1_INC_O;
              for (int i = 0; i < k; i++) {
                (AARG1_INC) += ARES;
                ARES_INC = 0;
              }
            }
          }
        else
          for (int l = 0; l < p; l++) {
            if ((coval < 0.0) && (ARES != 0.0))
              MINDEC(ret_c, 2);
            HOV_INC(Ares, k1)
          }
      }
      break;
      /*--------------------------------------------------------------------------*/
      /* NEW CONDITIONALS */
      /*--------------------------------------------------------------------------*/
#if defined(ADOLC_ADVANCED_BRANCHING)
    case neq_a_a:
    case eq_a_a:
    case le_a_a:
    case ge_a_a:
    case lt_a_a:
    case gt_a_a:
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));
      ASSIGN_A(Ares, rpp_A[res])

      FOR_0_LE_l_LT_pk1 ARES_INC = 0.0;

      GET_TAYL(res, k, p)
      break;
#endif

      /*--------------------------------------------------------------------------*/
    case subscript:
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));
      {
        size_t idx, numval = (size_t)trunc(fabs(coval));
        locint vectorloc;
        res = evalCtx.loadNextReverse<LocInfo>(
            tape.tapestats(LocInfo::bufferSize));
        vectorloc = evalCtx.loadNextReverse<LocInfo>(
            tape.tapestats(LocInfo::bufferSize));
        arg = evalCtx.loadNextReverse<LocInfo>(
            tape.tapestats(LocInfo::bufferSize));
        Targ = rpp_T[arg];
        idx = (size_t)trunc(fabs(*Targ));
        if (idx >= numval)
          fprintf(DIAG_OUT,
                  "ADOL-C warning: index out of bounds while subscripting "
                  "n=%zu, idx=%zu\n",
                  numval, idx);
        arg1 = vectorloc + idx;
        ASSIGN_A(Aarg1, rpp_A[arg1])
        ASSIGN_A(Ares, rpp_A[res])

        for (int l = 0; l < p; l++)
          if (0 == ARES) {
            HOV_INC(Aarg1, k1)
            HOV_INC(Ares, k1)
          } else {
            MAXDEC(AARG1, ARES);
            AARG1_INC_O;
            ARES_INC = 0.0;
            for (int i = 0; i < k; i++) {
              AARG1_INC += ARES;
              ARES_INC = 0.0;
            }
          }
        GET_TAYL(res, k, p)
      }
      break;

    case subscript_ref:
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));
      {
        size_t idx, numval = (size_t)trunc(fabs(coval));
        locint vectorloc;
        res = evalCtx.loadNextReverse<LocInfo>(
            tape.tapestats(LocInfo::bufferSize));
        vectorloc = evalCtx.loadNextReverse<LocInfo>(
            tape.tapestats(LocInfo::bufferSize));
        arg = evalCtx.loadNextReverse<LocInfo>(
            tape.tapestats(LocInfo::bufferSize));
        Targ = rpp_T[arg];
        Tres = rpp_T[res];
        idx = (size_t)trunc(fabs(*Targ));
        if (idx >= numval)
          fprintf(DIAG_OUT,
                  "ADOL-C warning: index out of bounds while subscripting "
                  "(ref) n=%zu, idx=%zu\n",
                  numval, idx);
        arg1 = (size_t)trunc(fabs(*Tres));
        /*
         * This is actually NOP
         * basically all we need is that arg1 == vectorloc[idx]
         * so doing a check here is probably good
         */
        if (arg1 != vectorloc + idx)
          ADOLCError::fail(
              ADOLCError::ErrorType::ADUBREF_SAFE_MODE, CURRENT_LOCATION,
              ADOLCError::FailInfo{.info5 = vectorloc + idx, .info6 = arg1});

        GET_TAYL(res, k, p)
      }
      break;

    case ref_copyout:
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      Targ1 = rpp_T[arg1];
      arg = (size_t)trunc(fabs(*Targ1));

      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg, rpp_A[arg])

      for (int l = 0; l < p; l++)
        if (0 == ARES) {
          HOV_INC(Aarg, k1)
          HOV_INC(Ares, k1)
        } else {
          MAXDEC(AARG, ARES);
          AARG_INC_O;
          ARES_INC = 0.0;
          for (int i = 0; i < k; i++) {
            AARG_INC += ARES;
            ARES_INC = 0.0;
          }
        }
      GET_TAYL(res, k, p)
      break;

    case ref_incr_a: /* Increment an adouble    incr_a */
    case ref_decr_a: /* Increment an adouble    decr_a */
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      Targ1 = rpp_T[arg1];
      res = (size_t)trunc(fabs(*Targ1));

      GET_TAYL(res, k, p)
      break;

    case ref_assign_d: /* assign an adouble variable a    assign_d */
      /* double value. (=) */
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));
      /* fallthrough */
    case ref_assign_d_zero: /* assign an adouble a        assign_d_zero */
    case ref_assign_d_one:  /* double value. (=)           assign_d_one */
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      Targ1 = rpp_T[arg1];
      res = (size_t)trunc(fabs(*Targ1));

      ASSIGN_A(Ares, rpp_A[res])

      FOR_0_LE_l_LT_pk1 ARES_INC = 0.0;

      GET_TAYL(res, k, p)
      break;

    case ref_assign_a: /* assign an adouble variable an    assign_a */
      /* adouble value. (=) */
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      Targ1 = rpp_T[arg1];
      res = (size_t)trunc(fabs(*Targ1));

      ASSIGN_A(Aarg, rpp_A[arg])
      ASSIGN_A(Ares, rpp_A[res])

      for (int l = 0; l < p; l++)
        if (0 == ARES) {
          HOV_INC(Aarg, k1)
          HOV_INC(Ares, k1)
        } else {
          MAXDEC(AARG, ARES);
          AARG_INC_O;
          ARES_INC = 0.0;
          for (int i = 0; i < k; i++) { /* ! no temporary */
            AARG_INC += ARES;
            ARES_INC = 0.0;
          }
        }

      GET_TAYL(res, k, p)
      break;

    case ref_assign_ind: /* assign an adouble variable an    assign_ind */
      /* independent double value (<<=) */
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      Targ1 = rpp_T[arg1];
      res = (size_t)trunc(fabs(*Targ1));
      ASSIGN_A(Ares, rpp_A[res])

      for (int l = 0; l < p; l++) {
#ifdef _HOV_
        if (nonzero) /* ??? question: why here? */
          nonzero[l][indexi] = static_cast<short>(ARES);
#endif /* _HOV_ */
        ARES_INC_O;
        for (int i = 0; i < k; i++)
          RESULTS(l, indexi, i) = ARES_INC;
      }

      GET_TAYL(res, k, p)
      indexi--;
      break;

    case ref_eq_plus_d: /* Add a floating point to an    eq_plus_d */
                        /* adouble. (+=) */
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      Targ1 = rpp_T[arg1];
      res = (size_t)trunc(fabs(*Targ1));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      GET_TAYL(res, k, p)
      break;

    case ref_eq_plus_a: /* Add an adouble to another    eq_plus_a */
      /* adouble. (+=) */
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      Targ1 = rpp_T[arg1];
      res = (size_t)trunc(fabs(*Targ1));
      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg, rpp_A[arg])

      for (int l = 0; l < p; l++)
        if (0 == ARES) {
          HOV_INC(Ares, k1)
          HOV_INC(Aarg, k1)
        } else {
          MAXDEC(AARG, ARES);
          AARG_INC_O;
          ARES_INC_O;
          for (int i = 0; i < k; i++)
            AARG_INC += ARES_INC;
        }

      GET_TAYL(res, k, p)
      break;

    case ref_eq_min_d: /* Subtract a floating point from an    eq_min_d */
      /* adouble. (-=) */
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      Targ1 = rpp_T[arg1];
      res = (size_t)trunc(fabs(*Targ1));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      GET_TAYL(res, k, p)
      break;

    case ref_eq_min_a: /* Subtract an adouble from another    eq_min_a */
      /* adouble. (-=) */
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      Targ1 = rpp_T[arg1];
      res = (size_t)trunc(fabs(*Targ1));
      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg, rpp_A[arg])

      for (int l = 0; l < p; l++)
        if (0 == ARES) {
          HOV_INC(Ares, k1)
          HOV_INC(Aarg, k1)
        } else {
          MAXDEC(AARG, ARES);
          AARG_INC_O;
          ARES_INC_O;
          for (int i = 0; i < k; i++)
            AARG_INC -= ARES_INC;
        }

      GET_TAYL(res, k, p)
      break;

    case ref_eq_mult_d: /* Multiply an adouble by a    eq_mult_d */
      /* floating point. (*=) */
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      Targ1 = rpp_T[arg1];
      res = (size_t)trunc(fabs(*Targ1));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      ASSIGN_A(Ares, rpp_A[res])

      for (int l = 0; l < p; l++)
        if (0 == ARES_INC)
          HOV_INC(Ares, k) else for (int i = 0; i < k; i++) ARES_INC *= coval;

      GET_TAYL(res, k, p)
      break;

    case ref_eq_mult_a: /* Multiply one adouble by another    eq_mult_a */
      /* (*=) */
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      Targ1 = rpp_T[arg1];
      res = (size_t)trunc(fabs(*Targ1));

      GET_TAYL(res, k, p)

      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg, rpp_A[arg])
      Tres = rpp_T[res];
      Targ = rpp_T[arg];

      for (int l = 0; l < p; l++) {
        if (0 == ARES) {
          HOV_INC(Aarg, k1)
          HOV_INC(Ares, k1)
        } else {
          MAXDEC(ARES, 2.0);
          MAXDEC(AARG, ARES);
          AARG_INC_O;
          ARES_INC_O;
          conv(k, Ares, Targ, rp_Atemp.data());
          if (arg != res) {
            inconv(k, Ares, Tres, Aarg);
            for (int i = 0; i < k; i++)
              ARES_INC = rp_Atemp[i];
          } else
            for (int i = 0; i < k; i++)
              ARES_INC = 2.0 * rp_Atemp[i];
          HOV_INC(Aarg, k)
          HOS_OV_INC(Tres, k)
          HOS_OV_INC(Targ, k)
        }
      }
      break;

    case vec_copy:

      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      size =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      for (locint qq = 0; qq < size; qq++) {

        ASSIGN_A(Aarg, rpp_A[arg + qq])
        ASSIGN_A(Ares, rpp_A[res + qq])

        for (int l = 0; l < p; l++)
          if (0 == ARES) {
            HOV_INC(Aarg, k1)
            HOV_INC(Ares, k1)
          } else {
            MAXDEC(AARG, ARES);
            AARG_INC_O;
            ARES_INC = 0.0;
            for (int i = 0; i < k; i++) { /* ! no temporary */
              AARG_INC += ARES;
              ARES_INC = 0.0;
            }
          }

        GET_TAYL(res + qq, k, p)
      }

      break;

    case vec_dot:
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      size =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      for (locint qq = 0; qq < size; qq++) {
        ASSIGN_A(Ares, rpp_A[res])
        ASSIGN_A(Aarg2, rpp_A[arg2 + qq])
        ASSIGN_A(Aarg1, rpp_A[arg1 + qq])
        Targ1 = rpp_T[arg1 + qq];
        Targ2 = rpp_T[arg2 + qq];
        for (int l = 0; l < p; l++) {
          if (0 == ARES) {
            HOV_INC(Aarg1, k1)
            HOV_INC(Aarg2, k1)
            HOV_INC(Ares, k1)
          } else {
            comp = (ARES > 2.0) ? ARES : 2.0;
            ARES_INC = comp;
            MAXDEC(AARG1, comp);
            MAXDEC(AARG2, comp);
            AARG1_INC_O;
            AARG2_INC_O;

            inconv(k, Ares, Targ1, Aarg2);
            inconv(k, Ares, Targ2, Aarg1);

            HOV_INC(Ares, k)
            HOV_INC(Aarg1, k)
            HOV_INC(Aarg2, k)
            HOS_OV_INC(Targ1, k)
            HOS_OV_INC(Targ2, k)
            HOS_OV_INC(Tres, k)
          }
        }
      }
      GET_TAYL(res, k, p)
      break;

    case vec_axpy:
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      size =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      for (locint qq = 0; qq < size; qq++) {
        ASSIGN_A(Ares, rpp_A[res + qq])
        ASSIGN_A(Aarg, rpp_A[arg])
        ASSIGN_A(Aarg2, rpp_A[arg2 + qq])
        ASSIGN_A(Aarg1, rpp_A[arg1 + qq])
        Targ = rpp_T[arg];
        Targ1 = rpp_T[arg1 + qq];
        if (0 == ARES) {
          HOV_INC(Aarg, k1)
          HOV_INC(Aarg1, k1)
          HOV_INC(Aarg2, k1)
          HOV_INC(Ares, k1)
        } else {
          comp = (ARES > 2.0) ? ARES : 2.0;
          MAXDEC(AARG2, ARES);
          ARES_INC = 0.0;
          MAXDEC(AARG, comp);
          MAXDEC(AARG1, comp);
          AARG_INC_O;
          AARG1_INC_O;
          AARG2_INC_O;
          copyAndZeroset(k, Ares, rp_Atemp.data());
          inconv(k, rp_Atemp.data(), Targ1, Aarg);
          inconv(k, rp_Atemp.data(), Targ, Aarg1);
          for (int i = 0; i < k; i++)
            AARG2_INC += rp_Atemp[i];

          HOV_INC(Ares, k)
          HOV_INC(Aarg, k)
          HOV_INC(Aarg1, k)
          HOS_OV_INC(Targ, k)
          HOS_OV_INC(Targ1, k)
        }
        GET_TAYL(res + qq, k, p)
      }
      break;

    case ref_cond_assign: /* cond_assign */
    {
      revreal *Tref;
      locint ref =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      Tref = rpp_T[ref];

      res = (size_t)trunc(fabs(*Tref));
      GET_TAYL(res, k, p)

      ASSIGN_A(Aarg1, rpp_A[arg1])
      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg2, rpp_A[arg2])
      Targ = rpp_T[arg];

      /* olvo 980925 changed code a little bit */
      if (*Targ > 0.0) {
        if (res != arg1)
          for (int l = 0; l < p; l++) {
            if (0 == ARES) {
              HOV_INC(Ares, k1)
              HOV_INC(Aarg1, k1)
            } else {
              if (coval <= 0.0)
                MINDEC(ret_c, 2);
              MAXDEC(AARG1, ARES);
              ARES_INC = 0.0;
              AARG1_INC_O;
              for (int i = 0; i < k; i++) {
                AARG1_INC += ARES;
                ARES_INC = 0;
              }
            }
          }
        else
          for (int l = 0; l < p; l++) {
            if ((coval <= 0.0) && (ARES != 0.0))
              MINDEC(ret_c, 2);
            HOV_INC(Ares, k1)
          }
      } else /* TARG <= 0.0 */
      {
        if (res != arg2)
          for (int l = 0; l < p; l++) {
            if (0 == ARES) {
              HOV_INC(Ares, k1)
              HOV_INC(Aarg2, k1)
            } else {
              if (*Targ == 0.0) /* we are at the tie */
              {
                MINDEC(ret_c, 0);
                AARG1 = 5.0;
                AARG2_INC = 5.0;
              } else {
                if (coval <= 0.0)
                  MINDEC(ret_c, 2);
                MAXDEC(AARG2, ARES);
                AARG2_INC_O;
              }
              ARES_INC = 0.0;

              for (int i = 0; i < k; i++) {
                AARG2_INC += ARES;
                ARES_INC = 0;
              }
            }
            HOV_INC(Aarg1, k1)
          }
        else
          for (int l = 0; l < p; l++) {
            if (ARES != 0.0) {
              if (*Targ == 0.0) /* we are at the tie */
              {
                MINDEC(ret_c, 0);
                AARG1 = 5.0;
                AARG2 = 5.0;
              } else if (coval <= 0.0)
                MINDEC(ret_c, 2);
            }
            HOV_INC(Ares, k1)
            HOV_INC(Aarg1, k1)
            HOV_INC(Aarg2, k1)
          }
      }
    } break;
    case ref_cond_eq_assign: /* cond_eq_assign */
    {
      revreal *Tref;
      locint ref =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      Tref = rpp_T[ref];

      res = (size_t)trunc(fabs(*Tref));
      GET_TAYL(res, k, p)

      ASSIGN_A(Aarg1, rpp_A[arg1])
      ASSIGN_A(Ares, rpp_A[res])
      ASSIGN_A(Aarg2, rpp_A[arg2])
      Targ = rpp_T[arg];

      /* olvo 980925 changed code a little bit */
      if (*Targ >= 0.0) {
        if (res != arg1)
          for (int l = 0; l < p; l++) {
            if (0 == ARES) {
              HOV_INC(Ares, k1)
              HOV_INC(Aarg1, k1)
            } else {
              if (coval < 0.0)
                MINDEC(ret_c, 2);
              MAXDEC(AARG1, ARES);
              ARES_INC = 0.0;
              AARG1_INC_O;
              for (int i = 0; i < k; i++) {
                AARG1_INC += ARES;
                ARES_INC = 0;
              }
            }
          }
        else
          for (int l = 0; l < p; l++) {
            if ((coval < 0.0) && (ARES != 0.0))
              MINDEC(ret_c, 2);
            HOV_INC(Ares, k1)
          }
      } else /* TARG < 0.0 */
      {
        if (res != arg2)
          for (int l = 0; l < p; l++) {
            if (0 == ARES) {
              HOV_INC(Ares, k1)
              HOV_INC(Aarg2, k1)
            } else {
              if (coval < 0.0)
                MINDEC(ret_c, 2);
              MAXDEC(AARG2, ARES);
              AARG2_INC_O;
              ARES_INC = 0.0;

              for (int i = 0; i < k; i++) {
                AARG2_INC += ARES;
                ARES_INC = 0;
              }
            }
            HOV_INC(Aarg1, k1)
          }
        else
          for (int l = 0; l < p; l++) {
            if (ARES != 0.0) {
              if (coval < 0.0)
                MINDEC(ret_c, 2);
            }
            HOV_INC(Ares, k1)
            HOV_INC(Aarg1, k1)
            HOV_INC(Aarg2, k1)
          }
      }
    } break;

    case ref_cond_assign_s: /* cond_assign_s */
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      Targ2 = rpp_T[arg2];
      res = (size_t)trunc(fabs(*Targ2));

      GET_TAYL(res, k, p)

      ASSIGN_A(Aarg1, rpp_A[arg1])
      ASSIGN_A(Ares, rpp_A[res])
      Targ = rpp_T[arg];

      /* olvo 980925 changed code a little bit */
      if (*Targ == 0.0) /* we are at the tie */
      {
        for (int l = 0; l < p; l++) {
          if (ARES != 0.0)
            AARG1 = 5.0;
          HOV_INC(Aarg1, k1)
          HOV_INC(Ares, k1)
        }
        MINDEC(ret_c, 0);
      } else if (*Targ > 0.0) {
        if (res != arg1)
          for (int l = 0; l < p; l++) {
            if (0 == ARES) {
              HOV_INC(Ares, k1)
              HOV_INC(Aarg1, k1)
            } else {
              if (coval <= 0.0)
                MINDEC(ret_c, 2);
              MAXDEC(AARG1, ARES);
              ARES_INC = 0.0;
              AARG1_INC_O;
              for (int i = 0; i < k; i++) {
                (AARG1_INC) += ARES;
                ARES_INC = 0;
              }
            }
          }
        else
          for (int l = 0; l < p; l++) {
            if ((coval <= 0.0) && (ARES != 0.0))
              MINDEC(ret_c, 2);
            HOV_INC(Ares, k1)
          }
      }
      break;

    case ref_cond_eq_assign_s: /* cond_eq_assign_s */
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      Targ2 = rpp_T[arg2];
      res = (size_t)trunc(fabs(*Targ2));

      GET_TAYL(res, k, p)

      ASSIGN_A(Aarg1, rpp_A[arg1])
      ASSIGN_A(Ares, rpp_A[res])
      Targ = rpp_T[arg];

      /* olvo 980925 changed code a little bit */
      if (*Targ >= 0.0) {
        if (res != arg1)
          for (int l = 0; l < p; l++) {
            if (0 == ARES) {
              HOV_INC(Ares, k1)
              HOV_INC(Aarg1, k1)
            } else {
              if (coval < 0.0)
                MINDEC(ret_c, 2);
              MAXDEC(AARG1, ARES);
              ARES_INC = 0.0;
              AARG1_INC_O;
              for (int i = 0; i < k; i++) {
                (AARG1_INC) += ARES;
                ARES_INC = 0;
              }
            }
          }
        else
          for (int l = 0; l < p; l++) {
            if ((coval < 0.0) && (ARES != 0.0))
              MINDEC(ret_c, 2);
            HOV_INC(Ares, k1)
          }
      }
      break;

      /****************************************************************************/
      /*                                                          REMAINING
       * STUFF */

      /*--------------------------------------------------------------------------*/
    case take_stock_op: /* take_stock_op */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      size =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      evalCtx.get_val_v_r(size);

      res += size;
      for (size_t ls = size; ls > 0; ls--) {
        res--;

        ASSIGN_A(Ares, rpp_A[res])

        FOR_0_LE_l_LT_pk1 ARES_INC = 0.0;
      }
      break;

      /*--------------------------------------------------------------------------*/
    case death_not: /* death_not */
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      for (size_t j = arg1; j <= arg2; j++) {
        ASSIGN_A(Aarg1, rpp_A[j])

        for (int l = 0; l < p; l++)
          for (int i = 0; i < k1; i++)
            AARG1_INC = 0.0;
      }

      for (size_t j = arg1; j <= arg2; j++)
        GET_TAYL(j, k, p)

      break;
#ifdef _HOS_ /* HOS */

      /*--------------------------------------------------------------------------*/
    case ext_diff: /* extern differentiated function */
    {
      // TODO: higher-order reverse does not yet honor nestedReverseEval the way
      // fo_rev.cpp does for nested reverse callbacks.
      assert(false &&
             "TODO: add nestedReverseEval accumulation semantics to ho_rev.cpp "
             "before supporting nested higher-order reverse passes.");

      m = static_cast<int>(evalCtx.loadNextReverse<LocInfo>(
          tape.tapestats(LocInfo::bufferSize)));
      n = static_cast<int>(evalCtx.loadNextReverse<LocInfo>(
          tape.tapestats(LocInfo::bufferSize)));
      tape.ext_diff_fct_index(evalCtx.loadNextReverse<LocInfo>(
          tape.tapestats(LocInfo::bufferSize)));
      edfct = get_ext_diff_fct(tape.tapeId(), tape.ext_diff_fct_index());
      edfct->q = nrows;
      /* degree is not known when registering external functions,
         so do memory allocation here (at least for now) */
      double **dpp_U = new double *[m];
      double **dpp_Z = new double *[n];

      if (edfct->ADOLC_EXT_FCT_POINTER == NULL)
        ADOLCError::fail(ADOLCError::ErrorType::EXT_DIFF_NULLPOINTER_FUNCTION,
                         CURRENT_LOCATION);

      arg = edfct->firstDepLocation + m - 1;
      for (int loop = 0; loop < m; ++loop) {
        // First entry of rpp_A[arg] is algorithmic dependency --> skip that!
        dpp_U[loop] = rpp_A[arg] + 1;
        ++arg;
      }

      arg = edfct->firstIndLocation;
      for (int loop = 0; loop < n; ++loop) {
        // This should copy data in case `revreal` is not double.
        // (Note: copy back below doesn't actually do anything until this is
        // changed to a copy.) (Note: first entry is alg. dependency which we
        // just skip here for now.)
        dpp_Z[loop] = rpp_A[arg] + 1;
        ++arg;
      }
      arg = edfct->firstIndLocation;
      double **dpp_x = rpp_T.data() + arg;
      arg = edfct->firstDepLocation;
      double **dpp_y = rpp_T.data() + arg;
      int ext_retc = edfct->ADOLC_EXT_FCT_COMPLETE;
      MINDEC(ret_c, ext_retc);

      res = edfct->firstDepLocation;
      // Ares = A[res];
      for (int loop = 0; loop < m; ++loop) {
        for (int l = 0; l < q; ++l) {
          // ADJOINT_BUFFER_RES_L = 0.; /* \bar{v}_i = 0 !!! */
          // rpp_T[res][l] = 0.0;
          rpp_A[res][l] = 0.0;
        }
        ++res;
      }
      res = edfct->firstIndLocation;
      for (int loop = 0; loop < n; ++loop) {
        // ADOLC_EXT_FCT_COPY_ADJOINTS_BACK(ADOLC_EXT_FCT_Z[loop],ADJOINT_BUFFER_RES);
        // Hmm, ist das nicht falsch? Wir sollten rpp_T vermutlich nicht
        // anfassen. Sonst ändert sich ja das Ergebnis wenn man das Band
        // nochmal abspielt? rpp_T[res] = dpp_Z[loop]; Assume non-smooth?
        rpp_A[res][0] = 5.0;
        for (int i = 0; i < k; i++) {
          // `i+1` to do something similar a `ARES_INC_O`
          // I still don't understand this ARES_INC_O,
          // but apparently the first place is used to store
          // some flag or so I don't understand (see me wondering
          // in mult_a_a...)
          rpp_A[res][i + 1] = dpp_Z[loop][i];
        }
        ++res;
      }
      if (edfct->dp_y_priorRequired) {
        arg = edfct->firstDepLocation + m - 1;
        for (int loop = 0; loop < m; ++loop, --arg) {
          // ADOLC_GET_TAYLOR(arg);
          GET_TAYL(arg, k, p);
        }
      }
      if (edfct->dp_x_changes) {
        arg = edfct->firstIndLocation + n - 1;
        for (int loop = 0; loop < n; ++loop, --arg) {
          // ADOLC_GET_TAYLOR(arg);
          GET_TAYL(arg, k, p);
        }
      }
      delete[] dpp_Z;
      delete[] dpp_U;

      break;
    }
#endif
      /*--------------------------------------------------------------------------*/
    default: /* default */
      /*             Die here, we screwed up     */
      ADOLCError::fail(ADOLCError::ErrorType::NO_SUCH_OP, CURRENT_LOCATION,
                       ADOLCError::FailInfo{.info7 = operation});
      break;
    } /* endswitch */

    /* Get the next operation */
    operation =
        evalCtx.loadNextReverse<OpInfo>(tape.tapestats(OpInfo::bufferSize));
#if defined(ADOLC_DEBUG)
    ++countPerOperation[operation];
#endif /* ADOLC_DEBUG */
  }

#if defined(ADOLC_DEBUG)
  printf("\nTape contains:\n");
  for (v = 0; v < 256; ++v)
    if (countPerOperation[v] > 0)
      printf("operation %3d: %6d time(s) - %6d taylors read (%10.2f per "
             "operation)\n",
             v, countPerOperation[v], taylorPerOperation[v],
             (double)taylorPerOperation[v] / (double)countPerOperation[v]);
  printf("\n");
#endif /* ADOLC_DEBUG */

  if (tape.isExclusiveNonLocking()) {
    tape.end_sweep(std::move(evalCtx));
  } else {
    tape.end_sweep(evalCtx);
  }
  return ret_c;
}

/****************************************************************************/
/*                                                               THAT'S ALL */

END_C_DECLS
