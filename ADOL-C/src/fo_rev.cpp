/*----------------------------------------------------------------------------
 ADOL-C -- Automatic Differentiation by Overloading in C++
 File:     fo_rev.cpp
 Revision: $Id$
 Contents: Contains the routines :
           fos_reverse (first-order-scalar reverse mode)  : define _FOS_
           fov_reverse (first-order-vector reverse mode)  : define _FOV_
           int_reverse_tight,
                ( first-order-vector reverse mode for bit patterns,
                  checks all dependences on taylors and real values,
                  more precize)
           int_reverse_safe,
                ( first-order-vector reverse mode for bit patterns,
                  return always 3,
                  no dependences on taylors and real values,
                  faster than tight)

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

double*** full family of         ------------          weigth matrix x
results   Taylor-Jacobians       ------------          Taylor Jacobians

*****************************************************************************/

/****************************************************************************/
/*                                                                   MACROS */
#undef _ADOLC_VECTOR_

/*--------------------------------------------------------------------------*/
#ifdef _FOS_
#ifdef _ABS_NORM_
#define GENERATED_FILENAME "fos_pl_reverse"
#else
#ifdef _ABS_NORM_SIG_
#define GENERATED_FILENAME "fos_pl_sig_reverse"
#else
#define GENERATED_FILENAME "fos_reverse"
#endif
#endif

#define RESULTS(l, indexi) results[indexi]
#define LAGRANGE(l, indexd) lagrange[indexd]
#define RESULTSTRANS(l, indexi) results[indexi]
#define LAGRANGETRANS(l, indexd) lagrange[indexd]

/*--------------------------------------------------------------------------*/
#elif _FOV_
#ifdef _ABS_NORM_
#define GENERATED_FILENAME "fov_pl_reverse"
#else
#define GENERATED_FILENAME "fov_reverse"
#endif // _ABS_NORM_
#define _ADOLC_VECTOR_

#define RESULTS(l, indexi) results[l][indexi]
#define LAGRANGE(l, indexd) lagrange[l][indexd]
#define RESULTSTRANS(l, indexi) results[indexi][l]
#define LAGRANGETRANS(l, indexd) lagrange[indexd][l]
#else
#if defined(_INT_REV_)
#if defined(_TIGHT_)
#define GENERATED_FILENAME "int_reverse_t"
#endif
#if defined(_NTIGHT_)
#define GENERATED_FILENAME "int_reverse_s"
#endif
#define RESULTS(l, indexi) results[l][indexi]
#define LAGRANGE(l, indexd) lagrange[l][indexd]
#define RESULTSTRANS(l, indexi) results[indexi][l]
#define LAGRANGETRANS(l, indexd) lagrange[indexd][l]
#else
#error Error ! Define [_FOS_ | _FOV_ | _INT_REV_SAFE_ | _INT_REV_TIGHT_ ]
#endif
#endif
/*--------------------------------------------------------------------------*/
/*                                                     access to variables  */

#ifdef _FOS_
#define AARG *Aarg
#define AARG1 *Aarg1
#define AARG2 *Aarg2

#define ARES_INC *Ares
#define AARG_INC *Aarg
#define AARG1_INC *Aarg1
#define AARG2_INC *Aarg2

#define ARES_INC_O Ares
#define AARG_INC_O / adAarg
#define AARG1_INC_O Aarg1
#define AARG2_INC_O Aarg2

#define ASSIGN_A(a, b) a = &b;

#else /* _FOV_ */
#ifdef _FOV_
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
#else
#ifdef _INT_REV_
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
#endif
#endif

#define TRES rp_T[res]
#define TARG rp_T[arg]
#define TARG1 rp_T[arg1]
#define TARG2 rp_T[arg2]

/*--------------------------------------------------------------------------*/
/*                                                              loop stuff  */
#ifdef _ADOLC_VECTOR_
#define FOR_0_LE_l_LT_p for (int l = 0; l < p; l++)
#else
#ifdef _INT_REV_
#define FOR_0_LE_l_LT_p for (int l = 0; l < p; l++) // Apparently not used
#else
#define FOR_0_LE_l_LT_p
#endif
#endif

/* END Macros */

/****************************************************************************/
/*                                                       NECESSARY INCLUDES */
#include <adolc/adalloc.h>
#include <adolc/adolcerror.h>
#include <adolc/dvlparms.h>
#include <adolc/externfcts.h>
#include <adolc/interfaces.h>
#include <adolc/internal/common.h>
#include <adolc/oplate.h>
#include <adolc/tape_interface.h>
#include <adolc/valuetape/infotype.h>
#include <adolc/valuetape/valuetape.h>
#include <cmath>
#include <shared_mutex>

#ifdef ADOLC_MEDIPACK_SUPPORT
#include <adolc/medipacksupport_p.h>
#endif
#ifdef ADOLC_AMPI_SUPPORT
#include "ampi/ampi.h"
#include "ampi/libCommon/modified.h"
#endif

using ADOLC::Matrix;

BEGIN_C_DECLS

/****************************************************************************/
/*                                                             NOW THE CODE */

#ifdef _FOS_
/****************************************************************************/
/* First-Order Scalar Reverse Pass.                                         */
/****************************************************************************/
#ifdef _ABS_NORM_REDUCED_
/****************************************************************************/
/* Abs-Normal extended adjoint with kept switches */
/****************************************************************************/
int fos_pl_reverse_reduced(
    short tnum, /* tape id */
    int depen,  /* consistency chk on # of deps */
    int indep,  /* consistency chk on # of indeps */
    int swchk,  /* consistency chk on # of switches */
    const double *lagrange, const double *lagrangeSwitch, double *results,
    double *resultsSwitch, /* coefficient vectors*/
    int numKeptSwitches,
    const std::vector<bool> &isKeptSwitch) /* which switches are kept*/
#elif defined(_ABS_NORM_)
/****************************************************************************/
/* Abs-Normal extended adjoint row computation.                             */
/****************************************************************************/
int fos_pl_reverse(short tnum, /* tape id */
                   int depen,  /* consistency chk on # of deps */
                   int indep,  /* consistency chk on # of indeps */
                   int swchk,  /* consistency chk on # of switches */
                   const double *lagrange, const double *lagrangeSwitch,
                   double *results,
                   double *resultsSwitch) /*  coefficient vectors */
#elif defined(_ABS_NORM_SIG_)
/****************************************************************************/
/* Abs-Normal extended adjoint row computation.                             */
/****************************************************************************/
int fos_pl_sig_reverse(short tnum, /* tape id */
                       int depen,  /* consistency chk on # of deps */
                       int indep,  /* consistency chk on # of indeps */
                       int swchk,  /* consistency chk on # of switches */
                       const short *siggrad, const double *lagrange,
                       double *results) /*  coefficient vectors */
#else
int fos_reverse(short tnum, /* tape id */
                int depen,  /* consistency chk on # of deps */
                int indep,  /* consistency chk on # of indeps */
                const double *lagrange,
                double *results) /*  coefficient vectors */

#endif
#elif _FOV_
/****************************************************************************/
/* First-Order Vector Reverse Pass.                                         */
/****************************************************************************/
#ifdef _ABS_NORM_REDUCED_
int fov_pl_reverse_reduced(
    short tnum,                    /* tape id */
    int depen,                     /* consistency chk on # of deps */
    int indep,                     /* consistency chk on # of indeps */
    int swchk, int nrows,          /* # of Jacobian rows being calculated */
    const double *const *lagrange, /* domain weight vector */
    const double *const *lagrangeSwitch,
    double **results,       /* result matrix indeps*/
    double **resultsSwitch, /* result matrix switchvars */
    int numKeptSwitches,
    const std::vector<bool> &isKeptSwitch) /* which switches are kept*/
#elif defined(_ABS_NORM_)
int fov_pl_reverse(short tnum, /* tape id */
                   int depen,  /* consistency chk on # of deps */
                   int indep,  /* consistency chk on # of indeps */
                   int swchk,
                   int nrows, /* # of Jacobian rows being calculated */
                   const double *const *lagrange, /* domain weight vector */
                   const double *const *lagrangeSwitch,
                   double **results,       /* result matrix indeps*/
                   double **resultsSwitch) /* result matrix switchvars */

#else
int fov_reverse(short tnum, /* tape id */
                int depen,  /* consistency chk on # of deps */
                int indep,  /* consistency chk on # of indeps */
                int nrows,  /* # of Jacobian rows being calculated */
                const double *const *lagrange, /* domain weight vector */
                double **results) /* matrix of coefficient vectors */
#endif // _ABS_NORM_

#elif defined(_INT_REV_)
#if defined(_TIGHT_)
/****************************************************************************/
/* First Order Vector version of the reverse mode for bit patterns, tight   */
/****************************************************************************/
int int_reverse_tight(
    short tnum, /* tape id                               */
    int depen,  /* consistency chk on # of deps          */
    int indep,  /* consistency chk on # of indeps        */
    int nrows,  /* # of Jacobian rows being calculated   */
    const bitword_t *const *lagrange, /* domain weight vector[var][row](in)*/
    bitword_t **results)              /* matrix of coeff. vectors[var][row]*/

#elif defined(_NTIGHT_)
/****************************************************************************/
/* First Order Vector version of the reverse mode, bit pattern, safe        */
/****************************************************************************/
int int_reverse_safe(
    short tnum, /* tape id                               */
    int depen,  /* consistency chk on # of deps          */
    int indep,  /* consistency chk on # of indeps        */
    int nrows,  /* # of Jacobian rows being calculated   */
    const bitword_t *const *lagrange, /* domain weight vector[var][row](in)*/
    bitword_t **results)              /* matrix of coeff. vectors[var][row]*/
#else
#error Neither _TIGHT_ nor _NTIGHT_ defined
#endif
#endif
{
  using ValInfo = ADOLC::detail::ValInfo<TapeEvaluationContext, ErrorType>;
  using LocInfo = ADOLC::detail::LocInfo<TapeEvaluationContext, ErrorType>;
  using OpInfo = ADOLC::detail::OpInfo<TapeEvaluationContext, ErrorType>;
#if !defined(_INT_REV_) || !defined(_NTIGHT_)
  using TayInfo = ADOLC::detail::TayInfo<TapeEvaluationContext, ErrorType>;
#endif
  ValueTape &tape = findTape(tnum);
  /****************************************************************************/
  /*                                                           ALL VARIABLES  */
  unsigned char operation; /* operation code */
  int ret_c = 3;           /* return value */

  locint size = 0;
  locint res = 0;
  locint arg = 0;
  locint arg1 = 0;
  locint arg2 = 0;

#if !defined(_NTIGHT_)
  double coval = 0;
#endif

  size_t indexi = 0;
  size_t indexd = 0;
#if defined(_ABS_NORM_) || defined(_ABS_NORM_SIG_)
  int switchnum = 0;
#if defined(_ABS_NORM_REDUCED_)
  int keptSwitchIdx = 0;
#endif
#endif

  /*--------------------------------------------------------------------------*/
  /* Adjoint stuff */
#ifdef _FOS_
  // We want to store number of directions in edfct. Since we have scalar and
  // vector methods in the same file we have to define nrows for the case that
  // its not declared by the function signature.
  int nrows = 0;
  std::vector<double> rp_A;
#endif
#ifdef _FOV_
  Matrix<double> rpp_A{};
#endif
#if !defined(_NTIGHT_)
  std::vector<double> rp_T;
#endif /* !_NTIGHT_ */
#if !defined _INT_REV_
  double *Ares = nullptr;
  double *Aarg = nullptr;
  double *Aarg1 = nullptr;
  double *Aarg2 = nullptr;
#else
  Matrix<size_t> upp_A{};
  size_t *Ares = nullptr;
  size_t *Aarg = nullptr;
  size_t *Aarg1 = nullptr;
  size_t *Aarg2 = nullptr;
#endif

  /*--------------------------------------------------------------------------*/

#ifdef _ADOLC_VECTOR_
  int p = nrows;
#endif
#ifdef _INT_REV_
  int p = nrows;
#endif

  /****************************************************************************/
  /*                                          extern diff. function variables */
#if defined(_FOS_)
  double *ext_u = nullptr;
  double *ext_z = nullptr;
  double *ext_x = nullptr;
  double *ext_y = nullptr;
#define ADOLC_EXT_FCT_U ext_u
#define ADOLC_EXT_FCT_Z ext_z
#define ADOLC_EXT_FCT_POINTER fos_reverse
#define ADOLC_EXT_FCT_IARR_POINTER fos_reverse_iArr
#define ADOLC_EXT_FCT_COMPLETE                                                 \
  fos_reverse(edfct->tapeId, static_cast<int>(m), static_cast<int>(n), ext_u,  \
              ext_z, ext_x, ext_y)
#define ADOLC_EXT_FCT_IARR_COMPLETE                                            \
  fos_reverse_iArr(edfct->tapeId, iArrLength, iArr, static_cast<int>(m),       \
                   static_cast<int>(n), ext_u, ext_z, ext_x, ext_y)
#define ADOLC_EXT_FCT_V2_U edfct2->up
#define ADOLC_EXT_FCT_V2_Z edfct2->zp
#define ADOLC_EXT_FCT_V2_COMPLETE                                              \
  fos_reverse(edfct2->tapeId, iArrLength, iArr, nout, nin, outsz, edfct2->up,  \
              insz, edfct2->zp, edfct2->x, edfct2->y, edfct2->context)
#else
#ifndef _INT_REV_
  Matrix<double> ext_Uq{};
  Matrix<double> ext_Zq{};
  double *ext_x = nullptr;
  double *ext_y = nullptr;
#endif // _INT_REV_
#define ADOLC_EXT_FCT_U ext_Uq
#define ADOLC_EXT_FCT_Z ext_Zq
#define ADOLC_EXT_FCT_POINTER fov_reverse
#define ADOLC_EXT_FCT_IARR_POINTER fov_reverse_iArr
#define ADOLC_EXT_FCT_COMPLETE                                                 \
  fov_reverse(edfct->tapeId, static_cast<int>(m), static_cast<int>(n), p,      \
              ext_Uq.data(), ext_Zq.data(), ext_x, ext_y)
#define ADOLC_EXT_FCT_IARR_COMPLETE                                            \
  fov_reverse_iArr(edfct->tapeId, iArrLength, iArr, static_cast<int>(m),       \
                   static_cast<int>(n), p, ext_Uq.data(), ext_Zq.data(),       \
                   ext_x, ext_y)
#define ADOLC_EXT_FCT_V2_U edfct2->Up
#define ADOLC_EXT_FCT_V2_Z edfct2->Zp
#define ADOLC_EXT_FCT_V2_COMPLETE                                              \
  fov_reverse(edfct2->tapeId, iArrLength, iArr, nout, nin, outsz, p,           \
              edfct2->Up, insz, edfct2->Zp, edfct2->x, edfct2->y,              \
              edfct2->context)
#endif
#if !defined(_INT_REV_)
  int n, m;
  ext_diff_fct *edfct = nullptr;
  ext_diff_fct_v2 *edfct2 = nullptr;
  size_t iArrLength;
  size_t *iArr = nullptr;
  int ext_retc;
  size_t *insz = nullptr;
  size_t *outsz = nullptr;
  size_t nin, nout;
#endif
#ifdef ADOLC_AMPI_SUPPORT
  MPI_Op op;
  void *buf = nullptr;
  void *rbuf = nullptr;
  int count, rcount;
  MPI_Datatype datatype, rtype;
  int src;
  int tag;
  enum AMPI_PairedWith_E pairedWith;
  MPI_Comm comm;
  MPI_Status *status = nullptr;
  struct AMPI_Request_S request;
#endif

#if defined(ADOLC_DEBUG)
  /****************************************************************************/
  /*                                                           DEBUG MESSAGES */
  fprintf(DIAG_OUT, "Call of %s(..) with tag: %d, n: %d, m %d,\n",
          GENERATED_FILENAME, tnum, indep, depen);
#ifdef _ADOLC_VECTOR_
  fprintf(DIAG_OUT, "                    p: %d\n\n", nrows);
#endif

#endif

  /****************************************************************************/
  /*                                                                    INITs */

  /*------------------------------------------------------------------------*/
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

#if defined(_ABS_NORM_) || defined(_ABS_NORM_SIG_)
  if (!tape.tapestats(TapeInfos::NO_MIN_MAX))
    ADOLCError::fail(ADOLCError::ErrorType::NO_MINMAX, CURRENT_LOCATION,
                     ADOLCError::FailInfo{.info1 = tnum});
  else if (to_size_t(swchk) != tape.tapestats(TapeInfos::NUM_SWITCHES))
    ADOLCError::fail(
        ADOLCError::ErrorType::SWITCHES_MISMATCH, CURRENT_LOCATION,
        ADOLCError::FailInfo{.info1 = tnum,
                             .info3 = swchk,
                             .info6 = tape.tapestats(TapeInfos::NUM_SWITCHES)});
  else
    switchnum = swchk - 1;
#ifdef _ABS_NORM_REDUCED_
  keptSwitchIdx = numKeptSwitches - 1;
#endif

#endif

  /****************************************************************************/
  /*                                                  MEMORY ALLOCATION STUFF
   */

  /*--------------------------------------------------------------------------*/
#ifdef _FOS_ /* FOS */
  rp_A = std::vector<double>(tape.tapestats(TapeInfos::NUM_MAX_LIVES));
  rp_T = std::vector<double>(tape.tapestats(TapeInfos::NUM_MAX_LIVES));

#define ADJOINT_BUFFER rp_A
#define ADJOINT_BUFFER_ARG_L rp_A[arg]
#define ADJOINT_BUFFER_RES_L rp_A[res]
#define ADJOINT_BUFFER_ARG rp_A[arg]
#define ADJOINT_BUFFER_RES rp_A[res]
#define ADOLC_EXT_FCT_U_L_LOOP ext_u[loop]
#define ADOLC_EXT_FCT_Z_L_LOOP ext_z[loop]
#define ADOLC_EXT_FCT_V2_U_LOOP edfct2->up[oloop][loop]
#define ADOLC_EXT_FCT_V2_Z_LOOP edfct2->zp[oloop][loop]
#define ADOLC_EXT_FCT_COPY_ADJOINTS(dest, src) dest = src
#define ADOLC_EXT_FCT_COPY_ADJOINTS_BACK(dest, src) src = dest

  /*--------------------------------------------------------------------------*/
#else
#if defined _FOV_ /* FOV */
  rpp_A = Matrix<double>(tape.tapestats(TapeInfos::NUM_MAX_LIVES),
                         static_cast<size_t>(p));
  rp_T = std::vector<double>(tape.tapestats(TapeInfos::NUM_MAX_LIVES));
#define ADJOINT_BUFFER rpp_A
#define ADJOINT_BUFFER_ARG_L rpp_A[arg][l]
#define ADJOINT_BUFFER_RES_L rpp_A[res][l]
#define ADJOINT_BUFFER_ARG rpp_A[arg]
#define ADJOINT_BUFFER_RES rpp_A[res]
#define ADOLC_EXT_FCT_U_L_LOOP ext_Uq[l][loop]
#define ADOLC_EXT_FCT_Z_L_LOOP ext_Zq[l][loop]
#define ADOLC_EXT_FCT_V2_U_LOOP edfct2->Up[oloop][loop]
#define ADOLC_EXT_FCT_V2_Z_LOOP edfct2->Zp[oloop][loop]
#define ADOLC_EXT_FCT_COPY_ADJOINTS(dest, src) dest = src
#define ADOLC_EXT_FCT_COPY_ADJOINTS_BACK(dest, src)
#else
#if defined _INT_REV_
  upp_A = Matrix<size_t>(tape.tapestats(TapeInfos::NUM_MAX_LIVES), p);
#if defined _TIGHT_
  rp_T = std::vector<double>(tape.tapestats(TapeInfos::NUM_MAX_LIVES));
#endif
#define ADJOINT_BUFFER upp_A
#define ADJOINT_BUFFER_ARG_L upp_A[arg][l]
#define ADJOINT_BUFFER_RES_L upp_A[res][l]
#endif
#endif
#endif

  /****************************************************************************/
  /*                                                    TAYLOR INITIALIZATION */

#if !defined(_NTIGHT_)
  evalCtx.taylor_back(tape.tapestats(TapeInfos::TAY_BUFFER_SIZE), tape.tapeId(),
                      tape.tay_fileName());

  if (tape.deg_save() < 0) {
    ADOLCError::fail(ADOLCError::ErrorType::REVERSE_NO_FOWARD, CURRENT_LOCATION,
                     ADOLCError::FailInfo{.info3 = 0, .info4 = 1});
  }

  if ((tape.tay_numDeps() != to_size_t(depen)) ||
      (tape.tay_numInds() != to_size_t(indep)))
    ADOLCError::fail(ADOLCError::ErrorType::REVERSE_TAYLOR_COUNTS_MISMATCH,
                     CURRENT_LOCATION,
                     ADOLCError::FailInfo{.info1 = tape.tapeId()});

#endif /* !_NTIGHT_ */

  /****************************************************************************/
  /*                                                            REVERSE SWEEP */
  operation =
      evalCtx.loadNextReverse<OpInfo>(tape.tapestats(OpInfo::bufferSize));
  while (operation != start_of_tape) { /* Switch statement to execute the
                                          operations in Reverse */

    switch (operation) {

      /****************************************************************************/
      /*                                                                  MARKERS
       */

      /*--------------------------------------------------------------------------*/
    case end_of_op: /* end_of_op */
      evalCtx.loadBlockIntoBufferReverse<OpInfo>(
          tape.tapestats(OpInfo::bufferSize));
      operation =
          evalCtx.loadNextReverse<OpInfo>(tape.tapestats(OpInfo::bufferSize));
      /* Skip next operation, it's another end_of_op */
      break;

      /*--------------------------------------------------------------------------*/
    case end_of_int: /* end_of_int */
      evalCtx.loadBlockIntoBufferReverse<LocInfo>(
          tape.tapestats(LocInfo::bufferSize)); /* Get the next int block */
      break;

      /*--------------------------------------------------------------------------*/
    case end_of_val: /* end_of_val */
      evalCtx.loadBlockIntoBufferReverse<ValInfo>(
          tape.tapestats(ValInfo::bufferSize)); /* Get the next val block */
      break;

      /*--------------------------------------------------------------------------*/
    case start_of_tape: /* start_of_tape */
      break;
    case end_of_tape: /* end_of_tape */
      evalCtx.discard_params_r(tape.tapestats(TapeInfos::VAL_BUFFER_SIZE),
                               tape.tapestats(TapeInfos::NUM_PARAM));
      break;

      /****************************************************************************/
      /*                                                               COMPARISON
       */

      /*--------------------------------------------------------------------------*/
    case eq_zero: /* eq_zero */
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

#if !defined(_NTIGHT_)
      ret_c = 0;
#endif /* !_NTIGHT_ */
      break;

      /*--------------------------------------------------------------------------*/
    case neq_zero: /* neq_zero */
    case gt_zero:  /* gt_zero */
    case lt_zero:  /* lt_zero */
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      break;

      /*--------------------------------------------------------------------------*/
    case ge_zero: /* ge_zero */
    case le_zero: /* le_zero */
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

#if !defined(_NTIGHT_)
      if (TARG == 0)
        ret_c = 0;
#endif /* !_NTIGHT_ */
      break;

      /****************************************************************************/
      /*                                                              ASSIGNMENTS
       */

      /*--------------------------------------------------------------------------*/
    case assign_a: /* assign an adouble variable an    assign_a */
      /* adouble value. (=) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Aarg, ADJOINT_BUFFER[arg])
      ASSIGN_A(Ares, ADJOINT_BUFFER[res])

      FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
        AARG_INC |= *Ares;
        ARES_INC = 0;
#else
        AARG_INC += *Ares;
        ARES_INC = 0.0;
#endif
      }

#if !defined(_NTIGHT_)
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */
      break;

      /*--------------------------------------------------------------------------*/
    case assign_d: /* assign an adouble variable a    assign_d */
      /* double value. (=) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
#if !defined(_NTIGHT_)
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));
#endif /* !_NTIGHT_ */

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])

      FOR_0_LE_l_LT_p
#if defined(_INT_REV_)
          ARES_INC = 0;
#else
          ARES_INC = 0.0;
#endif

#if !defined(_NTIGHT_)
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */
      break;

    case assign_p: /* assign an adouble variable a    assign_d */
      /* double value. (=) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
#if !defined(_NTIGHT_)
      coval = evalCtx.paramstore[arg];
#endif /* !_NTIGHT_ */

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])

      FOR_0_LE_l_LT_p
#if defined(_INT_REV_)
          ARES_INC = 0;
#else
          ARES_INC = 0.0;
#endif

#if !defined(_NTIGHT_)
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */
      break;
      /*--------------------------------------------------------------------------*/
    case assign_d_zero: /* assign an adouble variable a    assign_d_zero */
    case assign_d_one:  /* double value (0 or 1). (=)       assign_d_one */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])

      FOR_0_LE_l_LT_p
#if defined(_INT_REV_)
          ARES_INC = 0;
#else
          ARES_INC = 0.0;
#endif

#if !defined(_NTIGHT_)
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */
      break;

      /*--------------------------------------------------------------------------*/
    case assign_ind: /* assign an adouble variable an    assign_ind */
      /* independent double value (<<=) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])

#if defined(_INT_REV_)
      // Nested reverse calls for ext_diff use the public fov_reverse layout
      // [q][n], so they must not transpose result access here.
      if (tape.nestedReverseEval()) {
        FOR_0_LE_l_LT_p RESULTS(l, indexi) += static_cast<bitword_t>(ARES_INC);
      } else {
        FOR_0_LE_l_LT_p RESULTS(l, indexi) = static_cast<bitword_t>(ARES_INC);
      }
#else
      // Nested reverse calls for ext_diff use the public fov_reverse layout
      // [q][n], so they must not transpose result access here.
      if (tape.nestedReverseEval()) {
        FOR_0_LE_l_LT_p RESULTS(l, indexi) += ARES_INC;
      } else {
        FOR_0_LE_l_LT_p RESULTS(l, indexi) = ARES_INC;
      }
#endif
#if !defined(_NTIGHT_)
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */
      indexi--;
      break;

      /*--------------------------------------------------------------------------*/
    case assign_dep: /* assign a float variable a    assign_dep */
      /* dependent adouble value. (>>=) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])

      // Nested reverse calls for ext_diff use the public fov_reverse layout
      // [q][m], so they must not transpose incoming adjoint access here.
      FOR_0_LE_l_LT_p ARES_INC = LAGRANGE(l, indexd);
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
#if !defined(_NTIGHT_)
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */
      break;

      /*--------------------------------------------------------------------------*/
    case eq_plus_a: /* Add an adouble to another    eq_plus_a */
      /* adouble. (+=) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg, ADJOINT_BUFFER[arg]);

      FOR_0_LE_l_LT_p
#if defined(_INT_REV_)
          AARG_INC |= ARES_INC;
#else
          AARG_INC += ARES_INC;
#endif

#if !defined(_NTIGHT_)
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */
      break;

      /*--------------------------------------------------------------------------*/
    case eq_min_d: /* Subtract a floating point from an    eq_min_d */
      /* adouble. (-=) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
#if !defined(_NTIGHT_)
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */
      break;

      /*--------------------------------------------------------------------------*/
    case eq_min_a: /* Subtract an adouble from another    eq_min_a */
      /* adouble. (-=) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg, ADJOINT_BUFFER[arg])

      FOR_0_LE_l_LT_p
#if defined(_INT_REV_)
          AARG_INC |= ARES_INC;
#else
          AARG_INC -= ARES_INC;
#endif

#if !defined(_NTIGHT_)
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */
      break;

      /*--------------------------------------------------------------------------*/
    case eq_mult_d: /* Multiply an adouble by a    eq_mult_d */
      /* flaoting point. (*=) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
#if !defined(_NTIGHT_)
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));
#endif /* !_NTIGHT_ */

#if !defined(_INT_REV_)
      ASSIGN_A(Ares, ADJOINT_BUFFER[res])

      FOR_0_LE_l_LT_p ARES_INC *= coval;
#endif

#if !defined(_NTIGHT_)
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */
      break;

      /*--------------------------------------------------------------------------*/
    case eq_mult_a: /* Multiply one adouble by another    eq_mult_a */
      /* (*=) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

#if !defined(_NTIGHT_)
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg, ADJOINT_BUFFER[arg])

      FOR_0_LE_l_LT_p
#if defined(_INT_REV_)
          AARG_INC |= ARES_INC;
#else
      {
        revreal aTmp = *Ares;
        ARES_INC = aTmp * TARG;
        AARG_INC += aTmp * TRES;
      }
#endif
      break;

      /*--------------------------------------------------------------------------*/
    case incr_a: /* Increment an adouble    incr_a */
    case decr_a: /* Increment an adouble    decr_a */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

#if !defined(_NTIGHT_)
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */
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

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg1, ADJOINT_BUFFER[arg1])
      ASSIGN_A(Aarg2, ADJOINT_BUFFER[arg2])

      FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
        size_t aTmp = *Ares;
        ARES_INC = 0;
        AARG1_INC |= aTmp;
        AARG2_INC |= aTmp;
#else
        revreal aTmp = *Ares;
        ARES_INC = 0.0;
        AARG1_INC += aTmp;
        AARG2_INC += aTmp;
#endif
      }

#if !defined(_NTIGHT_)
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */
      break;

      /*--------------------------------------------------------------------------*/
    case plus_d_a: /* Add an adouble and a double    plus_d_a */
      /* (+) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
#if !defined(_NTIGHT_)
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));
#endif /* !_NTIGHT_ */

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg, ADJOINT_BUFFER[arg])

      FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
        size_t aTmp = *Ares;
        ARES_INC = 0;
        AARG_INC |= aTmp;
#else
        revreal aTmp = *Ares;
        ARES_INC = 0.0;
        AARG_INC += aTmp;
#endif
      }

#if !defined(_NTIGHT_)
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */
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

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg1, ADJOINT_BUFFER[arg1])
      ASSIGN_A(Aarg2, ADJOINT_BUFFER[arg2])

      FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
        size_t aTmp = *Ares;
        ARES_INC = 0;
        AARG1_INC |= aTmp;
        AARG2_INC |= aTmp;
#else
        revreal aTmp = *Ares;
        ARES_INC = 0.0;
        AARG1_INC += aTmp;
        AARG2_INC -= aTmp;
#endif
      }

#if !defined(_NTIGHT_)
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */
      break;

      /*--------------------------------------------------------------------------*/
    case min_d_a: /* Subtract an adouble from a    min_d_a */
      /* double (-) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
#if !defined(_NTIGHT_)
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));
#endif /* !_NTIGHT_ */

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg, ADJOINT_BUFFER[arg])

      FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
        size_t aTmp = *Ares;
        ARES_INC = 0;
        AARG_INC |= aTmp;
#else
        revreal aTmp = *Ares;
        ARES_INC = 0.0;
        AARG_INC -= aTmp;
#endif
      }

#if !defined(_NTIGHT_)
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */
      break;

      /*--------------------------------------------------------------------------*/
    case mult_a_a: /* Multiply two adoubles (*)    mult_a_a */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

#if !defined(_NTIGHT_)
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg2, ADJOINT_BUFFER[arg2])
      ASSIGN_A(Aarg1, ADJOINT_BUFFER[arg1])

      FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
        size_t aTmp = *Ares;
        ARES_INC = 0;
        ;
        AARG1_INC |= aTmp;
#else
        revreal aTmp = *Ares;
        ARES_INC = 0.0;
        AARG2_INC += aTmp * TARG1;
        AARG1_INC += aTmp * TARG2;
#endif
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

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg2, ADJOINT_BUFFER[arg2])
      ASSIGN_A(Aarg1, ADJOINT_BUFFER[arg1])

#if !defined(_NTIGHT_)
      /* RECOMPUTATION */
      TRES -= TARG1 * TARG2;
#endif /* !_NTIGHT_ */

      FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
        AARG2_INC |= *Ares;
        AARG1_INC |= ARES_INC;
#else
        AARG2_INC += (*Ares) * TARG1;
        AARG1_INC += ARES_INC * TARG2;
#endif
      }
      break;

      /*--------------------------------------------------------------------------*/
      /* olvo 991122: new op_code with recomputation */
    case eq_min_prod: /* decrement a product of            eq_min_prod */
      /* two adoubles (*) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg2, ADJOINT_BUFFER[arg2])
      ASSIGN_A(Aarg1, ADJOINT_BUFFER[arg1])

#if !defined(_NTIGHT_)
      /* RECOMPUTATION */
      TRES += TARG1 * TARG2;
#endif /* !_NTIGHT_ */

      FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
        AARG2_INC |= *Ares;
        AARG1_INC |= ARES_INC;
#else
        AARG2_INC -= (*Ares) * TARG1;
        AARG1_INC -= ARES_INC * TARG2;
#endif
      }
      break;

      /*--------------------------------------------------------------------------*/
    case mult_d_a: /* Multiply an adouble by a double    mult_d_a */
      /* (*) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
#if !defined(_NTIGHT_)
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));
#endif /* !_NTIGHT_ */

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg, ADJOINT_BUFFER[arg])

      FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
        size_t aTmp = *Ares;
        ARES_INC = 0;
        AARG_INC |= aTmp;
#else
        revreal aTmp = *Ares;
        ARES_INC = 0.0;
        AARG_INC += coval * aTmp;
#endif
      }

#if !defined(_NTIGHT_)
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */
      break;

      /*--------------------------------------------------------------------------*/
    case div_a_a: /* Divide an adouble by an adouble    div_a_a */
    {
      /* (/) */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg2, ADJOINT_BUFFER[arg2])
      ASSIGN_A(Aarg1, ADJOINT_BUFFER[arg1])

      /* olvo 980922 changed order to allow x=y/x */
#if !defined(_NTIGHT_) && !defined(_INT_REV_)
      double r_0 = -TRES;
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
      double r0 = 1.0 / TARG2;
      r_0 *= r0;
#endif /* !_NTIGHT_ */

      FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
        size_t aTmp = *Ares;
        ARES_INC = 0;
        AARG1_INC |= aTmp;
        AARG2_INC |= aTmp;
#elif !defined(_NTIGHT_)
        revreal aTmp = *Ares;
        ARES_INC = 0.0;
        AARG1_INC += aTmp * r0;
        AARG2_INC += aTmp * r_0;
#endif
      }
    } break;

      /*--------------------------------------------------------------------------*/
    case div_d_a: /* Division double - adouble (/)    div_d_a */
    {
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

#if !defined(_NTIGHT_)
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));
#endif /* !_NTIGHT_ */

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg, ADJOINT_BUFFER[arg])

#if !defined(_NTIGHT_) && !defined(_INT_REV_)
      /* olvo 980922 changed order to allow x=d/x */
      double r0 = -TRES;
      if (arg == res)
        rp_T[arg] = evalCtx.loadNextReverse<TayInfo>(
            tape.tapestats(TayInfo::bufferSize));
      r0 /= TARG;
#endif /* !_NTIGHT_ */

      FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
        size_t aTmp = *Ares;
        ARES_INC = 0;
        AARG_INC |= aTmp;
#elif !defined(_NTIGHT_)
        revreal aTmp = *Ares;
        ARES_INC = 0.0;
        AARG_INC += aTmp * r0;
#endif
      }

#if !defined(_NTIGHT_)
      if (arg != res)
        rp_T[res] = evalCtx.loadNextReverse<TayInfo>(
            tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */
    } break;

      /****************************************************************************/
      /*                                                         SIGN OPERATIONS
       */

      /*--------------------------------------------------------------------------*/
    case pos_sign_a: /* pos_sign_a */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg, ADJOINT_BUFFER[arg])

      FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
        size_t aTmp = *Ares;
        ARES_INC = 0;
        AARG_INC |= aTmp;
#else
        revreal aTmp = *Ares;
        ARES_INC = 0.0;
        AARG_INC += aTmp;
#endif
      }

#if !defined(_NTIGHT_)
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */
      break;

      /*--------------------------------------------------------------------------*/
    case neg_sign_a: /* neg_sign_a */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg, ADJOINT_BUFFER[arg])

      FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
        size_t aTmp = *Ares;
        ARES_INC = 0;
        AARG_INC |= aTmp;
#else
        revreal aTmp = *Ares;
        ARES_INC = 0.0;
        AARG_INC -= aTmp;
#endif
      }

#if !defined(_NTIGHT_)
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */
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

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg, ADJOINT_BUFFER[arg])

      FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
        size_t aTmp = *Ares;
        ARES_INC = 0;
        AARG_INC |= aTmp;
#else
        revreal aTmp = *Ares;
        ARES_INC = 0.0;
        AARG_INC += aTmp * TRES;
#endif
      }

#if !defined(_NTIGHT_)
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */
      break;

      /*--------------------------------------------------------------------------*/
    case sin_op: /* sine operation    sin_op */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg1, ADJOINT_BUFFER[arg1])

      FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
        size_t aTmp = *Ares;
        ARES_INC = 0;
        AARG1_INC |= aTmp;
#else
        revreal aTmp = *Ares;
        ARES_INC = 0.0;
        AARG1_INC += aTmp * TARG2;
#endif
      }

#if !defined(_NTIGHT_)
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
      rp_T[arg2] = evalCtx.loadNextReverse<TayInfo>(
          tape.tapestats(TayInfo::bufferSize)); /* olvo 980710 covalue */
      /* NOTE: ADJOINT_BUFFER[arg2] should be 0 already */
#endif /* !_NTIGHT_ */
      break;

      /*--------------------------------------------------------------------------*/
    case cos_op: /* cosine operation    cos_op */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg1, ADJOINT_BUFFER[arg1])

      FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
        size_t aTmp = *Ares;
        ARES_INC = 0;
        AARG1_INC |= aTmp;
#else
        revreal aTmp = *Ares;
        ARES_INC = 0.0;
        AARG1_INC -= aTmp * TARG2;
#endif
      }

#if !defined(_NTIGHT_)
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
      rp_T[arg2] = evalCtx.loadNextReverse<TayInfo>(
          tape.tapestats(TayInfo::bufferSize)); /* olvo 980710 covalue */
      /* NOTE ADJOINT_BUFFER[arg2] should be 0 already */
#endif /* !_NTIGHT_ */
      break;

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

#if !defined(_NTIGHT_)
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg1, ADJOINT_BUFFER[arg1])

      FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
        size_t aTmp = *Ares;
        ARES_INC = 0;
        AARG1_INC |= aTmp;
#else
        revreal aTmp = *Ares;
        ARES_INC = 0.0;
        AARG1_INC += aTmp * TARG2;
#endif
      }
      break;

      /*--------------------------------------------------------------------------*/
    case log_op: /* log_op */
    {
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

#if !defined(_NTIGHT_)
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg, ADJOINT_BUFFER[arg])

#if !defined(_INT_REV_)
      double r0 = 1.0 / TARG;
#endif

      FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
        size_t aTmp = *Ares;
        ARES_INC = 0;
        AARG_INC |= aTmp;
#else
        revreal aTmp = *Ares;
        ARES_INC = 0.0;
        AARG_INC += aTmp * r0;
#endif
      }
    } break;

      /*--------------------------------------------------------------------------*/
    case pow_op: /* pow_op */
    {
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
#if !defined(_NTIGHT_)
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));
#endif /* !_NTIGHT_ */

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg, ADJOINT_BUFFER[arg])

#if !defined(_NTIGHT_) && !defined(_INT_REV_)
      /* olvo 980921 changed order to allow x=pow(x,n) */
      double r0 = TRES; // r0 = pow(x, n)
      if (arg == res)
        rp_T[arg] = evalCtx.loadNextReverse<TayInfo>(
            tape.tapestats(TayInfo::bufferSize));
      if (TARG == 0.0)
        r0 = 0.0;
      else
        r0 *= coval / TARG; // r0 = r0 * n / x
#endif                      /* !_NTIGHT_ */

      FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
        size_t aTmp = *Ares;
        ARES_INC = 0;
        AARG_INC |= aTmp;
#elif !defined(_NTIGHT_)
        revreal aTmp = *Ares;
        ARES_INC = 0.0;
        AARG_INC += aTmp * r0;
#endif
      }

#if !defined(_NTIGHT_)
      if (res != arg)
        rp_T[res] = evalCtx.loadNextReverse<TayInfo>(
            tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */
    } break;

      /*--------------------------------------------------------------------------*/
    case sqrt_op: /* sqrt_op */
    {
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg, ADJOINT_BUFFER[arg])

#if !defined(_NTIGHT_) && !defined(_INT_REV_)
      double r0 = 0.0;
      if (TRES != 0.0)
        r0 = 0.5 / TRES;
#endif /* !_NTIGHT_ */

      FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
        size_t aTmp = *Ares;
        ARES_INC = 0;
        AARG_INC |= aTmp;
#elif !defined(_NTIGHT_)
        revreal aTmp = *Ares;
        ARES_INC = 0.0;
        AARG_INC += aTmp * r0;
#endif
      }

#if !defined(_NTIGHT_)
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */
    } break;

      /*--------------------------------------------------------------------------*/
    case cbrt_op: /* cbrt_op */
    {
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg, ADJOINT_BUFFER[arg])

#if !defined(_NTIGHT_) && !defined(_INT_REV_)
      double r0 = 0.0;
      if (TRES != 0.0)
        r0 = 1.0 / (3.0 * TRES * TRES);
#endif /* !_NTIGHT_ */

      FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
        size_t aTmp = *Ares;
        ARES_INC = 0;
        AARG_INC |= aTmp;
#elif !defined(_NTIGHT_)
        revreal aTmp = *Ares;
        ARES_INC = 0.0;
        AARG_INC += aTmp * r0;
#endif
      }

#if !defined(_NTIGHT_)
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */
    } break;

      /*--------------------------------------------------------------------------*/
    case gen_quad: /* gen_quad */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
#if !defined(_NTIGHT_)
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));
#endif /* !_NTIGHT_ */

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg1, ADJOINT_BUFFER[arg1])

      FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
        size_t aTmp = *Ares;
        ARES_INC = 0;
        AARG1_INC |= aTmp;
#else
        revreal aTmp = *Ares;
        ARES_INC = 0.0;
        AARG1_INC += aTmp * TARG2;
#endif
      }

#if !defined(_NTIGHT_)
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */
      break;

      /*--------------------------------------------------------------------------*/
    case min_op: /* min_op */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
#if !defined(_NTIGHT_)
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */

      ASSIGN_A(Aarg1, ADJOINT_BUFFER[arg1])
      ASSIGN_A(Aarg2, ADJOINT_BUFFER[arg2])
      ASSIGN_A(Ares, ADJOINT_BUFFER[res])

#if !defined(_NTIGHT_)
      if (TARG1 > TARG2)
        FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
          size_t aTmp = *Ares;
          ARES_INC = 0;
#else
          revreal aTmp = *Ares;
          ARES_INC = 0.0;
#endif
          if ((coval != 0.0) && (aTmp != 0))
            MINDEC(ret_c, 2);
#if defined(_INT_REV_)
          AARG2_INC |= aTmp;
#else
          AARG2_INC += aTmp;
#endif
        }
      else if (TARG1 < TARG2)
        FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
          size_t aTmp = *Ares;
          ARES_INC = 0;
#else
          revreal aTmp = *Ares;
          ARES_INC = 0.0;
#endif
          if ((coval == 0.0) && (aTmp != 0))
            MINDEC(ret_c, 2);
#if defined(_INT_REV_)
          AARG1_INC |= aTmp;
#else
          AARG1_INC += aTmp;
#endif
        }
      else { /* both are equal */
        FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
          size_t aTmp = *Ares;
          ARES_INC = 0;
          AARG2_INC |= aTmp;
          AARG1_INC |= aTmp;
#else
          revreal aTmp = *Ares / 2.0;
          fprintf(DIAG_OUT, "ADOL-C warning: fmin/fmax used with equal "
                            "arguments, adjoints might be incorrect.\n");
          ARES_INC = 0.0;
          AARG2_INC += aTmp;
          AARG1_INC += aTmp;
#endif
        }
        if (arg1 != arg2)
          MINDEC(ret_c, 1);
      }
#else
      FOR_0_LE_l_LT_p {
        size_t aTmp = *Ares;
        ARES_INC = 0;
        AARG1_INC |= aTmp;
        AARG2_INC |= aTmp;
      }
#endif /* !_NTIGHT_ */
      break;

      /*--------------------------------------------------------------------------*/
    case abs_val: /* abs_val */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
#if !defined(_NTIGHT_)
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg, ADJOINT_BUFFER[arg])

#if defined(_ABS_NORM_REDUCED_)
#ifdef _FOS_
      if (isKeptSwitch[switchnum]) {
        resultsSwitch[keptSwitchIdx] = *Ares;
        *Ares = 0.0;

        *Aarg += lagrangeSwitch[keptSwitchIdx];
      } else {
        revreal aTmp = *Ares;
        *Ares = 0.0;
        if (TARG > 0.0) {
          *Aarg += aTmp;
        } else {
          *Aarg -= aTmp;
        }
      }
#elif defined(_FOV_)
      if (isKeptSwitch[switchnum]) {
        for (int row = 0; row < nrows; row++) {
          resultsSwitch[row][keptSwitchIdx] = Ares[row];
          Ares[row] = 0.0;
        }
        for (int row = 0; row < nrows; row++) {
          Aarg[row] += lagrangeSwitch[row][keptSwitchIdx];
        }
      } else {
        for (int row = 0; row < nrows; row++) {
          revreal aTmp = Ares[row];
          Ares[row] = 0.0;
          if (TARG > 0.0) {
            Aarg[row] += aTmp;
          } else {
            Aarg[row] -= aTmp;
          }
        }
      }
#endif // _FOS_
      if (isKeptSwitch[switchnum]) {
        keptSwitchIdx--;
      }
      switchnum--;
#elif defined(_ABS_NORM_)
#ifdef _FOS_
      // The current adjoint of |z_i| contributes to the column corresponding
      // to |z_i| in the extended Jacobian
      resultsSwitch[switchnum] = *Ares;
      *Ares = 0.0;
      // The weight for z_i seeds the reverse sweep at its defining
      // switching variable, which could already hold accumulated values.
      *Aarg += lagrangeSwitch[switchnum];
#elif defined(_FOV_)
      // The current adjoint of |z_i| contributes to the column corresponding
      // to |z_i| in the extended Jacobian

      for (int row = 0; row < nrows; row++) {
        resultsSwitch[row][switchnum] = Ares[row];
        Ares[row] = 0.0;
      }

      // The weight for z_i seeds the reverse sweep at its defining
      // switching variable, which could already hold accumulated values.
      for (int row = 0; row < nrows; row++) {
        Aarg[row] += lagrangeSwitch[row][switchnum];
      }
#endif // _FOS_
      switchnum--;

#elif defined(_ABS_NORM_SIG_)
      ARES_INC = 0.0;
      AARG_INC += siggrad[switchnum] * (*Ares);
      switchnum--;
#else
#if !defined(_NTIGHT_)
      if (TARG < 0.0)
        FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
          size_t aTmp = *Ares;
          ARES_INC = 0;
#else
          revreal aTmp = *Ares;
          ARES_INC = 0.0;
#endif // _INT_REV_
          if ((coval != 0.0) && (aTmp != 0))
            MINDEC(ret_c, 2);
#if defined(_INT_REV_)
          AARG_INC |= aTmp;
#else
          AARG_INC -= aTmp;
#endif // _INT_REV_
        }
      else if (TARG > 0.0)
        FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
          size_t aTmp = *Ares;
          ARES_INC = 0;
#else
          revreal aTmp = *Ares;
          ARES_INC = 0.0;
#endif // _INT_REV_
          if ((coval == 0.0) && (aTmp != 0))
            MINDEC(ret_c, 2);
#if defined(_INT_REV_)
          AARG_INC |= aTmp;
#else
          AARG_INC += aTmp;
#endif // _INT_REV_
        }
      else
        FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
          size_t aTmp = *Ares;
          ARES_INC = 0;
#else
          revreal aTmp = *Ares;
          ARES_INC = 0.0;
#endif // _INT_REV_
          if (aTmp != 0)
            MINDEC(ret_c, 1);
        }
#else
      FOR_0_LE_l_LT_p {
        size_t aTmp = *Ares;
        ARES_INC = 0;
        AARG_INC |= aTmp;
      }
#endif // !_NTIGHT_
#endif // _ABS_NORM
      break;

      /*--------------------------------------------------------------------------*/
    case ceil_op: /* ceil_op */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
#if !defined(_NTIGHT_)
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])

#if !defined(_NTIGHT_)
      coval = (coval != ceil(TARG));
#endif /* !_NTIGHT_ */

      FOR_0_LE_l_LT_p {
#if !defined(_NTIGHT_)
        if ((coval != 0.0) && (*Ares != 0))
          MINDEC(ret_c, 2);
#endif /* !_NTIGHT_ */
#if defined(_INT_REV_)
        ARES_INC = 0;
#else
        ARES_INC = 0.0;
#endif
      }
      break;

      /*--------------------------------------------------------------------------*/
    case floor_op: /* floor_op */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
#if !defined(_NTIGHT_)
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg, ADJOINT_BUFFER[arg])

#if !defined(_NTIGHT_)
      coval = (coval != floor(TARG1));
#endif /* !_NTIGHT_ */

      FOR_0_LE_l_LT_p {
#if !defined(_NTIGHT_)
        if ((coval != 0.0) && (*Ares != 0))
          MINDEC(ret_c, 2);
#endif /* !_NTIGHT_ */
#if defined(_INT_REV_)
        ARES_INC = 0;
#else
        ARES_INC = 0.0;
#endif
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
#if !defined(_NTIGHT_)
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */

      ASSIGN_A(Aarg1, ADJOINT_BUFFER[arg1])
      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg2, ADJOINT_BUFFER[arg2])

#if !defined(_NTIGHT_)
      /* olvo 980924 changed code a little bit */
      if (TARG > 0.0) {
        if (res != arg1)
          FOR_0_LE_l_LT_p {
            if ((coval <= 0.0) && (*Ares != 0))
              MINDEC(ret_c, 2);
#if defined(_INT_REV_)
            AARG1_INC |= *Ares;
            ARES_INC = 0;
#else
            AARG1_INC += *Ares;
            ARES_INC = 0.0;
#endif
          }
        else
          FOR_0_LE_l_LT_p if ((coval <= 0.0) && (ARES_INC != 0))
              MINDEC(ret_c, 2);
      } else {
        if (res != arg2)
          FOR_0_LE_l_LT_p {
            if ((coval <= 0.0) && (*Ares != 0))
              MINDEC(ret_c, 2);
#if defined(_INT_REV_)
            AARG2_INC |= *Ares;
            ARES_INC = 0;
#else
            AARG2_INC += *Ares;
            ARES_INC = 0.0;
#endif
          }
        else
          FOR_0_LE_l_LT_p if ((coval <= 0.0) && (ARES_INC != 0))
              MINDEC(ret_c, 2);
      }
#else
      if (res != arg1) {
        FOR_0_LE_l_LT_p AARG1_INC |= ARES_INC;
        ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      }
      if (res != arg2) {
        FOR_0_LE_l_LT_p AARG2_INC |= ARES_INC;
        ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      }
      if ((res != arg1) && (res != arg2))
        FOR_0_LE_l_LT_p ARES_INC = 0;
#endif /* !_NTIGHT_ */
      break;

    case cond_eq_assign: /* cond_assign */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
#if !defined(_NTIGHT_)
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */

      ASSIGN_A(Aarg1, ADJOINT_BUFFER[arg1])
      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg2, ADJOINT_BUFFER[arg2])

#if !defined(_NTIGHT_)
      /* olvo 980924 changed code a little bit */
      if (TARG >= 0.0) {
        if (res != arg1)
          FOR_0_LE_l_LT_p {
            if ((coval < 0.0) && (*Ares != 0))
              MINDEC(ret_c, 2);
#if defined(_INT_REV_)
            AARG1_INC |= *Ares;
            ARES_INC = 0;
#else
            AARG1_INC += *Ares;
            ARES_INC = 0.0;
#endif
          }
        else
          FOR_0_LE_l_LT_p if ((coval < 0.0) && (ARES_INC != 0))
              MINDEC(ret_c, 2);
      } else {
        if (res != arg2)
          FOR_0_LE_l_LT_p {
            if ((coval < 0.0) && (*Ares != 0))
              MINDEC(ret_c, 2);
#if defined(_INT_REV_)
            AARG2_INC |= *Ares;
            ARES_INC = 0;
#else
            AARG2_INC += *Ares;
            ARES_INC = 0.0;
#endif
          }
        else
          FOR_0_LE_l_LT_p if ((coval < 0.0) && (ARES_INC != 0))
              MINDEC(ret_c, 2);
      }
#else
      if (res != arg1) {
        FOR_0_LE_l_LT_p AARG1_INC |= ARES_INC;
        ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      }
      if (res != arg2) {
        FOR_0_LE_l_LT_p AARG2_INC |= ARES_INC;
        ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      }
      if ((res != arg1) && (res != arg2))
        FOR_0_LE_l_LT_p ARES_INC = 0;
#endif /* !_NTIGHT_ */
      break;

      /*--------------------------------------------------------------------------*/
    case cond_assign_s: /* cond_assign_s */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
#if !defined(_NTIGHT_)
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */

      ASSIGN_A(Aarg1, ADJOINT_BUFFER[arg1])
      ASSIGN_A(Ares, ADJOINT_BUFFER[res])

#if !defined(_NTIGHT_)
      /* olvo 980924 changed code a little bit */
      if (TARG > 0.0) {
        if (res != arg1)
          FOR_0_LE_l_LT_p {
            if ((coval <= 0.0) && (*Ares != 0))
              MINDEC(ret_c, 2);
#if defined(_INT_REV_)
            AARG1_INC |= *Ares;
            ARES_INC = 0;
#else
            AARG1_INC += *Ares;
            ARES_INC = 0.0;
#endif
          }
        else
          FOR_0_LE_l_LT_p if ((coval <= 0.0) && (ARES_INC != 0))
              MINDEC(ret_c, 2);
      } else if (TARG == 0.0) /* we are at the tie */
        FOR_0_LE_l_LT_p if (ARES_INC != 0) MINDEC(ret_c, 0);
#else
      if (res != arg1)
        FOR_0_LE_l_LT_p {
          AARG1 |= *Ares;
          ARES_INC = 0;
        }
#endif /* !_NTIGHT_ */
      break;

    case cond_eq_assign_s: /* cond_eq_assign_s */
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
#if !defined(_NTIGHT_)
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */

      ASSIGN_A(Aarg1, ADJOINT_BUFFER[arg1])
      ASSIGN_A(Ares, ADJOINT_BUFFER[res])

#if !defined(_NTIGHT_)
      /* olvo 980924 changed code a little bit */
      if (TARG >= 0.0) {
        if (res != arg1)
          FOR_0_LE_l_LT_p {
            if ((coval < 0.0) && (*Ares != 0))
              MINDEC(ret_c, 2);
#if defined(_INT_REV_)
            AARG1_INC |= *Ares;
            ARES_INC = 0;
#else
            AARG1_INC += *Ares;
            ARES_INC = 0.0;
#endif
          }
        else
          FOR_0_LE_l_LT_p if ((coval < 0.0) && (ARES_INC != 0))
              MINDEC(ret_c, 2);
      }
#else
      if (res != arg1)
        FOR_0_LE_l_LT_p {
          AARG1 |= *Ares;
          ARES_INC = 0;
        }
#endif /* !_NTIGHT_ */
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
#if !defined(_NTIGHT_)
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));
#endif
      ASSIGN_A(Ares, ADJOINT_BUFFER[res])

      FOR_0_LE_l_LT_p
#if defined(_INT_REV_)
          ARES_INC = 0;
#else
          ARES_INC = 0.0;
#endif

#if !defined(_NTIGHT_)
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */

      break;
#endif
      /*--------------------------------------------------------------------------*/
    case subscript: {
#if !defined(_NTIGHT_)
      double val =
#endif
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
#if !defined(_NTIGHT_)
      size_t idx, numval = (size_t)trunc(fabs(val));
      locint vectorloc;
      vectorloc =
#endif
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
#if !defined(_NTIGHT_)
      idx = (size_t)trunc(fabs(TARG));
      if (idx >= numval)
        fprintf(DIAG_OUT,
                "ADOL-C warning: index out of bounds while subscripting n=%zu, "
                "idx=%zu\n",
                numval, idx);
      arg1 = vectorloc + idx;
      ASSIGN_A(Aarg1, ADJOINT_BUFFER[arg1])
      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
        AARG1_INC |= *Ares;
        ARES_INC = 0;
#else
        AARG1_INC += *Ares;
        *Ares = 0.0;
#endif
      }
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#else
      ADOLCError::fail(ADOLCError::ErrorType::ACTIVE_SUBSCRIPTING,
                       CURRENT_LOCATION);
#endif /* !_NTIGHT_ */
    } break;

    case subscript_ref: {
#if !defined(_NTIGHT_)
      double val =
#endif
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
#if !defined(_NTIGHT_)
      size_t idx, numval = (size_t)trunc(fabs(val));
      locint vectorloc;
      vectorloc =
#endif
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
#if !defined(_NTIGHT_)
      idx = (size_t)trunc(fabs(TARG));
      if (idx >= numval)
        fprintf(DIAG_OUT,
                "ADOL-C warning: index out of bounds while subscripting (ref) "
                "n=%zu, idx=%zu\n",
                numval, idx);
      arg1 = (size_t)trunc(fabs(TRES));
      /*
       * This is actually NOP
       * basically all we need is that arg1 == vectorloc+idx
       * so doing a check here is probably good
       */
      if (arg1 != vectorloc + idx)
        ADOLCError::fail(
            ADOLCError::ErrorType::ADUBREF_SAFE_MODE, CURRENT_LOCATION,
            ADOLCError::FailInfo{.info5 = vectorloc + idx, .info6 = arg1});
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#else
      ADOLCError::fail(ADOLCError::ErrorType::ACTIVE_SUBSCRIPTING,
                       CURRENT_LOCATION);
#endif /* !_NTIGHT_ */
    } break;

    case ref_copyout:
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
#if !defined(_NTIGHT_)
      arg = (size_t)trunc(fabs(TARG1));
      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg, ADJOINT_BUFFER[arg])

      FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
        AARG_INC |= *Ares;
        ARES_INC = 0;
#else
        AARG_INC += *Ares;
        ARES_INC = 0.0;
#endif
      }
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#else
      ADOLCError::fail(ADOLCError::ErrorType::ADUBREF_VE_REF, CURRENT_LOCATION);
#endif
      break;

    case ref_incr_a: /* Increment an adouble    incr_a */
    case ref_decr_a: /* Increment an adouble    decr_a */
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

#if !defined(_NTIGHT_)
      res = (size_t)trunc(fabs(TARG1));
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#else
      ADOLCError::fail(ADOLCError::ErrorType::ADUBREF_VE_REF, CURRENT_LOCATION);
#endif /* !_NTIGHT_ */
      break;

    case ref_assign_d: /* assign an adouble variable a    assign_d */
      /* double value. (=) */
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
#if !defined(_NTIGHT_)
      res = (size_t)trunc(fabs(TARG1));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])

      FOR_0_LE_l_LT_p
#if defined(_INT_REV_)
          ARES_INC = 0;
#else
          ARES_INC = 0.0;
#endif

      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#else
      ADOLCError::fail(ADOLCError::ErrorType::ADUBREF_VE_REF, CURRENT_LOCATION);
#endif /* !_NTIGHT_ */
      break;

    case ref_assign_d_zero: /* assign an adouble variable a    assign_d_zero */
    case ref_assign_d_one:  /* double value (0 or 1). (=)       assign_d_one */
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

#if !defined(_NTIGHT_)
      res = (size_t)trunc(fabs(TARG1));

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])

      FOR_0_LE_l_LT_p
#if defined(_INT_REV_)
          ARES_INC = 0;
#else
          ARES_INC = 0.0;
#endif
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#else
      ADOLCError::fail(ADOLCError::ErrorType::ADUBREF_VE_REF, CURRENT_LOCATION);
#endif /* !_NTIGHT_ */
      break;

    case ref_assign_a: /* assign an adouble variable an    assign_a */
      /* adouble value. (=) */
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

#if !defined(_NTIGHT_)
      res = (size_t)trunc(fabs(TARG1));

      ASSIGN_A(Aarg, ADJOINT_BUFFER[arg])
      ASSIGN_A(Ares, ADJOINT_BUFFER[res])

      FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
        AARG_INC |= *Ares;
        ARES_INC = 0;
#else
        AARG_INC += *Ares;
        ARES_INC = 0.0;
#endif
      }

      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#else
      ADOLCError::fail(ADOLCError::ErrorType::ADUBREF_VE_REF, CURRENT_LOCATION);
#endif /* !_NTIGHT_ */
      break;

    case ref_assign_ind: /* assign an adouble variable an    assign_ind */
      /* independent double value (<<=) */
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

#if !defined(_NTIGHT_)
      res = (size_t)trunc(fabs(TARG1));

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
#if defined(_INT_REV_)
      FOR_0_LE_l_LT_p RESULTS(l, indexi) = static_cast<bitword_t>(ARES_INC);
#else
      FOR_0_LE_l_LT_p RESULTS(l, indexi) = ARES_INC;
#endif

      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#else
      ADOLCError::fail(ADOLCError::ErrorType::ADUBREF_VE_REF, CURRENT_LOCATION);
#endif /* !_NTIGHT_ */
      indexi--;
      break;

    case ref_eq_plus_d: /* Add a floating point to an    eq_plus_d */
      /* adouble. (+=) */
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
#if !defined(_NTIGHT_)
      res = (size_t)trunc(fabs(TARG1));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#else
      ADOLCError::fail(ADOLCError::ErrorType::ADUBREF_VE_REF, CURRENT_LOCATION);
#endif /* !_NTIGHT_ */
      break;

    case ref_eq_plus_a: /* Add an adouble to another    eq_plus_a */
      /* adouble. (+=) */
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

#if !defined(_NTIGHT_)
      res = (size_t)trunc(fabs(TARG1));

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg, ADJOINT_BUFFER[arg]);

      FOR_0_LE_l_LT_p
#if defined(_INT_REV_)
          AARG_INC |= ARES_INC;
#else
          AARG_INC += ARES_INC;
#endif

      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#else
      ADOLCError::fail(ADOLCError::ErrorType::ADUBREF_VE_REF, CURRENT_LOCATION);
#endif /* !_NTIGHT_ */
      break;

    case ref_eq_min_d: /* Subtract a floating point from an    eq_min_d */
      /* adouble. (-=) */
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
#if !defined(_NTIGHT_)
      res = (size_t)trunc(fabs(TARG1));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#else
      ADOLCError::fail(ADOLCError::ErrorType::ADUBREF_VE_REF, CURRENT_LOCATION);
#endif /* !_NTIGHT_ */
      break;

    case ref_eq_min_a: /* Subtract an adouble from another    eq_min_a */
      /* adouble. (-=) */
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

#if !defined(_NTIGHT_)
      res = (size_t)trunc(fabs(TARG1));
      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg, ADJOINT_BUFFER[arg])

      FOR_0_LE_l_LT_p
#if defined(_INT_REV_)
          AARG_INC |= ARES_INC;
#else
          AARG_INC -= ARES_INC;
#endif

      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#else
      ADOLCError::fail(ADOLCError::ErrorType::ADUBREF_VE_REF, CURRENT_LOCATION);
#endif /* !_NTIGHT_ */
      break;

    case ref_eq_mult_d: /* Multiply an adouble by a    eq_mult_d */
      /* flaoting point. (*=) */
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
#if !defined(_NTIGHT_)
      res = (size_t)trunc(fabs(TARG1));
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));

#if !defined(_INT_REV_)
      ASSIGN_A(Ares, ADJOINT_BUFFER[res])

      FOR_0_LE_l_LT_p ARES_INC *= coval;
#endif

      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#else
      ADOLCError::fail(ADOLCError::ErrorType::ADUBREF_VE_REF, CURRENT_LOCATION);
#endif /* !_NTIGHT_ */
      break;

    case ref_eq_mult_a: /* Multiply one adouble by another    eq_mult_a */
      /* (*=) */
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

#if !defined(_NTIGHT_)
      res = (size_t)trunc(fabs(TARG1));
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));

      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg, ADJOINT_BUFFER[arg])

      FOR_0_LE_l_LT_p
#if defined(_INT_REV_)
          AARG_INC |= ARES_INC;
#else
      {
        revreal aTmp = *Ares;
        ARES_INC = aTmp * TARG;
        AARG_INC += aTmp * TRES;
      }
#endif
#else
      ADOLCError::fail(ADOLCError::ErrorType::ADUBREF_VE_REF, CURRENT_LOCATION);
#endif /* !_NTIGHT_ */
      break;

    case vec_copy:
      res =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      size =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      for (locint qq = 0; qq < size; qq++) {

        ASSIGN_A(Aarg, ADJOINT_BUFFER[arg + qq])
        ASSIGN_A(Ares, ADJOINT_BUFFER[res + qq])

        FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
          AARG_INC |= *Ares;
          ARES_INC = 0;
#else
          AARG_INC += *Ares;
          ARES_INC = 0.0;
#endif
        }

#if !defined(_NTIGHT_)
        rp_T[res + qq] = evalCtx.loadNextReverse<TayInfo>(
            tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */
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
        ASSIGN_A(Ares, ADJOINT_BUFFER[res])
        ASSIGN_A(Aarg2, ADJOINT_BUFFER[arg2])
        ASSIGN_A(Aarg1, ADJOINT_BUFFER[arg1])
        FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
          AARG2_INC |= *Ares;
          AARG1_INC |= ARES_INC;
#else
          AARG2_INC += (*Ares) * TARG1;
          AARG1_INC += ARES_INC * TARG2;
#endif
        }
        arg2++;
        arg1++;
      }
#if !defined(_NTIGHT_)
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */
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
        ASSIGN_A(Ares, ADJOINT_BUFFER[res])
        ASSIGN_A(Aarg, ADJOINT_BUFFER[arg])
        ASSIGN_A(Aarg2, ADJOINT_BUFFER[arg2])
        ASSIGN_A(Aarg1, ADJOINT_BUFFER[arg1])
        FOR_0_LE_l_LT_p {
#if defined(_INT_REV_)
          AARG_INC |= *Ares;
          AARG2_INC |= *Ares;
          AARG1_INC |= ARES_INC;
#else
          AARG2_INC += *Ares;
          AARG1_INC += (*Ares) * TARG;
          AARG_INC += ARES_INC * TARG1;
#endif
        }
#if !defined(_NTIGHT_)
        rp_T[res] = evalCtx.loadNextReverse<TayInfo>(
            tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */
        arg2++;
        arg1++;
        res++;
      }
      break;

    case ref_cond_assign: /* cond_assign */
    {
#if !defined(_NTIGHT_)
      locint ref =
#endif
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
#if !defined(_NTIGHT_)
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));
      res = (size_t)trunc(fabs(rp_T[ref]));

      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));

      ASSIGN_A(Aarg1, ADJOINT_BUFFER[arg1])
      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg2, ADJOINT_BUFFER[arg2])

      /* olvo 980924 changed code a little bit */
      if (TARG > 0.0) {
        if (res != arg1)
          FOR_0_LE_l_LT_p {
            if ((coval <= 0.0) && (*Ares != 0))
              MINDEC(ret_c, 2);
#if defined(_INT_REV_)
            AARG1_INC |= *Ares;
            ARES_INC = 0;
#else
            AARG1_INC += *Ares;
            ARES_INC = 0.0;
#endif
          }
        else
          FOR_0_LE_l_LT_p if ((coval <= 0.0) && (ARES_INC != 0))
              MINDEC(ret_c, 2);
      } else {
        if (res != arg2)
          FOR_0_LE_l_LT_p {
            if ((coval <= 0.0) && (*Ares != 0))
              MINDEC(ret_c, 2);
#if defined(_INT_REV_)
            AARG2_INC |= *Ares;
            ARES_INC = 0;
#else
            AARG2_INC += *Ares;
            ARES_INC = 0.0;
#endif
          }
        else
          FOR_0_LE_l_LT_p if ((coval <= 0.0) && (ARES_INC != 0))
              MINDEC(ret_c, 2);
      }
#else
      ADOLCError::fail(ADOLCError::ErrorType::ADUBREF_VE_REF, CURRENT_LOCATION);
#endif /* !_NTIGHT_ */
    } break;

    case ref_cond_eq_assign: /* cond_eq_assign */
    {
#if !defined(_NTIGHT_)
      locint ref =
#endif
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
#if !defined(_NTIGHT_)
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));
      res = (size_t)trunc(fabs(rp_T[ref]));

      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));

      ASSIGN_A(Aarg1, ADJOINT_BUFFER[arg1])
      ASSIGN_A(Ares, ADJOINT_BUFFER[res])
      ASSIGN_A(Aarg2, ADJOINT_BUFFER[arg2])

      /* olvo 980924 changed code a little bit */
      if (TARG >= 0.0) {
        if (res != arg1)
          FOR_0_LE_l_LT_p {
            if ((coval < 0.0) && (*Ares != 0))
              MINDEC(ret_c, 2);
#if defined(_INT_REV_)
            AARG1_INC |= *Ares;
            ARES_INC = 0;
#else
            AARG1_INC += *Ares;
            ARES_INC = 0.0;
#endif
          }
        else
          FOR_0_LE_l_LT_p if ((coval < 0.0) && (ARES_INC != 0))
              MINDEC(ret_c, 2);
      } else {
        if (res != arg2)
          FOR_0_LE_l_LT_p {
            if ((coval < 0.0) && (*Ares != 0))
              MINDEC(ret_c, 2);
#if defined(_INT_REV_)
            AARG2_INC |= *Ares;
            ARES_INC = 0;
#else
            AARG2_INC += *Ares;
            ARES_INC = 0.0;
#endif
          }
        else
          FOR_0_LE_l_LT_p if ((coval < 0.0) && (ARES_INC != 0))
              MINDEC(ret_c, 2);
      }
#else
      ADOLCError::fail(ADOLCError::ErrorType::ADUBREF_VE_REF, CURRENT_LOCATION);
#endif /* !_NTIGHT_ */
    } break;

    case ref_cond_assign_s: /* cond_assign_s */
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
#if !defined(_NTIGHT_)
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));
      res = (size_t)trunc(fabs(TARG2));
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));

      ASSIGN_A(Aarg1, ADJOINT_BUFFER[arg1])
      ASSIGN_A(Ares, ADJOINT_BUFFER[res])

      /* olvo 980924 changed code a little bit */
      if (TARG > 0.0) {
        if (res != arg1)
          FOR_0_LE_l_LT_p {
            if ((coval <= 0.0) && (*Ares != 0))
              MINDEC(ret_c, 2);
#if defined(_INT_REV_)
            AARG1_INC |= *Ares;
            ARES_INC = 0;
#else
            AARG1_INC += *Ares;
            ARES_INC = 0.0;
#endif
          }
        else
          FOR_0_LE_l_LT_p if ((coval <= 0.0) && (ARES_INC != 0))
              MINDEC(ret_c, 2);
      } else if (TARG == 0.0) /* we are at the tie */
        FOR_0_LE_l_LT_p if (ARES_INC != 0) MINDEC(ret_c, 0);
#else
      ADOLCError::fail(ADOLCError::ErrorType::ADUBREF_VE_REF, CURRENT_LOCATION);
#endif /* !_NTIGHT_ */
      break;

    case ref_cond_eq_assign_s: /* cond_eq_assign_s */
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
#if !defined(_NTIGHT_)
      coval =
          evalCtx.loadNextReverse<ValInfo>(tape.tapestats(ValInfo::bufferSize));
      res = (size_t)trunc(fabs(TARG2));
      rp_T[res] =
          evalCtx.loadNextReverse<TayInfo>(tape.tapestats(TayInfo::bufferSize));

      ASSIGN_A(Aarg1, ADJOINT_BUFFER[arg1])
      ASSIGN_A(Ares, ADJOINT_BUFFER[res])

      /* olvo 980924 changed code a little bit */
      if (TARG >= 0.0) {
        if (res != arg1)
          FOR_0_LE_l_LT_p {
            if ((coval < 0.0) && (*Ares != 0))
              MINDEC(ret_c, 2);
#if defined(_INT_REV_)
            AARG1_INC |= *Ares;
            ARES_INC = 0;
#else
            AARG1_INC += *Ares;
            ARES_INC = 0.0;
#endif
          }
        else
          FOR_0_LE_l_LT_p if ((coval < 0.0) && (ARES_INC != 0))
              MINDEC(ret_c, 2);
      }
#else
      ADOLCError::fail(ADOLCError::ErrorType::ADUBREF_VE_REF, CURRENT_LOCATION);
#endif /* !_NTIGHT_ */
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
#if !defined(_NTIGHT_)
      evalCtx.get_val_v_r(size);
#endif /* !_NTIGHT_ */

      res += size;
      for (size_t ls = size; ls > 0; ls--) {
        res--;

        ASSIGN_A(Ares, ADJOINT_BUFFER[res])

        FOR_0_LE_l_LT_p ARES_INC = 0;
      }
      break;

      /*--------------------------------------------------------------------------*/
    case death_not: /* death_not */
      arg2 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      arg1 =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));

      for (size_t j = arg1; j <= arg2; j++) {
        ASSIGN_A(Aarg1, ADJOINT_BUFFER[j])
        FOR_0_LE_l_LT_p AARG1_INC = 0;
      }

#if !defined(_NTIGHT_)
      for (size_t j = arg1; j <= arg2; j++)
        rp_T[j] = evalCtx.loadNextReverse<TayInfo>(
            tape.tapestats(TayInfo::bufferSize));
#endif /* !_NTIGHT_ */
      break;

#if !defined(_INT_REV_)
      /*--------------------------------------------------------------------------*/
    case ext_diff: { /* extern differntiated function */
      m = static_cast<int>(evalCtx.loadNextReverse<LocInfo>(
          tape.tapestats(LocInfo::bufferSize)));
      n = static_cast<int>(evalCtx.loadNextReverse<LocInfo>(
          tape.tapestats(LocInfo::bufferSize)));
      tape.ext_diff_fct_index(evalCtx.loadNextReverse<LocInfo>(
          tape.tapestats(LocInfo::bufferSize)));
      edfct = get_ext_diff_fct(tape.tapeId(), tape.ext_diff_fct_index());
      edfct->q = nrows;

      if (edfct->ADOLC_EXT_FCT_POINTER == NULL)
        ADOLCError::fail(ADOLCError::ErrorType::EXT_DIFF_NULLPOINTER_FUNCTION,
                         CURRENT_LOCATION);
#ifdef _FOS_
      // Checkpointing can use the same memory for input and output.
      // Keep z in a temp so clearing u does not wipe it.
      std::vector<double> ext_z_buffer(to_size_t(n));
      ext_u = rp_A.data() + edfct->firstDepLocation;
      std::copy(rp_A.data() + edfct->firstIndLocation,
                rp_A.data() + edfct->firstIndLocation + n,
                ext_z_buffer.begin());
      ext_z = ext_z_buffer.data();
#elif defined _FOV_
      ext_Uq = Matrix<double>(edfct->q, m);
      ext_Zq = Matrix<double>(edfct->q, n);
#endif
      ext_x = rp_T.data() + edfct->firstIndLocation;
      ext_y = rp_T.data() + edfct->firstDepLocation;
      arg = edfct->firstDepLocation;
#if defined _FOV_
      for (int loop = 0; loop < m; ++loop, ++arg) {
        for (int l = 0; l < edfct->q; l++) {
          ext_Uq[l][loop] = rpp_A[arg][l];
        }
      }
#endif

      arg = edfct->firstIndLocation;
#if defined _FOV_
      for (int loop = 0; loop < n; ++loop, ++arg) {
        for (int l = 0; l < edfct->q; l++) {
          ext_Zq[l][loop] = rpp_A[arg][l];
        }
      }
#endif
      ext_retc = edfct->ADOLC_EXT_FCT_COMPLETE;
      MINDEC(ret_c, ext_retc);

      // Set u to zero
      res = edfct->firstDepLocation;
      for (int loop = 0; loop < m; ++loop) {
        FOR_0_LE_l_LT_p { ADJOINT_BUFFER_RES_L = 0.; }
        ++res;
      }
      res = edfct->firstIndLocation;
#ifdef _FOS_
      std::copy(ext_z_buffer.begin(), ext_z_buffer.end(), rp_A.data() + res);
#endif
#if defined _FOV_
      for (int loop = 0; loop < n; ++loop, ++res) {
        for (int l = 0; l < edfct->q; l++) {
          rpp_A[res][l] = ext_Zq[l][loop];
        }
      }
#endif
      if (edfct->dp_y_priorRequired) {
        arg = edfct->firstDepLocation + m - 1;
        for (int loop = 0; loop < m; ++loop, --arg) {
          rp_T[arg] = evalCtx.loadNextReverse<TayInfo>(
              tape.tapestats(TayInfo::bufferSize));
        }
      }
      if (edfct->dp_x_changes) {
        arg = edfct->firstIndLocation + n - 1;
        for (int loop = 0; loop < n; ++loop, --arg) {
          rp_T[arg] = evalCtx.loadNextReverse<TayInfo>(
              tape.tapestats(TayInfo::bufferSize));
        }
      }
      break;
    }
    case ext_diff_iArr: /* extern differntiated function */
      m = static_cast<int>(evalCtx.loadNextReverse<LocInfo>(
          tape.tapestats(LocInfo::bufferSize)));
      n = static_cast<int>(evalCtx.loadNextReverse<LocInfo>(
          tape.tapestats(LocInfo::bufferSize)));
      tape.ext_diff_fct_index(evalCtx.loadNextReverse<LocInfo>(
          tape.tapestats(LocInfo::bufferSize)));
      iArrLength =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      iArr = new size_t[iArrLength];
      for (size_t loop = iArrLength; loop > 0; --loop)
        iArr[loop - 1] = evalCtx.loadNextReverse<LocInfo>(
            tape.tapestats(LocInfo::bufferSize));
      evalCtx.loadNextReverse<LocInfo>(
          tape.tapestats(LocInfo::bufferSize)); /* get it again */
      edfct = get_ext_diff_fct(tape.tapeId(), tape.ext_diff_fct_index());
      edfct->q = nrows;

      if (edfct->ADOLC_EXT_FCT_IARR_POINTER == NULL)
        ADOLCError::fail(ADOLCError::ErrorType::EXT_DIFF_NULLPOINTER_FUNCTION,
                         CURRENT_LOCATION);
#ifdef _FOS_
      ext_u = rp_A.data() + edfct->firstDepLocation;
      ext_z = rp_A.data() + edfct->firstIndLocation;
#elif defined _FOV_
      ext_Uq = Matrix<double>(edfct->q, m);
      ext_Zq = Matrix<double>(edfct->q, n);
#endif
      ext_x = rp_T.data() + edfct->firstIndLocation;
      ext_y = rp_T.data() + edfct->firstDepLocation;
      arg = edfct->firstDepLocation;
#if defined _FOV_
      for (int loop = 0; loop < m; ++loop, ++arg) {
        for (int l = 0; l < edfct->q; l++) {
          ext_Uq[l][loop] = rpp_A[arg][l];
        }
      }
#endif

      arg = edfct->firstIndLocation;
#if defined _FOV_
      for (int loop = 0; loop < n; ++loop, ++arg) {
        for (int l = 0; l < edfct->q; l++) {
          ext_Zq[l][loop] = rpp_A[arg][l];
        }
      }
#endif
      ext_retc = edfct->ADOLC_EXT_FCT_IARR_COMPLETE;
      MINDEC(ret_c, ext_retc);

      res = edfct->firstDepLocation;
      for (int loop = 0; loop < m; ++loop) {
        FOR_0_LE_l_LT_p { ADJOINT_BUFFER_RES_L = 0.; /* \bar{v}_i = 0 !!! */ }
        ++res;
      }
      res = edfct->firstIndLocation;
#ifdef _FOV_
      for (int loop = 0; loop < n; ++loop, ++res) {
        for (int l = 0; l < edfct->q; l++) {
          rpp_A[res][l] = ext_Zq[l][loop];
        }
      }
#endif
      if (edfct->dp_y_priorRequired) {
        arg = edfct->firstDepLocation + m - 1;
        for (int loop = 0; loop < m; ++loop, --arg) {
          rp_T[arg] = evalCtx.loadNextReverse<TayInfo>(
              tape.tapestats(TayInfo::bufferSize));
        }
      }
      if (edfct->dp_x_changes) {
        arg = edfct->firstIndLocation + n - 1;
        for (int loop = 0; loop < n; ++loop, --arg) {
          rp_T[arg] = evalCtx.loadNextReverse<TayInfo>(
              tape.tapestats(TayInfo::bufferSize));
        }
      }
      delete[] iArr;
      iArr = nullptr;
      break;
    case ext_diff_v2: {
      nout =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      nin =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      insz = new size_t[2 * (nin + nout)];
      outsz = insz + nin;
      size_t *lowestXLoc_ext_v2 = outsz + nout;
      size_t *lowestYLoc_ext_v2 = outsz + nout + nin;
      for (size_t loop = nout; loop > 0; --loop) {
        lowestYLoc_ext_v2[loop - 1] = evalCtx.loadNextReverse<LocInfo>(
            tape.tapestats(LocInfo::bufferSize));
        outsz[loop - 1] = evalCtx.loadNextReverse<LocInfo>(
            tape.tapestats(LocInfo::bufferSize));
      }
      for (size_t loop = nin; loop > 0; --loop) {
        lowestXLoc_ext_v2[loop - 1] = evalCtx.loadNextReverse<LocInfo>(
            tape.tapestats(LocInfo::bufferSize));
        insz[loop - 1] = evalCtx.loadNextReverse<LocInfo>(
            tape.tapestats(LocInfo::bufferSize));
      }
      evalCtx.loadNextReverse<LocInfo>(
          tape.tapestats(LocInfo::bufferSize)); /* nout again */
      evalCtx.loadNextReverse<LocInfo>(
          tape.tapestats(LocInfo::bufferSize)); /* nin again */
      iArrLength =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      iArr = new size_t[iArrLength];
      for (size_t loop = iArrLength; loop > 0; --loop)
        iArr[loop - 1] = evalCtx.loadNextReverse<LocInfo>(
            tape.tapestats(LocInfo::bufferSize));
      evalCtx.loadNextReverse<LocInfo>(
          tape.tapestats(LocInfo::bufferSize)); /* iArrLength again */
      tape.ext_diff_fct_index(evalCtx.loadNextReverse<LocInfo>(
          tape.tapestats(LocInfo::bufferSize)));
      edfct2 = get_ext_diff_fct_v2(tape.tapeId(), tape.ext_diff_fct_index());
      edfct2->q = nrows;

      if (edfct2->ADOLC_EXT_FCT_POINTER == NULL)
        ADOLCError::fail(ADOLCError::ErrorType::EXT_DIFF_NULLPOINTER_FUNCTION,
                         CURRENT_LOCATION);
      if (nout > 0) {
        if (ADOLC_EXT_FCT_V2_U == NULL)
          ADOLCError::fail(ADOLCError::ErrorType::EXT_DIFF_NULLPOINTER_ARGUMENT,
                           CURRENT_LOCATION);
        if (edfct2->y == NULL)
          ADOLCError::fail(ADOLCError::ErrorType::EXT_DIFF_NULLPOINTER_ARGUMENT,
                           CURRENT_LOCATION);
      }
      if (nin > 0) {
        if (ADOLC_EXT_FCT_V2_Z == NULL)
          ADOLCError::fail(ADOLCError::ErrorType::EXT_DIFF_NULLPOINTER_ARGUMENT,
                           CURRENT_LOCATION);
        if (edfct2->x == NULL)
          ADOLCError::fail(ADOLCError::ErrorType::EXT_DIFF_NULLPOINTER_ARGUMENT,
                           CURRENT_LOCATION);
      }
      for (size_t oloop = 0; oloop < nout; ++oloop) {
        arg = lowestYLoc_ext_v2[oloop];
        for (size_t loop = 0; loop < outsz[oloop]; ++loop) {
          ADOLC_EXT_FCT_COPY_ADJOINTS(ADOLC_EXT_FCT_V2_U_LOOP,
                                      ADJOINT_BUFFER_ARG);
          edfct2->y[oloop][loop] = TARG;
          ++arg;
        }
      }
      for (size_t oloop = 0; oloop < nin; ++oloop) {
        arg = lowestXLoc_ext_v2[oloop];
        for (size_t loop = 0; loop < insz[oloop]; ++loop) {
          ADOLC_EXT_FCT_COPY_ADJOINTS(ADOLC_EXT_FCT_V2_Z_LOOP,
                                      ADJOINT_BUFFER_ARG);
          edfct2->x[oloop][loop] = TARG;
          ++arg;
        }
      }
      ext_retc = edfct2->ADOLC_EXT_FCT_V2_COMPLETE;
      MINDEC(ret_c, ext_retc);
      for (size_t oloop = 0; oloop < nout; ++oloop) {
        res = lowestYLoc_ext_v2[oloop];
        for (size_t loop = 0; loop < outsz[oloop]; ++loop) {
          FOR_0_LE_l_LT_p {
            ADJOINT_BUFFER_RES_L = 0.0; /* \bar{v}_i = 0 !!! */
          }
          ++res;
        }
      }
      for (size_t oloop = 0; oloop < nin; ++oloop) {
        res = lowestXLoc_ext_v2[oloop];
        for (size_t loop = 0; loop < insz[oloop]; ++loop) {
          ADOLC_EXT_FCT_COPY_ADJOINTS_BACK(ADOLC_EXT_FCT_V2_Z_LOOP,
                                           ADJOINT_BUFFER_RES);
          ++res;
        }
      }
      if (edfct2->dp_y_priorRequired) {
        for (size_t oloop = nout; oloop > 0; --oloop) {
          arg = lowestYLoc_ext_v2[oloop - 1] + outsz[oloop - 1] - 1;
          for (size_t loop = outsz[oloop - 1]; loop > 0; --loop) {
            rp_T[arg] = evalCtx.loadNextReverse<TayInfo>(
                tape.tapestats(TayInfo::bufferSize));
            --arg;
          }
        }
      }
      if (edfct2->dp_x_changes) {
        for (size_t oloop = nin; oloop > 0; --oloop) {
          arg = lowestXLoc_ext_v2[oloop - 1] + insz[oloop - 1] - 1;
          for (size_t loop = insz[oloop - 1]; loop > 0; --loop) {
            rp_T[arg] = evalCtx.loadNextReverse<TayInfo>(
                tape.tapestats(TayInfo::bufferSize));
            --arg;
          }
        }
      }
      delete[] iArr;
      delete[] insz;
      insz = nullptr;
      iArr = nullptr;
      outsz = nullptr;
      lowestXLoc_ext_v2 = nullptr;
      lowestYLoc_ext_v2 = nullptr;
      break;
    }
#ifdef ADOLC_MEDIPACK_SUPPORT
      /*--------------------------------------------------------------------------*/
    case medi_call: {
      locint mediIndex =
          evalCtx.loadNextReverse<LocInfo>(tape.tapestats(LocInfo::bufferSize));
      short tapeId = tape.tapeId();

#if defined _FOS_
      mediCallHandleReverse(tapeId, mediIndex, rp_T.data(),
                            ADJOINT_BUFFER.data(), 1);
#elif defined _FOV_
      mediCallHandleReverse(tapeId, mediIndex, rp_T.data(),
                            ADJOINT_BUFFER.data(), p);
#endif
      break;
    }
#endif
#ifdef ADOLC_AMPI_SUPPORT
      /*--------------------------------------------------------------------------*/
    case ampi_send: {
      BW_AMPI_Send(buf, count, datatype, src, tag, pairedWith, comm);
      break;
    }
    case ampi_recv: {
      BW_AMPI_Recv(buf, count, datatype, src, tag, pairedWith, comm, status);
      break;
    }
    case ampi_isend: {
      BW_AMPI_Isend(buf, count, datatype, src, tag, pairedWith, comm, &request);
      break;
    }
    case ampi_irecv: {
      BW_AMPI_Irecv(buf, count, datatype, src, tag, pairedWith, comm, &request);
      break;
    }
    case ampi_wait: {
      BW_AMPI_Wait(&request, status);
      break;
    }
    case ampi_barrier: {
      BW_AMPI_Barrier(comm);
      break;
    }
    case ampi_gather: {
      BW_AMPI_Gather(buf, count, datatype, rbuf, rcount, rtype, src, comm);
      break;
    }
    case ampi_scatter: {
      BW_AMPI_Scatter(rbuf, rcount, rtype, buf, count, datatype, src, comm);
      break;
    }
    case ampi_allgather: {
      BW_AMPI_Allgather(buf, count, datatype, rbuf, rcount, rtype, comm);
      break;
    }
    case ampi_gatherv: {
      BW_AMPI_Gatherv(buf, count, datatype, rbuf, NULL, NULL, rtype, src, comm);
      break;
    }
    case ampi_scatterv: {
      BW_AMPI_Scatterv(rbuf, NULL, NULL, rtype, buf, count, datatype, src,
                       comm);
      break;
    }
    case ampi_allgatherv: {
      BW_AMPI_Allgatherv(buf, count, datatype, rbuf, NULL, NULL, rtype, comm);
      break;
    }
    case ampi_bcast: {
      BW_AMPI_Bcast(buf, count, datatype, src, comm);
      break;
    }
    case ampi_reduce: {
      BWB_AMPI_Reduce(buf, rbuf, count, datatype, op, src, comm);
      break;
    }
    case ampi_allreduce: {
      BW_AMPI_Allreduce(buf, rbuf, count, datatype, op, comm);
      break;
    }
#endif
#endif /* !_INT_REV_ */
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
  } /* endwhile */

  /* clean up */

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
