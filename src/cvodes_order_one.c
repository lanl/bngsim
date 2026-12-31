/* bngsim/src/cvodes_order_one.c — go on at order 1 from the last accepted state, inside a step's
 * nonlinear solve (issue #1630; src/newton_guard.hpp says why).
 *
 * It does what CVODES does itself after repeated error test failures at order 1 (cvDoErrorTest,
 * "reload zn"), and is called with the prediction made and the solve failed: it undoes the
 * prediction, sets the order to 1 with the first derivative read from the rates, and predicts
 * again. CVODES then undoes that prediction, cuts the step and tries again, as after any failed
 * solve. CVODES has no function that does this, so the file is compiled against the private
 * headers of the CVODES source bngsim fetches, as src/cvodes_roundoff_steps.c is. */

#include "cvodes_impl.h"

/* The state has *positive* in place of a component at or below 0 where *positive* is above 0.
 * Returns 1 where the order was dropped, 0 where it is 1 already or the rates cannot be read, and
 * -1 where a rate function failed for good. */
int bngsim_cvodes_drop_to_order_one(void *cvode_mem, N_Vector positive, const long *far_off_y) {
    CVodeMem m = (CVodeMem)cvode_mem;
    const sunrealtype tn = m->cv_tn;
    sunrealtype *y, *p, *w;
    const long far_before = far_off_y != NULL ? *far_off_y : 0;
    int retval = 0, is;
    sunindextype i, n;

    if (m->cv_q <= 1 || m->cv_quadr || m->cv_quadr_sensi)
        return 0;

    cvRestore(m, tn - m->cv_h);
    y = N_VGetArrayPointer(m->cv_zn[0]);
    p = N_VGetArrayPointer(positive);
    w = N_VGetArrayPointer(m->cv_ewt);
    n = N_VGetLength(m->cv_zn[0]);
    for (i = 0; i < n; ++i)
        /* By no more than the tolerance: a state on its way to minus infinity stays there. */
        if (y[i] <= 0.0 && p[i] > 0.0 && (p[i] - y[i]) * w[i] <= 1.0)
            y[i] = p[i];

    retval = m->cv_f(m->cv_tn, m->cv_zn[0], m->cv_tempv, m->cv_user_data);
    m->cv_nfe++;
    /* Rates of a state far from this one are no slope of it. */
    if (retval == 0 && far_off_y != NULL && *far_off_y != far_before)
        retval = 1;
    if (retval == 0 && m->cv_sensi)
        retval = cvSensRhsWrapper(m, m->cv_tn, m->cv_zn[0], m->cv_tempv, m->cv_znS[0], m->cv_tempvS,
                                  m->cv_ftemp, m->cv_vtemp1);
    if (retval == 0) {
        N_VScale(m->cv_h, m->cv_tempv, m->cv_zn[1]);
        if (m->cv_sensi)
            for (is = 0; is < m->cv_Ns; ++is)
                N_VScale(m->cv_h, m->cv_tempvS[is], m->cv_znS[1][is]);
        m->cv_q = 1;
        m->cv_L = 2;
        m->cv_qwait = LONG_WAIT;
        m->cv_nscon = 0;
    }

    /* The prediction again, at the order now held (cvPredict). */
    m->cv_tn = tn;
    {
        int j, k;
        for (k = 1; k <= m->cv_q; ++k)
            for (j = m->cv_q; j >= k; --j) {
                N_VLinearSum(1.0, m->cv_zn[j - 1], 1.0, m->cv_zn[j], m->cv_zn[j - 1]);
                if (m->cv_sensi)
                    for (is = 0; is < m->cv_Ns; ++is)
                        N_VLinearSum(1.0, m->cv_znS[j - 1][is], 1.0, m->cv_znS[j][is],
                                     m->cv_znS[j - 1][is]);
            }
    }
    return retval == 0 ? 1 : (retval < 0 ? -1 : 0);
}
