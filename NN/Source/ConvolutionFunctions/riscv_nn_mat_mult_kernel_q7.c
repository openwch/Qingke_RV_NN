/*
 * Copyright (C) 2010-2021 Arm Limited or its affiliates. All rights reserved.
 * Copyright (c) 2019 Nuclei Limited. All rights reserved.
 * Copyright (c) 2021 Nanjing Qinheng Microelectronics Co., Ltd. All rights reserved.
 * 
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the License); you may
 * not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an AS IS BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/* ----------------------------------------------------------------------
 * Project:      CHMSIS NN Library
 * Title:        riscv_nn_mat_mult_kernel_q7_q15.c
 * Description:  Matrix-multiplication function for convolution
 *
 * $Date:        2026-01-06
 * $Revision:    V1.0.0
 *
 * Target Processor: RISC-V Cores
 * -------------------------------------------------------------------- */

#include "riscv_nnsupportfunctions.h"
#include "riscv_nnfunctions.h"

  /**
   * @brief Matrix-multiplication function for convolution
   * @param[in]       pA          pointer to operand A
   * @param[in]       pInBuffer   pointer to operand B, always conssists of 2 vectors
   * @param[in]       ch_im_out   numRow of A
   * @param[in]       numCol_A    numCol of A
   * @param[in]       bias_shift  amount of left-shift for bias
   * @param[in]       out_shift   amount of right-shift for output
   * @param[in]       bias        the bias
   * @param[in,out]   pOut        pointer to output
   * @return     The function returns the incremented output pointer
   *
   * @details
   *
   * This function does the matrix multiplication with weight matrix
   * and 2 columns from im2col.
   */

q7_t *riscv_nn_mat_mult_kernel_q7(const q7_t * pA,
                                        const q7_t * pInBuffer,
                                        const uint16_t ch_im_out,
                                        const uint16_t numCol_A,
                                        const uint16_t bias_shift,
                                        const uint16_t out_shift,
                                        const q7_t * bias,
                                        q7_t * pOut)
{
    /* set up the second output pointers */
    q7_t *pOut2 = pOut + ch_im_out;
    const q7_t *pBias = bias;
#if defined (RISCV_MATH_VECTOR)
    uint16_t rowCnt = ch_im_out >> 1;
    /* this loop over rows in A */
    while (rowCnt)
    {
        /* setup pointers for B */
        const q7_t *pB = pInBuffer;
        const q7_t *pB2 = pB + numCol_A;

        /* align the second pointer for A */
        const q7_t *pA2 = pA + numCol_A;
        /* init the sum with bias */
        q31_t sum =  ((q31_t)(*pBias) << bias_shift) + NN_ROUND(out_shift);
        q31_t sum2 = ((q31_t)(*pBias++) << bias_shift) + NN_ROUND(out_shift);
        q31_t sum3 = ((q31_t)(*pBias) << bias_shift) + NN_ROUND(out_shift);
        q31_t sum4 = ((q31_t)(*pBias++) << bias_shift) + NN_ROUND(out_shift);
        /* accumulate over the vector */
        size_t l;
        uint16_t colCnt = numCol_A;

        vint8m4_t va1m4, va2m4, vb1m4, vb2m4;
        vint32m1_t v_sum, v_sum2, v_sum3, v_sum4;

        l = __riscv_vsetvl_e32m1(1);
        v_sum = __riscv_vmv_v_x_i32m1(0, l);
        v_sum2 = __riscv_vmv_v_x_i32m1(0, l);
        v_sum3 = __riscv_vmv_v_x_i32m1(0, l);
        v_sum4 = __riscv_vmv_v_x_i32m1(0, l);

        for (; (l = __riscv_vsetvl_e8m4(colCnt)) > 0; colCnt -= l) {
            va1m4 = __riscv_vle8_v_i8m4(pA , l);
            pA  += l;
            va2m4 = __riscv_vle8_v_i8m4(pA2, l);
            pA2 += l;
            vb1m4 = __riscv_vle8_v_i8m4(pB , l);
            pB  += l;
            vb2m4 = __riscv_vle8_v_i8m4(pB2, l);
            pB2 += l;

            v_sum = __riscv_vwredsum_vs_i16m8_i32m1(__riscv_vwmul_vv_i16m8(va1m4, vb1m4, l), v_sum, l);
            v_sum2 = __riscv_vwredsum_vs_i16m8_i32m1(__riscv_vwmul_vv_i16m8(va1m4, vb2m4, l), v_sum2, l);
            v_sum3 = __riscv_vwredsum_vs_i16m8_i32m1(__riscv_vwmul_vv_i16m8(va2m4, vb1m4, l), v_sum3, l);
            v_sum4 = __riscv_vwredsum_vs_i16m8_i32m1(__riscv_vwmul_vv_i16m8(va2m4, vb2m4, l), v_sum4, l);
        }
        #ifdef QingKeV3V
        __RWMB();
        #endif        
        sum += (q31_t)__riscv_vmv_x_s_i32m1_i32(v_sum);
        sum2 += (q31_t)__riscv_vmv_x_s_i32m1_i32(v_sum2);
        sum3 += (q31_t)__riscv_vmv_x_s_i32m1_i32(v_sum3);
        sum4 += (q31_t)__riscv_vmv_x_s_i32m1_i32(v_sum4);

        *pOut++ = (q7_t) __SSAT((sum >> out_shift), 8);
        *pOut++ = (q7_t) __SSAT((sum3 >> out_shift), 8);
        *pOut2++ = (q7_t) __SSAT((sum2 >> out_shift), 8);
        *pOut2++ = (q7_t) __SSAT((sum4 >> out_shift), 8);

        /* skip the row computed with A2 */
        pA += numCol_A;
        rowCnt--;
    }                           /* for over ch_im_out */
    if (ch_im_out & 0x1)
    {
         /* setup pointers for B */
        const q7_t *pB = pInBuffer;
        const q7_t *pB2 = pB + numCol_A;

        /* init the sum with bias */
        q31_t sum = ((q31_t)(*pBias) << bias_shift) + NN_ROUND(out_shift);
        q31_t sum2 = ((q31_t)(*pBias++) << bias_shift) + NN_ROUND(out_shift);

        /* accumulate over the vector */
        size_t l;
        uint16_t colCnt = numCol_A;

        vint8m4_t va1m4, vb1m4, vb2m4;
        vint32m1_t v_sum, v_sum2;

        l = __riscv_vsetvl_e32m1(1);
        v_sum = __riscv_vmv_v_x_i32m1(0, l);
        v_sum2 = __riscv_vmv_v_x_i32m1(0, l);

        for (; (l = __riscv_vsetvl_e8m4(colCnt)) > 0; colCnt -= l) {
            va1m4 = __riscv_vle8_v_i8m4(pA , l);
            pA += l;
            vb1m4 = __riscv_vle8_v_i8m4(pB , l);
            pB += l;
            vb2m4 = __riscv_vle8_v_i8m4(pB2, l);
            pB2 += l;

            v_sum = __riscv_vwredsum_vs_i16m8_i32m1(__riscv_vwmul_vv_i16m8(va1m4, vb1m4, l), v_sum, l);
            v_sum2 = __riscv_vwredsum_vs_i16m8_i32m1(__riscv_vwmul_vv_i16m8(va1m4, vb2m4, l), v_sum2, l);
        }
        #ifdef QingKeV3V
        __RWMB();
        #endif        
        sum += (q31_t)__riscv_vmv_x_s_i32m1_i32(v_sum);
        sum2 += (q31_t)__riscv_vmv_x_s_i32m1_i32(v_sum2);
        *pOut++ = (q7_t) __SSAT((sum >> out_shift), 8);
        *pOut2++ = (q7_t) __SSAT((sum2 >> out_shift), 8);
    }
    pOut += ch_im_out;
    return pOut;
#else
    (void)pA;
    (void)pInBuffer;
    (void)ch_im_out;
    (void)numCol_A;
    (void)bias_shift;
    (void)out_shift;
    (void)bias;
    (void)pOut;
    /* To be completed */
    return NULL;
#endif  /* RISCV_MATH_VECTOR */

}
