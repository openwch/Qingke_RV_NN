/*
 * SPDX-FileCopyrightText: Copyright 2020-2024 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * Copyright (c) 2019 Nuclei Limited. All rights reserved.
 * Copyright (c) 2021 Nanjing Qinheng Microelectronics Co., Ltd. All rights reserved.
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
 * Title:        riscv_nn_vec_mat_mult_t_s8
 * Description:  s8 vector by matrix (transposed) multiplication
 *
 * $Date:        2026-01-06
 * $Revision:    V1.0.0
 *
 * Target : RISC-V Cores
 *
 * -------------------------------------------------------------------- */

#include "riscv_nnsupportfunctions.h"

/**
 * @ingroup groupSupport
 */

/**
 * @defgroup supportFC Fully Connected
 *
 * Support functions for Fully Connected
 *
 */

/**
 * @addtogroup supportFC
 * @{
 */

/*
 * s8 vector(lhs) by matrix (transposed) multiplication
 *
 * Refer header file for details.
 *
 */

riscv_chmsis_nn_status riscv_nn_vec_mat_mult_t_s8(const int8_t *lhs,
                                             const int8_t *rhs,
                                             const int32_t *kernel_sum,
                                             const int32_t *bias,
                                             int8_t *dst,
                                             const int32_t lhs_offset,
                                             const int32_t dst_offset,
                                             const int32_t dst_multiplier,
                                             const int32_t dst_shift,
                                             const int32_t rhs_cols,
                                             const int32_t rhs_rows,
                                             const int32_t activation_min,
                                             const int32_t activation_max,
                                             const int32_t address_offset,
                                             const int32_t rhs_offset)
{
    if (rhs_offset)
    {
#if defined (RISCV_MATH_VECTOR)
        (void)kernel_sum;

        uint32_t i, j;
        size_t l;
        const int loop_cnt = rhs_rows;
        int32_t colCnt;

        vint32m8_t vres0m8;
        vint8m2x4_t v_tuple;
        vint8m2x2_t v_tuple2;
        vint8m2_t va0m2, va1m2, va2m2, va3m2, resm2;

        for (i = loop_cnt; i > 0; i -= l) {
            const int8_t *lhs_ptr = &lhs[0];
            const int8_t *rhs_ptr = &rhs[0];
            l = __riscv_vsetvl_e8m2(i);
            if (bias) {
                vres0m8 = __riscv_vle32_v_i32m8(bias, l);
                bias += l;
            } else {
                vres0m8 = __riscv_vmv_v_x_i32m8(0, l);
            }
            colCnt = rhs_cols;
            for (j = 0; j < colCnt / 4; j++) {
                v_tuple = __riscv_vlsseg4e8_v_i8m2x4 (rhs_ptr, rhs_cols, l);
                va0m2 = __riscv_vget_v_i8m2x4_i8m2(v_tuple, 0);
                va1m2 = __riscv_vget_v_i8m2x4_i8m2(v_tuple, 1);
                va2m2 = __riscv_vget_v_i8m2x4_i8m2(v_tuple, 2);
                va3m2 = __riscv_vget_v_i8m2x4_i8m2(v_tuple, 3);
                vres0m8 = __riscv_vwmacc_vx_i32m8(vres0m8, *(lhs_ptr++) + (int16_t)lhs_offset, __riscv_vadd_vx_i16m4(__riscv_vwcvt_x_x_v_i16m4(va0m2, l), rhs_offset, l), l);
                vres0m8 = __riscv_vwmacc_vx_i32m8(vres0m8, *(lhs_ptr++) + (int16_t)lhs_offset, __riscv_vadd_vx_i16m4(__riscv_vwcvt_x_x_v_i16m4(va1m2, l), rhs_offset, l), l);
                vres0m8 = __riscv_vwmacc_vx_i32m8(vres0m8, *(lhs_ptr++) + (int16_t)lhs_offset, __riscv_vadd_vx_i16m4(__riscv_vwcvt_x_x_v_i16m4(va2m2, l), rhs_offset, l), l);
                vres0m8 = __riscv_vwmacc_vx_i32m8(vres0m8, *(lhs_ptr++) + (int16_t)lhs_offset, __riscv_vadd_vx_i16m4(__riscv_vwcvt_x_x_v_i16m4(va3m2, l), rhs_offset, l), l);
                rhs_ptr += 4;
            }
            colCnt = rhs_cols & 0x3;

            for (j = 0; j < colCnt / 2; j++) {
                v_tuple2 = __riscv_vlsseg2e8_v_i8m2x2 (rhs_ptr, rhs_cols, l);
                va0m2 = __riscv_vget_v_i8m2x2_i8m2 (v_tuple2, 0);
                va1m2 = __riscv_vget_v_i8m2x2_i8m2 (v_tuple2, 1);
                vres0m8 = __riscv_vwmacc_vx_i32m8(vres0m8, *(lhs_ptr++) + (int16_t)lhs_offset, __riscv_vadd_vx_i16m4(__riscv_vwcvt_x_x_v_i16m4(va0m2, l), rhs_offset, l), l);
                vres0m8 = __riscv_vwmacc_vx_i32m8(vres0m8, *(lhs_ptr++) + (int16_t)lhs_offset, __riscv_vadd_vx_i16m4(__riscv_vwcvt_x_x_v_i16m4(va1m2, l), rhs_offset, l), l);
                rhs_ptr += 2;
            }

            if (rhs_cols & 0x1) {
                va0m2 = __riscv_vlse8_v_i8m2(rhs_ptr, rhs_cols, l);
                vres0m8 = __riscv_vwmacc_vx_i32m8(vres0m8, *(lhs_ptr++) + (int16_t)lhs_offset, __riscv_vadd_vx_i16m4(__riscv_vwcvt_x_x_v_i16m4(va0m2, l), rhs_offset, l), l);
            }

            /* res00 = riscv_nn_requantize(res00, dst_multiplier, dst_shift); */
            vres0m8 = riscv_nn_requantize_m8_rvv(vres0m8, l, dst_multiplier, dst_shift);
            vres0m8 = __riscv_vadd_vx_i32m8(vres0m8, dst_offset, l);
            vres0m8 = __riscv_vmin_vx_i32m8(__riscv_vmax_vx_i32m8(vres0m8, activation_min, l), activation_max, l);

            // resm2 = __riscv_vncvt_x_x_w_i8m2(__riscv_vncvt_x_x_w_i16m4(vres0m8, l), l);
            resm2 = __riscv_vnsra_wx_i8m2(__riscv_vnsra_wx_i16m4(vres0m8, 0, l), 0, l);
            __riscv_vsse8_v_i8m2(dst, address_offset, resm2, l);
            dst += address_offset * l;
            rhs += rhs_cols * l;
        }

#else
        (void)kernel_sum;

        const int32_t row_loop_cnt = rhs_rows / 3;

        for (int32_t i_row_loop_cnt = 0; i_row_loop_cnt < row_loop_cnt; i_row_loop_cnt++)
        {
            const int8_t *lhs_ptr = lhs;
            const int8_t *rhs_ptr_0 = &rhs[0];
            const int8_t *rhs_ptr_1 = &rhs[rhs_cols];
            const int8_t *rhs_ptr_2 = &rhs[rhs_cols * 2];

            int32_t res00 = 0;
            int32_t res01 = 0;
            int32_t res02 = 0;
            if (bias)
            {
                res00 = *bias++;
                res01 = *bias++;
                res02 = *bias++;
            }
            for (int32_t rhs_cols_idx = 0; rhs_cols_idx < rhs_cols; ++rhs_cols_idx)
            {
                const int32_t rhs_value0 = (int8_t)*rhs_ptr_0 + rhs_offset;
                const int32_t rhs_value1 = (int8_t)*rhs_ptr_1 + rhs_offset;
                const int32_t rhs_value2 = (int8_t)*rhs_ptr_2 + rhs_offset;
                const int32_t lhs_value = (int8_t)*lhs_ptr + lhs_offset;

                res00 += lhs_value * rhs_value0;
                res01 += lhs_value * rhs_value1;
                res02 += lhs_value * rhs_value2;

                ++rhs_ptr_0;
                ++rhs_ptr_1;
                ++rhs_ptr_2;
                ++lhs_ptr;
            }

            // Quantize down
            res00 = riscv_nn_requantize(res00, dst_multiplier, dst_shift);
            res01 = riscv_nn_requantize(res01, dst_multiplier, dst_shift);
            res02 = riscv_nn_requantize(res02, dst_multiplier, dst_shift);

            // Add offset
            res00 += dst_offset;
            res01 += dst_offset;
            res02 += dst_offset;

            // Clamp the result
            res00 = MAX(res00, activation_min);
            res00 = MIN(res00, activation_max);
            res01 = MAX(res01, activation_min);
            res01 = MIN(res01, activation_max);
            res02 = MAX(res02, activation_min);
            res02 = MIN(res02, activation_max);

            *dst = (int8_t)res00;
            *(dst + address_offset) = (int8_t)res01;
            *(dst + 2 * address_offset) = (int8_t)res02;
            dst += 3 * address_offset;

            rhs += 3 * rhs_cols;
        }

        const int loop_cnt = rhs_rows % 3;

        for (int32_t i_loop_cnt = 0; i_loop_cnt < loop_cnt; i_loop_cnt++)
        {
            const int8_t *lhs_ptr = &lhs[0];
            const int8_t *rhs_ptr = &rhs[0];

            int32_t res00 = 0;
            if (bias)
            {
                res00 = *bias++;
            }

            for (int32_t rhs_cols_idx = 0; rhs_cols_idx < rhs_cols; ++rhs_cols_idx)
            {
                int32_t rhs_value0 = (int8_t)rhs_ptr[0] + rhs_offset;
                int32_t lhs_value = (int8_t)lhs_ptr[0] + lhs_offset;

                res00 += lhs_value * rhs_value0;

                ++rhs_ptr;
                ++lhs_ptr;
            }

            // Quantize down
            res00 = riscv_nn_requantize(res00, dst_multiplier, dst_shift);

            // Add offset
            res00 += dst_offset;

            // Clamp the result
            res00 = MAX(res00, activation_min);
            res00 = MIN(res00, activation_max);

            *dst = (int8_t)res00;
            dst += address_offset;
            rhs += rhs_cols;
        }
#endif
    }

    else
    {

#if defined (RISCV_MATH_VECTOR)
    (void)kernel_sum;

    uint32_t i, j;
    size_t l;
    const int loop_cnt = rhs_rows;
    int32_t colCnt;

    vint32m8_t vres0m8;
    vint8m2x4_t v_tuple;
    vint8m2x2_t v_tuple2;
    vint8m2_t va0m2, va1m2, va2m2, va3m2, resm2;

    for (i = loop_cnt; i > 0; i -= l) {
      const int8_t *lhs_ptr = &lhs[0];
      const int8_t *rhs_ptr = &rhs[0];
      l = __riscv_vsetvl_e8m2(i);
      if (bias) {
          vres0m8 = __riscv_vle32_v_i32m8(bias, l);
          bias += l;
      } else {
          vres0m8 = __riscv_vmv_v_x_i32m8(0, l);
      }
      colCnt = rhs_cols;
      for (j = 0; j < colCnt / 4; j++) {
        v_tuple = __riscv_vlsseg4e8_v_i8m2x4 (rhs_ptr, rhs_cols, l);
        va0m2 = __riscv_vget_v_i8m2x4_i8m2(v_tuple, 0);
        va1m2 = __riscv_vget_v_i8m2x4_i8m2(v_tuple, 1);
        va2m2 = __riscv_vget_v_i8m2x4_i8m2(v_tuple, 2);
        va3m2 = __riscv_vget_v_i8m2x4_i8m2(v_tuple, 3);
        vres0m8 = __riscv_vwmacc_vx_i32m8(vres0m8, *(lhs_ptr++) + (int16_t)lhs_offset, __riscv_vwadd_vx_i16m4(va0m2, 0, l), l);
        vres0m8 = __riscv_vwmacc_vx_i32m8(vres0m8, *(lhs_ptr++) + (int16_t)lhs_offset, __riscv_vwadd_vx_i16m4(va1m2, 0, l), l);
        vres0m8 = __riscv_vwmacc_vx_i32m8(vres0m8, *(lhs_ptr++) + (int16_t)lhs_offset, __riscv_vwadd_vx_i16m4(va2m2, 0, l), l);
        vres0m8 = __riscv_vwmacc_vx_i32m8(vres0m8, *(lhs_ptr++) + (int16_t)lhs_offset, __riscv_vwadd_vx_i16m4(va3m2, 0, l), l);
        rhs_ptr += 4;
      }
      colCnt = rhs_cols & 0x3;

      for (j = 0; j < colCnt / 2; j++) {
        v_tuple2 = __riscv_vlsseg2e8_v_i8m2x2 (rhs_ptr, rhs_cols, l);
        va0m2 = __riscv_vget_v_i8m2x2_i8m2 (v_tuple2, 0);
        va1m2 = __riscv_vget_v_i8m2x2_i8m2 (v_tuple2, 1);
        vres0m8 = __riscv_vwmacc_vx_i32m8(vres0m8, *(lhs_ptr++) + (int16_t)lhs_offset, __riscv_vwadd_vx_i16m4(va0m2, 0, l), l);
        vres0m8 = __riscv_vwmacc_vx_i32m8(vres0m8, *(lhs_ptr++) + (int16_t)lhs_offset, __riscv_vwadd_vx_i16m4(va1m2, 0, l), l);
        rhs_ptr += 2;
      }

      if (rhs_cols & 0x1) {
        va0m2 = __riscv_vlse8_v_i8m2(rhs_ptr, rhs_cols, l);
        vres0m8 = __riscv_vwmacc_vx_i32m8(vres0m8, *(lhs_ptr++) + (int16_t)lhs_offset, __riscv_vwadd_vx_i16m4(va0m2, 0, l), l);
      }

      /* res00 = riscv_nn_requantize(res00, dst_multiplier, dst_shift); */
      vres0m8 = riscv_nn_requantize_m8_rvv(vres0m8, l, dst_multiplier, dst_shift);
      vres0m8 = __riscv_vadd_vx_i32m8(vres0m8, dst_offset, l);
      vres0m8 = __riscv_vmin_vx_i32m8(__riscv_vmax_vx_i32m8(vres0m8, activation_min, l), activation_max, l);

      // resm2 = __riscv_vncvt_x_x_w_i8m2(__riscv_vncvt_x_x_w_i16m4(vres0m8, l), l);
      resm2 = __riscv_vnsra_wx_i8m2(__riscv_vnsra_wx_i16m4(vres0m8, 0, l), 0, l);
      __riscv_vsse8_v_i8m2(dst, address_offset, resm2, l);
      dst += address_offset * l;
      rhs += rhs_cols * l;
  }

#else

        (void)kernel_sum;

        const int32_t row_loop_cnt = rhs_rows / 3;

        for (int32_t i_row_loop_cnt = 0; i_row_loop_cnt < row_loop_cnt; i_row_loop_cnt++)
        {
            const int8_t *lhs_ptr = lhs;
            const int8_t *rhs_ptr_0 = &rhs[0];
            const int8_t *rhs_ptr_1 = &rhs[rhs_cols];
            const int8_t *rhs_ptr_2 = &rhs[rhs_cols * 2];

            int32_t res00 = 0;
            int32_t res01 = 0;
            int32_t res02 = 0;
            if (bias)
            {
                res00 = *bias++;
                res01 = *bias++;
                res02 = *bias++;
            }
            for (int32_t rhs_cols_idx = 0; rhs_cols_idx < rhs_cols; ++rhs_cols_idx)
            {
                const int32_t rhs_value0 = (int8_t)*rhs_ptr_0;
                const int32_t rhs_value1 = (int8_t)*rhs_ptr_1;
                const int32_t rhs_value2 = (int8_t)*rhs_ptr_2;
                const int32_t lhs_value = (int8_t)*lhs_ptr + lhs_offset;

                res00 += lhs_value * rhs_value0;
                res01 += lhs_value * rhs_value1;
                res02 += lhs_value * rhs_value2;

                ++rhs_ptr_0;
                ++rhs_ptr_1;
                ++rhs_ptr_2;
                ++lhs_ptr;
            }
            // Quantize down
            res00 = riscv_nn_requantize(res00, dst_multiplier, dst_shift);
            res01 = riscv_nn_requantize(res01, dst_multiplier, dst_shift);
            res02 = riscv_nn_requantize(res02, dst_multiplier, dst_shift);

            // Add offset
            res00 += dst_offset;
            res01 += dst_offset;
            res02 += dst_offset;

            // Clamp the result
            res00 = MAX(res00, activation_min);
            res00 = MIN(res00, activation_max);
            res01 = MAX(res01, activation_min);
            res01 = MIN(res01, activation_max);
            res02 = MAX(res02, activation_min);
            res02 = MIN(res02, activation_max);

            *dst = (int8_t)res00;
            *(dst + address_offset) = (int8_t)res01;
            *(dst + 2 * address_offset) = (int8_t)res02;
            dst += 3 * address_offset;

            rhs += 3 * rhs_cols;
        }

        const int loop_cnt = rhs_rows % 3;

        for (int32_t i_loop_cnt = 0; i_loop_cnt < loop_cnt; i_loop_cnt++)
        {
            const int8_t *lhs_ptr = &lhs[0];
            const int8_t *rhs_ptr = &rhs[0];

            int32_t res00 = 0;
            if (bias)
            {
                res00 = *bias++;
            }

            for (int32_t rhs_cols_idx = 0; rhs_cols_idx < rhs_cols; ++rhs_cols_idx)
            {
                int32_t rhs_value0 = (int8_t)rhs_ptr[0];
                int32_t lhs_value = (int8_t)lhs_ptr[0] + lhs_offset;

                res00 += lhs_value * rhs_value0;

                ++rhs_ptr;
                ++lhs_ptr;
            }

            // Quantize down
            res00 = riscv_nn_requantize(res00, dst_multiplier, dst_shift);

            // Add offset
            res00 += dst_offset;

            // Clamp the result
            res00 = MAX(res00, activation_min);
            res00 = MIN(res00, activation_max);

            *dst = (int8_t)res00;
            dst += address_offset;
            rhs += rhs_cols;
        }
#endif
    }
    return RISCV_CHMSIS_NN_SUCCESS;
}

/**
 * @} end of Doxygen group
 */
