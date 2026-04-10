/*
 * SPDX-FileCopyrightText: Copyright 2010-2023 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * Copyright (c) 2022 Nuclei Limited. All rights reserved.
 *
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
 * Title:        riscv_elementwise_add_s8
 * Description:  Elementwise add
 *
 * $Date:        2026-01-06
 * $Revision:    V1.0.0
 *
 * Target : RISC-V Cores
 *
 * -------------------------------------------------------------------- */

#include "riscv_nnfunctions.h"
#include "riscv_nnsupportfunctions.h"

/**
 *  @ingroup Public
 */

/**
 * @addtogroup groupElementwise
 * @{
 */

/*
 * s8 elementwise add
 *
 * Refer header file for details.
 *
 */

/* Note: __SHIFT is expected to be <=0 */

riscv_chmsis_nn_status riscv_elementwise_add_s8(const int8_t *input_1_vect,
                                           const int8_t *input_2_vect,
                                           const int32_t input_1_offset,
                                           const int32_t input_1_mult,
                                           const int32_t input_1_shift,
                                           const int32_t input_2_offset,
                                           const int32_t input_2_mult,
                                           const int32_t input_2_shift,
                                           const int32_t left_shift,
                                           int8_t *output,
                                           const int32_t out_offset,
                                           const int32_t out_mult,
                                           const int32_t out_shift,
                                           const int32_t out_activation_min,
                                           const int32_t out_activation_max,
                                           const int32_t block_size)
{
    int32_t loop_count;
    int32_t input_1;
    int32_t input_2;
    int32_t sum;

#if defined(RISCV_MATH_VECTOR)
    int32_t blkCnt = block_size & (~RVV_OPT_THRESHOLD); /* Loop counter */
    size_t l;
    vint32m4_t input_1_m4;
    vint32m4_t input_2_m4;
    vint32m4_t sum0m4;

    for (; (l = __riscv_vsetvl_e8m1(blkCnt)) > 0; blkCnt -= l) {
        input_1_m4 = __riscv_vsll_vx_i32m4(__riscv_vadd_vx_i32m4(__riscv_vsext_vf4_i32m4(__riscv_vle8_v_i8m1(input_1_vect, l), l), input_1_offset, l), left_shift, l);
        input_1_vect += l;
        input_2_m4 = __riscv_vsll_vx_i32m4(__riscv_vadd_vx_i32m4(__riscv_vsext_vf4_i32m4(__riscv_vle8_v_i8m1(input_2_vect, l), l), input_2_offset, l), left_shift, l);
        input_2_vect += l;

        /* input_1 = riscv_nn_requantize(input_1, input_1_mult, input_1_shift); */
        input_1_m4 = riscv_nn_requantize_m4_rvv(input_1_m4, l, input_1_mult, input_1_shift);

        /* input_2 = riscv_nn_requantize(input_2, input_2_mult, input_2_shift); */
        input_2_m4 = riscv_nn_requantize_m4_rvv(input_2_m4, l, input_2_mult, input_2_shift);

        sum0m4 = __riscv_vadd_vv_i32m4(input_1_m4, input_2_m4, l);
        /* sum = riscv_nn_requantize(sum, out_mult, out_shift); */
        sum0m4 = riscv_nn_requantize_m4_rvv(sum0m4, l, out_mult, out_shift);

        sum0m4 = __riscv_vadd_vx_i32m4(sum0m4, out_offset, l);
        sum0m4 = __riscv_vmax_vx_i32m4(sum0m4, out_activation_min, l);
        sum0m4 = __riscv_vmin_vx_i32m4(sum0m4, out_activation_max, l);
        __riscv_vse8_v_i8m1(output, __riscv_vnsra_wx_i8m1(__riscv_vnsra_wx_i16m2(sum0m4, 0, l), 0, l), l);
        output += l;
    }
    loop_count = block_size & RVV_OPT_THRESHOLD;   
#else
    loop_count = block_size;
#endif /* defined(RISCV_MATH_VECTOR) */

    while (loop_count > 0)
    {
        /* C = A + B */

        input_1 = (*input_1_vect++ + input_1_offset) << left_shift;
        input_2 = (*input_2_vect++ + input_2_offset) << left_shift;

        input_1 = riscv_nn_requantize(input_1, input_1_mult, input_1_shift);
        input_2 = riscv_nn_requantize(input_2, input_2_mult, input_2_shift);

        sum = input_1 + input_2;
        sum = riscv_nn_requantize(sum, out_mult, out_shift);
        sum += out_offset;

        sum = MAX(sum, out_activation_min);
        sum = MIN(sum, out_activation_max);

        *output++ = (int8_t)sum;

        /* Decrement loop counter */
        loop_count--;
    }


    return (RISCV_CHMSIS_NN_SUCCESS);
}

/**
 * @} end of Elementwise group
 */
