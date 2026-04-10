/*
 * SPDX-FileCopyrightText: Copyright 2010-2023 Arm Limited and/or its affiliates <open-source-office@arm.com>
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
 * Title:        riscv_max_pool_s8.c
 * Description:  Pooling function implementations
 *
 * $Date:        2026-01-06
 * $Revision:    V1.0.0
 *
 * Target Processor: RISC-V Cores
 *
 * -------------------------------------------------------------------- */

#include "riscv_nnfunctions.h"
#include "riscv_nnsupportfunctions.h"

static void compare_and_replace_if_larger_q7(int8_t *base, const int8_t *target, int32_t length)
{
    int8_t *dst = base;
    const q7_t *src = target;
    int32_t cnt;

#if defined (RISCV_MATH_VECTOR)
    uint32_t blkCnt = length & (~RVV_OPT_THRESHOLD);  /* Loop counter */
    size_t l;
    vint8m8_t valm8;

    for (; (l = __riscv_vsetvl_e8m8(blkCnt)) > 0; blkCnt -= l) {
        valm8 = __riscv_vmax_vv_i8m8(__riscv_vle8_v_i8m8(src, l), __riscv_vle8_v_i8m8(dst, l), l);
        __riscv_vse8_v_i8m8(dst, valm8, l);
        src += l;
        dst += l;
    }
    cnt = length & RVV_OPT_THRESHOLD;
    
#else
    cnt = length;
#endif /* defined (RISCV_MATH_VECTOR) */
    while (cnt > 0l)
    {
        if (*src > *dst)
        {
            *dst = *src;
        }
        dst++;
        src++;
        cnt--;
    }

}

static void clamp_output(int8_t *source, int32_t length, const int32_t act_min, const int32_t act_max)
{
    int32_t cnt;

#if defined (RISCV_MATH_VECTOR)
    uint32_t blkCnt = length & (~RVV_OPT_THRESHOLD);                              /* Loop counter */
    size_t l;
    vint8m8_t valm8;
    q7_t hi = MAX(MIN(NN_Q7_MAX, act_max), NN_Q7_MIN);
    q7_t lo = MIN(MAX(NN_Q7_MIN, act_min), NN_Q7_MAX);

    for (; (l = __riscv_vsetvl_e8m8(blkCnt)) > 0; blkCnt -= l) {
        valm8 = __riscv_vmax_vx_i8m8(__riscv_vmin_vx_i8m8(__riscv_vle8_v_i8m8(source, l), hi, l), lo, l);
        __riscv_vse8_v_i8m8(source, valm8, l);
        source += l;
    }
    cnt = length & RVV_OPT_THRESHOLD;

#else
    cnt = length;
#endif /*defined (RISCV_MATH_VECTOR)*/
    while (cnt > 0l)
    {
        int32_t comp = *source;
        comp = MAX(comp, act_min);
        comp = MIN(comp, act_max);
        *source++ = (int8_t)comp;
        cnt--;
    }
}

/**
 *  @ingroup Public
 */

/**
 * @addtogroup Pooling
 * @{
 */

/*
 * Optimized s8 max pooling function
 *
 * Refer to header file for details.
 *
 */
riscv_chmsis_nn_status riscv_max_pool_s8(const chmsis_nn_context *ctx,
                                    const chmsis_nn_pool_params *pool_params,
                                    const chmsis_nn_dims *input_dims,
                                    const int8_t *src,
                                    const chmsis_nn_dims *filter_dims,
                                    const chmsis_nn_dims *output_dims,
                                    int8_t *dst)
{
    (void)ctx;
    const int32_t input_y = input_dims->h;
    const int32_t input_x = input_dims->w;
    const int32_t output_y = output_dims->h;
    const int32_t output_x = output_dims->w;
    const int32_t stride_y = pool_params->stride.h;
    const int32_t stride_x = pool_params->stride.w;
    const int32_t kernel_y = filter_dims->h;
    const int32_t kernel_x = filter_dims->w;
    const int32_t pad_y = pool_params->padding.h;
    const int32_t pad_x = pool_params->padding.w;
    const int32_t act_min = pool_params->activation.min;
    const int32_t act_max = pool_params->activation.max;
    const int32_t channel_in = input_dims->c;
    const int32_t batch_size = input_x * input_y * channel_in;
    int32_t batch_cnt = input_dims->n;

    if (batch_cnt < 1)
    {
        return RISCV_CHMSIS_NN_ARG_ERROR;
    }

    while (batch_cnt)
    {
        int8_t *dst_base = dst;

        for (int i_y = 0, base_idx_y = -pad_y; i_y < output_y; base_idx_y += stride_y, i_y++)
        {
            for (int i_x = 0, base_idx_x = -pad_x; i_x < output_x; base_idx_x += stride_x, i_x++)
            {
                /* Condition for kernel start dimension: (base_idx_<x,y> + kernel_<x,y>_start) >= 0 */
                const int32_t ker_y_start = MAX(0, -base_idx_y);
                const int32_t ker_x_start = MAX(0, -base_idx_x);

                /* Condition for kernel end dimension: (base_idx_<x,y> + kernel_<x,y>_end) < dim_src_<width,height> */
                const int32_t kernel_y_end = MIN(kernel_y, input_y - base_idx_y);
                const int32_t kernel_x_end = MIN(kernel_x, input_x - base_idx_x);

                int count = 0;

                for (int k_y = ker_y_start; k_y < kernel_y_end; k_y++)
                {
                    for (int k_x = ker_x_start; k_x < kernel_x_end; k_x++)
                    {
                        const int8_t *start = src + channel_in * (k_x + base_idx_x + (k_y + base_idx_y) * input_x);

                        if (count == 0)
                        {
                            riscv_memcpy_s8(dst, start, channel_in);
                            count++;
                        }
                        else
                        {
                            compare_and_replace_if_larger_q7(dst, start, channel_in);
                        }
                    }
                }
                /* 'count' is expected to be non-zero here. */
                dst += channel_in;
            }
        }

        clamp_output(dst_base, output_x * output_y * channel_in, act_min, act_max);

        src += batch_size;
        batch_cnt--;
    }

    return RISCV_CHMSIS_NN_SUCCESS;
}

/**
 * @} end of Pooling group
 */
