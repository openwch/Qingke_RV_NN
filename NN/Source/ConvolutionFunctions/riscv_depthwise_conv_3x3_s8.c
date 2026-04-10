/*
 * SPDX-FileCopyrightText: Copyright 2010-2023 Arm Limited and/or its affiliates <open-source-office@arm.com>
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
 * Title:        riscv_depthwise_conv_3x3_s8.c
 * Description:  Optimized s8 depthwise convolution function for channel
 *               multiplier of 1 and 3x3 kernel size.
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
 * @addtogroup NNConv
 * @{
 */

/*
 * Optimized s8 depthwise convolution function with constraint that
 * in_channel == out_channel and kernel_x == kernel_y == 3 with pads at most 1
 *
 *  Refer prototype header file for details.
 *
 */
#if 1
//该函数对int8的性能提升有显著效果，如果不走优化路径的话
riscv_chmsis_nn_status riscv_depthwise_conv_3x3_s8(const chmsis_nn_context *ctx,
                                              const chmsis_nn_dw_conv_params *dw_conv_params,
                                              const chmsis_nn_per_channel_quant_params *quant_params,
                                              const chmsis_nn_dims *input_dims,
                                              const int8_t *input,
                                              const chmsis_nn_dims *filter_dims,
                                              const int8_t *kernel,
                                              const chmsis_nn_dims *bias_dims,
                                              const int32_t *bias,
                                              const chmsis_nn_dims *output_dims,
                                              int8_t *output)
{
    (void)ctx;
    (void)bias_dims;

    const int32_t input_x = input_dims->w;
    const int32_t input_y = input_dims->h;
    const int32_t input_ch = input_dims->c;
    const int32_t output_ch = output_dims->c;
    const int32_t pad_x = dw_conv_params->padding.w;
    const int32_t pad_y = dw_conv_params->padding.h;
    const int32_t stride_x = dw_conv_params->stride.w;
    const int32_t stride_y = dw_conv_params->stride.h;
    const int32_t *output_shift = quant_params->shift;
    const int32_t *output_mult = quant_params->multiplier;
    const int32_t output_x = output_dims->w;
    const int32_t output_y = output_dims->h;
    const int32_t output_offset = dw_conv_params->output_offset;
    const int32_t input_offset = dw_conv_params->input_offset;
    const int32_t output_activation_min = dw_conv_params->activation.min;
    const int32_t output_activation_max = dw_conv_params->activation.max;

    /* Check input constraints input_ch == output_ch */
    if (input_ch != output_ch)
    {
        return RISCV_CHMSIS_NN_ARG_ERROR;
    }
    /* Check input constraints pad_x <= 1 */
    if (pad_x > 1 || filter_dims->w != 3 || filter_dims->h != 3)
    {
        return RISCV_CHMSIS_NN_ARG_ERROR;
    }
    const int32_t *bias_base = bias;
    for (int32_t in_h = -pad_y, out_h = 0, out_idx = 0; out_h < output_y; in_h += stride_y, ++out_h)
    {
        for (int32_t in_w = -pad_x, out_w = 0, ker_h_start = MAX(0, -in_h); out_w < output_x; in_w += stride_x, ++out_w)
        {
            int32_t in_ch = 0;
            int32_t ker_w_start = MAX(0, -in_w);

            bias = bias_base;
            for (; in_ch <= (input_ch - 4); in_ch += 4)
            {
                int32_t out_buff0 = 0;
                int32_t out_buff1 = 0;
                int32_t out_buff2 = 0;
                int32_t out_buff3 = 0;
                if (bias)
                {
                    out_buff0 = *bias++;
                    out_buff1 = *bias++;
                    out_buff2 = *bias++;
                    out_buff3 = *bias++;
                }

                const int8_t *input_ptr = input + (in_h + ker_h_start) * (input_ch * input_x) + in_w * input_ch + in_ch;
                const int8_t *kernel_ptr = kernel + ker_h_start * (input_ch * 3) + in_ch;


                for (int32_t ker_h = ker_h_start; ker_h < MIN(3, input_y - in_h); ++ker_h)
                {
                    int32_t in_val = 0;
                    int32_t ker_val = 0;

                    if (ker_w_start == 0)
                    {
                        in_val = riscv_nn_read_s8x4(input_ptr);
                        ker_val = riscv_nn_read_s8x4(kernel_ptr);
                        out_buff0 += ((int8_t)in_val + input_offset) * (int8_t)ker_val;
                        out_buff1 += ((int8_t)(in_val >> 8) + input_offset) * (int8_t)(ker_val >> 8);
                        out_buff2 += ((int8_t)(in_val >> 16) + input_offset) * (int8_t)(ker_val >> 16);
                        out_buff3 += ((int8_t)(in_val >> 24) + input_offset) * (int8_t)(ker_val >> 24);
                    }

                    in_val = riscv_nn_read_s8x4(input_ptr + input_ch);
                    ker_val = riscv_nn_read_s8x4(kernel_ptr + input_ch);

                    out_buff0 += ((int8_t)in_val + input_offset) * (int8_t)ker_val;
                    out_buff1 += ((int8_t)(in_val >> 8) + input_offset) * (int8_t)(ker_val >> 8);
                    out_buff2 += ((int8_t)(in_val >> 16) + input_offset) * (int8_t)(ker_val >> 16);
                    out_buff3 += ((int8_t)(in_val >> 24) + input_offset) * (int8_t)(ker_val >> 24);

                    if ((input_x - in_w) >= 3)
                    {
                        in_val = riscv_nn_read_s8x4(input_ptr + (input_ch << 1));
                        ker_val = riscv_nn_read_s8x4(kernel_ptr + (input_ch << 1));

                        out_buff0 += ((int8_t)in_val + input_offset) * (int8_t)ker_val;
                        out_buff1 += ((int8_t)(in_val >> 8) + input_offset) * (int8_t)(ker_val >> 8);
                        out_buff2 += ((int8_t)(in_val >> 16) + input_offset) * (int8_t)(ker_val >> 16);
                        out_buff3 += ((int8_t)(in_val >> 24) + input_offset) * (int8_t)(ker_val >> 24);
                    }

                    input_ptr += (input_ch * input_x);
                    kernel_ptr += (input_ch * 3);
                }


                out_buff0 = riscv_nn_requantize(out_buff0, output_mult[in_ch + 0], output_shift[in_ch + 0]);
                out_buff1 = riscv_nn_requantize(out_buff1, output_mult[in_ch + 1], output_shift[in_ch + 1]);
                out_buff2 = riscv_nn_requantize(out_buff2, output_mult[in_ch + 2], output_shift[in_ch + 2]);
                out_buff3 = riscv_nn_requantize(out_buff3, output_mult[in_ch + 3], output_shift[in_ch + 3]);

                out_buff0 += output_offset;
                out_buff1 += output_offset;
                out_buff2 += output_offset;
                out_buff3 += output_offset;

                out_buff0 = MIN(MAX(out_buff0, output_activation_min), output_activation_max);
                out_buff1 = MIN(MAX(out_buff1, output_activation_min), output_activation_max);
                out_buff2 = MIN(MAX(out_buff2, output_activation_min), output_activation_max);
                out_buff3 = MIN(MAX(out_buff3, output_activation_min), output_activation_max);

                output[out_idx++] = (int8_t)out_buff0;
                output[out_idx++] = (int8_t)out_buff1;
                output[out_idx++] = (int8_t)out_buff2;
                output[out_idx++] = (int8_t)out_buff3;
            }

            // Leftover
            for (; in_ch < input_ch; ++in_ch)
            {
                int32_t out_buff = 0;
                if (bias)
                {
                    out_buff = *bias++;
                }

                const int8_t *input_ptr = input + (in_h + ker_h_start) * (input_ch * input_x) + in_w * input_ch + in_ch;
                const int8_t *kernel_ptr = kernel + ker_h_start * (input_ch * 3) + in_ch;

                for (int32_t ker_h = ker_h_start; ker_h < MIN(3, input_y - in_h); ++ker_h)
                {
                    if (ker_w_start == 0)
                    {
                        out_buff += (*(input_ptr) + input_offset) * *(kernel_ptr);
                    }

                    out_buff += (*(input_ptr + input_ch) + input_offset) * *(kernel_ptr + input_ch);

                    if ((input_x - in_w) >= 3)
                    {
                        out_buff += (*(input_ptr + (input_ch << 1)) + input_offset) * *(kernel_ptr + (input_ch << 1));
                    }

                    input_ptr += (input_ch * input_x);
                    kernel_ptr += (input_ch * 3);
                }

                out_buff = riscv_nn_requantize(out_buff, output_mult[in_ch], output_shift[in_ch]);
                out_buff += output_offset;
                out_buff = MIN(MAX(out_buff, output_activation_min), output_activation_max);
                output[out_idx++] = (int8_t)out_buff;
            }
        }
    }

    /* Return to application */
    return RISCV_CHMSIS_NN_SUCCESS;
}
#else 

riscv_chmsis_nn_status riscv_depthwise_conv_3x3_s8(
    const chmsis_nn_context *ctx,
    const chmsis_nn_dw_conv_params *dw_conv_params,
    const chmsis_nn_per_channel_quant_params *quant_params,
    const chmsis_nn_dims *input_dims,
    const int8_t *input,
    const chmsis_nn_dims *filter_dims,
    const int8_t *kernel,
    const chmsis_nn_dims *bias_dims,
    const int32_t *bias,
    const chmsis_nn_dims *output_dims,
    int8_t *output)
{
    (void)ctx; (void)bias_dims;

    const int32_t input_x = input_dims->w;
    const int32_t input_y = input_dims->h;
    const int32_t input_ch = input_dims->c;
    const int32_t pad_x = dw_conv_params->padding.w;
    const int32_t pad_y = dw_conv_params->padding.h;
    const int32_t stride_x = dw_conv_params->stride.w;
    const int32_t stride_y = dw_conv_params->stride.h;
    const int32_t output_x = output_dims->w;
    const int32_t output_y = output_dims->h;
    const int32_t output_offset = dw_conv_params->output_offset;
    const int32_t input_offset = dw_conv_params->input_offset;
    const int32_t activation_min = dw_conv_params->activation.min;
    const int32_t activation_max = dw_conv_params->activation.max;

    if (input_ch != output_dims->c) return RISCV_CHMSIS_NN_ARG_ERROR;

    for (int32_t out_h = 0; out_h < output_y; ++out_h) {
        const int32_t base_in_h = out_h * stride_y - pad_y;
        for (int32_t out_w = 0; out_w < output_x; ++out_w) {
            const int32_t base_in_w = out_w * stride_x - pad_x;
            
            int32_t ch_remain = input_ch;
            int32_t ch_done = 0;
            int8_t *curr_output = output + (out_h * output_x + out_w) * input_ch;

            // 核心：在 VLEN=64 时，使用 m1 是最安全的
            // 此时 e32m1 意味着一次处理 2 个通道 (64位 / 32位 = 2)
            for (size_t vl; (vl = __riscv_vsetvl_e32m1(ch_remain)) > 0; ) {
                
                vint32m1_t acc;
                if (bias) {
                    acc = __riscv_vle32_v_i32m1(bias + ch_done, vl);
                } else {
                    acc = __riscv_vmv_v_x_i32m1(0, vl);
                }

                for (int32_t i = 0; i < 3; ++i) {
                    int32_t in_h = base_in_h + i;
                    if (in_h < 0 || in_h >= input_y) continue;
                    for (int32_t j = 0; j < 3; ++j) {
                        int32_t in_w = base_in_w + j;
                        if (in_w < 0 || in_w >= input_x) continue;

                        const int8_t *in_ptr = input + (in_h * input_x + in_w) * input_ch + ch_done;
                        const int8_t *ker_ptr = kernel + (i * 3 + j) * input_ch + ch_done;

                        // 8-bit 加载使用 mf4 (64位 / 4 = 16位用于每个元素，但这里是 8位元素占用 1/4 寄存器)
                        vint8mf4_t v_in8 = __riscv_vle8_v_i8mf4(in_ptr, vl);
                        vint8mf4_t v_ker8 = __riscv_vle8_v_i8mf4(ker_ptr, vl);

                        // 扩展到 16-bit (mf2)
                        vint16mf2_t v_in16 = __riscv_vwadd_vx_i16mf2(v_in8, input_offset, vl);
                        vint16mf2_t v_ker16 = __riscv_vwadd_vx_i16mf2(v_ker8, 0, vl);
                        
                        // 乘累加到 32-bit (m1)
                        acc = __riscv_vwmacc_vv_i32m1(acc, v_in16, v_ker16, vl);
                    }
                }

                // 重量化
                vint32m1_t v_mult = __riscv_vle32_v_i32m1(quant_params->multiplier + ch_done, vl);
                vint32m1_t v_shift = __riscv_vle32_v_i32m1(quant_params->shift + ch_done, vl);
                
                vint32m1_t v_res = __riscv_vmul_vv_i32m1(acc, v_mult, vl);
                // RVV 右移需要正值位移量，通常 CMSIS-NN 的 shift 是负数，所以取反
                vint32m1_t v_neg_shift = __riscv_vneg_v_i32m1(v_shift, vl);
                vuint32m1_t v_u_shift = __riscv_vreinterpret_v_i32m1_u32m1(v_neg_shift);
                v_res = __riscv_vsra_vv_i32m1(v_res, v_u_shift, vl);

                v_res = __riscv_vadd_vx_i32m1(v_res, output_offset, vl);
                v_res = __riscv_vmax_vx_i32m1(v_res, activation_min, vl);
                v_res = __riscv_vmin_vx_i32m1(v_res, activation_max, vl);

                // 窄化存储
                vint16mf2_t v_out16 = __riscv_vncvt_x_x_w_i16mf2(v_res, vl);
                vint8mf4_t v_out8 = __riscv_vncvt_x_x_w_i8mf4(v_out16, vl);
                __riscv_vse8_v_i8mf4(curr_output, v_out8, vl);

                ch_done += vl;
                curr_output += vl;
                ch_remain -= vl;
            }
        }
    }
    return RISCV_CHMSIS_NN_SUCCESS;
}

#endif

/**
 * @} end of NNConv group
 */
