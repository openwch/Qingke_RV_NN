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
 * Title:        riscv_depthwise_conv_s8_opt.c
 * Description:  Optimized s8 depthwise separable convolution function for
 *               channel multiplier of 1.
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
 * Optimized s8 depthwise convolution function with constraint that in_channel equals out_channel
 *
 *  Refer prototype header file for details.
 *
 */
#if 1
riscv_chmsis_nn_status riscv_depthwise_conv_s8_opt(const chmsis_nn_context *ctx,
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
    const int32_t input_ch = input_dims->c;
    const int32_t output_ch = output_dims->c;

    /* Check depth multiplier is 1 */
    if (input_ch != output_ch)
    {
        return RISCV_CHMSIS_NN_ARG_ERROR;
    }

    if (ctx->buf == NULL && riscv_depthwise_conv_s8_opt_get_buffer_size(input_dims, filter_dims) > 0)
    {
        return RISCV_CHMSIS_NN_ARG_ERROR;
    }

// #if defined (RISCV_MATH_VECTOR)
//     (void)bias_dims;
//     const int32_t input_x = input_dims->w;
//     const int32_t input_y = input_dims->h;
//     const int32_t kernel_x = filter_dims->w;
//     const int32_t kernel_y = filter_dims->h;
//     const int32_t pad_x = dw_conv_params->padding.w;
//     const int32_t pad_y = dw_conv_params->padding.h;
//     const int32_t stride_x = dw_conv_params->stride.w;
//     const int32_t stride_y = dw_conv_params->stride.h;
//     const int32_t *output_shift = quant_params->shift;
//     const int32_t *output_mult = quant_params->multiplier;
//     const int32_t output_x = output_dims->w;
//     const int32_t output_y = output_dims->h;
//     const int32_t output_offset = dw_conv_params->output_offset;
//     const int32_t input_offset = dw_conv_params->input_offset;
//     const int32_t output_activation_min = dw_conv_params->activation.min;
//     const int32_t output_activation_max = dw_conv_params->activation.max;
//     int16_t *buffer_a = (int16_t *)ctx->buf;

//     /* Run the following code in cores using DSP extension */
//     int16_t *const col_buffer_start = buffer_a;
//     int16_t *col_buffer = col_buffer_start;
//     const int32_t *const bias_start_pos = bias;
//     const int32_t *const out_mult_start_pos = output_mult;
//     const int32_t *const out_shift_start_pos = output_shift;
//     uint16_t row_count;
//     uint16_t row_shift;

//     for (int i_out_y = 0; i_out_y < output_y; i_out_y++)
//     {
//         const int16_t base_idx_y = (i_out_y * stride_y) - pad_y;
//         for (int i_out_x = 0; i_out_x < output_x; i_out_x++)
//         {
//             const int16_t base_idx_x = (i_out_x * stride_x) - pad_x;

//             /* Out of bounds is only considered for the y axis as it provides a contiguous zero'ing opportunity than
//                along the x axis */
//             const int ker_y_start = MAX(0, -base_idx_y);
//             /* Condition for kernel end dimension: (base_idx_y + ker_y_end) < input_y */
//             const int ker_y_end = MIN(kernel_y, input_y - base_idx_y);

//             int32_t index = 0;
//             if (ker_y_start != 0)
//             {
//                 memset(&col_buffer[index], 0, (kernel_x * input_ch) * ker_y_start * sizeof(int16_t));
//                 index += (kernel_x * input_ch) * ker_y_start;
//             }

//             for (int i_ker_y = ker_y_start; i_ker_y < ker_y_end; i_ker_y++)
//             {
//                 const int32_t idx_y = base_idx_y + i_ker_y;

//                 for (int i_ker_x = 0; i_ker_x < kernel_x; i_ker_x++)
//                 {
//                     const int32_t idx_x = base_idx_x + i_ker_x;
//                     if (idx_x < 0 || idx_x >= input_x)
//                     {
//                         memset(&col_buffer[index], 0, input_ch * sizeof(int16_t));
//                     }
//                     else
//                     {
//                         riscv_q7_to_q15_with_offset((int8_t *)input + (idx_y * input_x + idx_x) * input_ch,
//                                                   &col_buffer[index],
//                                                   input_ch,
//                                                   (int16_t)input_offset);
//                     }
//                     index += input_ch;
//                 }
//             }

//             const int diff = kernel_y - ker_y_end;
//             if (diff != 0)
//             {
//                 memset(&col_buffer[index], 0, (kernel_x * input_ch) * diff * sizeof(int16_t));
//             }
// #if defined(RISCV_MATH_VECTOR)
//             row_count = output_ch;
//             row_shift = 0;
//             bias = bias_start_pos;
//             output_mult = out_mult_start_pos;
//             output_shift = out_shift_start_pos;

//             while (row_count)
//             {
//                 q15_t *col_pos = col_buffer_start + row_shift;
//                 const q7_t *row_pos = kernel + row_shift;
//                 q31_t sum = *bias++;
//                 const uint16_t col_count = (kernel_x * kernel_y);
//                 row_shift += 1;

//                 uint32_t blkCnt = col_count;                               /* Loop counter */
//                 size_t l;
//                 vint16m4_t a16m4, b16m4;
//                 vint32m1_t v_temp;
//                 l = __riscv_vsetvl_e32m1(1);
//                 v_temp = __riscv_vsub_vv_i32m1(v_temp, v_temp, l);
//                 for (; (l = __riscv_vsetvl_e16m4(blkCnt)) > 0; blkCnt -= l) {
//                     a16m4 = __riscv_vwadd_vx_i16m4(__riscv_vlse8_v_i8m2(row_pos, input_ch, l), 0, l);
//                     b16m4 = __riscv_vlse16_v_i16m4(col_pos, input_ch * 2, l);
//                     row_pos += l * input_ch;
//                     col_pos += l * input_ch;
//                     v_temp = __riscv_vredsum_vs_i32m8_i32m1(__riscv_vwmul_vv_i32m8(a16m4, b16m4, l), v_temp, l);
//                 }
//                 #ifdef QingKeV3V
//                 __RWMB();
//                 #endif
//                 sum += __riscv_vmv_x_s_i32m1_i32(v_temp);
//                 sum = riscv_nn_requantize(sum, *output_mult++, *output_shift++);
//                 sum += output_offset;
//                 sum = MAX(sum, output_activation_min);
//                 sum = MIN(sum, output_activation_max);
//                 *output++ = (q7_t)sum;

//                 row_count--;
//             }
        
// #endif /* RISCV_MATH_VECTOR */

//             // clear counter and pointers
//             col_buffer = col_buffer_start;
//         }
//     }

// #else

#if defined(USE_VEXT) || defined(USE_PORTABLE_VEXT) /* || defined(USE_PEXT) */

    const int32_t input_x = input_dims->w;
    const int32_t input_y = input_dims->h;
    const int32_t kernel_x = filter_dims->w;
    const int32_t kernel_y = filter_dims->h;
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
    q15_t *buffer_a = (q15_t *)ctx->buf;

#if defined(USE_VEXT) || defined(USE_PORTABLE_VEXT)
    (void)bias_dims;
    /* Generate two columns from the input tensor */
    int8_t *lhs_buffer = (int8_t *)buffer_a;
    int8_t *out = output;
    int buffer_count = 0;
    const int32_t kernel_size = kernel_x * kernel_y;

    const int32_t ch_loop = (input_ch + (CH_IN_BLOCK_MVE - 1)) / CH_IN_BLOCK_MVE;
    int32_t remaining_ch = output_ch;
    int32_t active_ch = MIN(CH_IN_BLOCK_MVE, remaining_ch);
    remaining_ch -= CH_IN_BLOCK_MVE;
    for (int i_ch = 0; i_ch < ch_loop; i_ch++)
    {
        out = output + i_ch * CH_IN_BLOCK_MVE;
        const int8_t *input_slice = input + (i_ch * CH_IN_BLOCK_MVE);

        for (int i_out_y = 0, base_idx_y = -pad_y; i_out_y < output_y; base_idx_y += stride_y, i_out_y++)
        {
            for (int i_out_x = 0, base_idx_x = -pad_x; i_out_x < output_x; base_idx_x += stride_x, i_out_x++)
            {
                for (int i_ker_y = base_idx_y; i_ker_y < base_idx_y + kernel_y; i_ker_y++)
                {
                    for (int i_ker_x = base_idx_x; i_ker_x < base_idx_x + kernel_x; i_ker_x++)
                    {
                        if (i_ker_y < 0 || i_ker_y >= input_y || i_ker_x < 0 || i_ker_x >= input_x)
                        {
                            // TODO(fabianpedd): Here they are loading -input_offset into the zero-padding. This allows
                            // for easier handling of padding edge case when accumulating, as one can simply add
                            // input_offset to all accumulating values (the zero-padded) border then turns zero.
                            // However, this requires the if (padded == 0) case distinction. Maybe there is a cleaner
                            // way to do this?!
                            riscv_memset_s8(lhs_buffer, (int8_t)-input_offset, (uint32_t)active_ch);
                        }
                        else
                        {
                            riscv_memcpy_s8(lhs_buffer,
                                                 input_slice + (i_ker_y * input_x + i_ker_x) * input_ch,
                                                 (uint32_t)active_ch);
                        }
                        lhs_buffer += CH_IN_BLOCK_MVE;
                    }
                }
                buffer_count++;

                if (buffer_count == 4)
                {
                    const int32_t block_offset = i_ch * CH_IN_BLOCK_MVE;
                    lhs_buffer = (int8_t *)buffer_a;
                    riscv_nn_depthwise_conv_nt_t_s8(lhs_buffer,
                                                      kernel + block_offset,
                                                      input_offset,
                                                      active_ch,
                                                      input_ch,
                                                      output_shift + block_offset,
                                                      output_mult + block_offset,
                                                      output_offset,
                                                      output_activation_min,
                                                      output_activation_max,
                                                      kernel_size,
                                                      bias + block_offset,
                                                      out);

                    out += (4 * input_ch);
                    buffer_count = 0;
                }
            }
        }
        /* Handle left over buffers */
        lhs_buffer = (q7_t *)buffer_a;

        for (int i_buf = 0; i_buf < buffer_count; i_buf++)
        {
            int32_t num_ch_to_process = active_ch, offset = 0;
            while (num_ch_to_process > 0)
            {
                const int8_t *col_0 = lhs_buffer + (kernel_size * CH_IN_BLOCK_MVE * i_buf) + offset;
                const int8_t *row_0 = kernel + offset;

#if defined(USE_VEXT)
                size_t vl = vsetvl_e32m2(num_ch_to_process);
                vint32m2_t out_0 = vmv_v_x_i32m2(0, vl);
                if (bias)
                {
                    out_0 = vle32_v_i32m2(&bias[offset], vl);
                }

                for (int i_ker = 0; i_ker < kernel_size; i_ker++)
                {
                    vint32m2_t ker_0 = vsext_vf4_i32m2(vle8_v_i8mf2(row_0, vl), vl);
                    vint32m2_t ip_0 = vsext_vf4_i32m2(vle8_v_i8mf2(col_0, vl), vl);
                    ip_0 = vadd_vx_i32m2(ip_0, input_offset, vl);
                    out_0 = vmacc_vv_i32m2(out_0, ip_0, ker_0, vl);

                    col_0 += CH_IN_BLOCK_MVE;
                    row_0 += input_ch;
                }

                const vint32m2_t mult = vle32_v_i32m2(output_mult + offset, vl);
                const vint32m2_t shift = vle32_v_i32m2(output_shift + offset, vl);

                out_0 = riscv_nn_requantize_vint32m2(out_0, mult, shift, vl);
                out_0 = vadd_vx_i32m2(out_0, output_offset, vl);
                out_0 = vmax_vx_i32m2(out_0, output_activation_min, vl);
                out_0 = vmin_vx_i32m2(out_0, output_activation_max, vl);
                vse8_v_i8mf2(out, vnclip_wx_i8mf2(vnclip_wx_i16m1(out_0, 0, vl), 0, vl), vl);

                out += vl;
                offset += vl;
                num_ch_to_process -= vl;
#else
                // TODO: portable impl
                int32_t out_0 = 0;
                if (bias)
                {
                    out_0 += bias[offset];
                }

                for (int i_ker = 0; i_ker < kernel_size; i_ker++)
                {
                    int32_t ker_0 = (int32_t)(*row_0);
                    int32_t ip_0 = (int32_t)(*col_0);
                    ip_0 += input_offset;
                    out_0 += ip_0 * ker_0;

                    col_0 += CH_IN_BLOCK_MVE;
                    row_0 += input_ch;
                }

                const int32_t mult = *(output_mult + offset);
                const int32_t shift = *(output_shift + offset);

                out_0 = riscv_nn_requantize(out_0, mult, shift);
                out_0 += output_offset;
                out_0 = MAX(out_0, output_activation_min);
                out_0 = MIN(out_0, output_activation_max);
                *out = (int8_t)out_0;

                out++;
                offset++;
                num_ch_to_process--;
#endif
            }
        }

        buffer_count = 0;

        active_ch = MIN(CH_IN_BLOCK_MVE, remaining_ch);
        remaining_ch -= CH_IN_BLOCK_MVE;
    }

#else // defined(USE_PEXT)


#endif

#else



    /* Run the following code as reference implementation for RISC-V Core without DSP */
    return riscv_depthwise_conv_s8(ctx,
                                 dw_conv_params,
                                 quant_params,
                                 input_dims,
                                 input,
                                 filter_dims,
                                 kernel,
                                 bias_dims,
                                 bias,
                                 output_dims,
                                 output);
#endif /* defined (RISCV_MATH_VECTOR) */

    /* Return to application */
    return RISCV_CHMSIS_NN_SUCCESS;
}

#else
riscv_chmsis_nn_status riscv_depthwise_conv_s8_opt(const chmsis_nn_context *ctx,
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
    const int32_t input_ch = input_dims->c;
    const int32_t output_ch = output_dims->c;

    /* Check depth multiplier is 1 */
    if (input_ch != output_ch)
    {
        return RISCV_CHMSIS_NN_ARG_ERROR;
    }

    if (ctx->buf == NULL && riscv_depthwise_conv_s8_opt_get_buffer_size(input_dims, filter_dims) > 0)
    {
        return RISCV_CHMSIS_NN_ARG_ERROR;
    }
#if defined (RISCV_MATH_VECTOR)
    (void)bias_dims;
    const int32_t input_x = input_dims->w;
    const int32_t input_y = input_dims->h;
    const int32_t kernel_x = filter_dims->w;
    const int32_t kernel_y = filter_dims->h;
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
    int16_t *buffer_a = (int16_t *)ctx->buf;

    /* Run the following code in cores using DSP extension */
    int16_t *const col_buffer_start = buffer_a;
    int16_t *col_buffer = col_buffer_start;
    const int32_t *const bias_start_pos = bias;
    const int32_t *const out_mult_start_pos = output_mult;
    const int32_t *const out_shift_start_pos = output_shift;
    uint16_t row_count;
    uint16_t row_shift;

    for (int i_out_y = 0; i_out_y < output_y; i_out_y++)
    {
        const int16_t base_idx_y = (i_out_y * stride_y) - pad_y;
        for (int i_out_x = 0; i_out_x < output_x; i_out_x++)
        {
            const int16_t base_idx_x = (i_out_x * stride_x) - pad_x;

            /* Out of bounds is only considered for the y axis as it provides a contiguous zero'ing opportunity than
               along the x axis */
            const int ker_y_start = MAX(0, -base_idx_y);
            /* Condition for kernel end dimension: (base_idx_y + ker_y_end) < input_y */
            const int ker_y_end = MIN(kernel_y, input_y - base_idx_y);

            int32_t index = 0;
            if (ker_y_start != 0)
            {
                memset(&col_buffer[index], 0, (kernel_x * input_ch) * ker_y_start * sizeof(int16_t));
                index += (kernel_x * input_ch) * ker_y_start;
            }

            for (int i_ker_y = ker_y_start; i_ker_y < ker_y_end; i_ker_y++)
            {
                const int32_t idx_y = base_idx_y + i_ker_y;

                for (int i_ker_x = 0; i_ker_x < kernel_x; i_ker_x++)
                {
                    const int32_t idx_x = base_idx_x + i_ker_x;
                    if (idx_x < 0 || idx_x >= input_x)
                    {
                        memset(&col_buffer[index], 0, input_ch * sizeof(int16_t));
                    }
                    else
                    {
                        riscv_q7_to_q15_with_offset((int8_t *)input + (idx_y * input_x + idx_x) * input_ch,
                                                  &col_buffer[index],
                                                  input_ch,
                                                  (int16_t)input_offset);
                    }
                    index += input_ch;
                }
            }

            const int diff = kernel_y - ker_y_end;
            if (diff != 0)
            {
                memset(&col_buffer[index], 0, (kernel_x * input_ch) * diff * sizeof(int16_t));
            }
#if defined(RISCV_MATH_VECTOR)
            row_count = output_ch;
            row_shift = 0;
            bias = bias_start_pos;
            output_mult = out_mult_start_pos;
            output_shift = out_shift_start_pos;

            while (row_count)
            {
                q15_t *col_pos = col_buffer_start + row_shift;
                const q7_t *row_pos = kernel + row_shift;
                q31_t sum = *bias++;
                const uint16_t col_count = (kernel_x * kernel_y);
                row_shift += 1;

                uint32_t blkCnt = col_count;                               /* Loop counter */
                size_t l;
                vint16m4_t a16m4, b16m4;
                vint32m1_t v_temp;
                l = __riscv_vsetvl_e32m1(1);
                v_temp = __riscv_vsub_vv_i32m1(v_temp, v_temp, l);
                for (; (l = __riscv_vsetvl_e16m4(blkCnt)) > 0; blkCnt -= l) {
                    a16m4 = __riscv_vwadd_vx_i16m4(__riscv_vlse8_v_i8m2(row_pos, input_ch, l), 0, l);
                    b16m4 = __riscv_vlse16_v_i16m4(col_pos, input_ch * 2, l);
                    row_pos += l * input_ch;
                    col_pos += l * input_ch;
                    v_temp = __riscv_vredsum_vs_i32m8_i32m1(__riscv_vwmul_vv_i32m8(a16m4, b16m4, l), v_temp, l);
                }
                #ifdef QingKeV3V
                __RWMB();
                #endif
                sum += __riscv_vmv_x_s_i32m1_i32(v_temp);
                sum = riscv_nn_requantize(sum, *output_mult++, *output_shift++);
                sum += output_offset;
                sum = MAX(sum, output_activation_min);
                sum = MIN(sum, output_activation_max);
                *output++ = (q7_t)sum;

                row_count--;
            }
        
#endif /* RISCV_MATH_VECTOR */

            // clear counter and pointers
            col_buffer = col_buffer_start;
        }
    }
#else
    /* Run the following code as reference implementation for RISC-V Core without DSP */
    return riscv_depthwise_conv_s8(ctx,
                                 dw_conv_params,
                                 quant_params,
                                 input_dims,
                                 input,
                                 filter_dims,
                                 kernel,
                                 bias_dims,
                                 bias,
                                 output_dims,
                                 output);
#endif /* defined (RISCV_MATH_VECTOR) */

    /* Return to application */
    return RISCV_CHMSIS_NN_SUCCESS;
}
#endif
/**
 * @} end of NNConv group
 */
