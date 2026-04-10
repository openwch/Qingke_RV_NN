/*
 * SPDX-FileCopyrightText: Copyright 2024 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * Copyright (c) 2024 Nuclei Limited. All rights reserved.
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
 * Title:        riscv_nn_transpose_conv_row_s8_s32
 * Description:  Transpose covolution help function.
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
 * @addtogroup supportConvolution
 * @{
 */

/*
 *  Computation of transposed convolution for one row of input into a rolling scratch buffer.
 *
 * Refer header file for details.
 *
 */
riscv_chmsis_nn_status riscv_nn_transpose_conv_row_s8_s32(const int8_t *lhs,
                                                     const int8_t *rhs,
                                                     int32_t *output_start,
                                                     const int32_t output_index,
                                                     const int32_t output_max,
                                                     const int32_t rhs_rows,
                                                     const int32_t rhs_cols,
                                                     const int32_t input_channels,
                                                     const int32_t output_channels,
                                                     const int32_t lhs_offset,
                                                     const int32_t row_offset,
                                                     const int32_t input_x,
                                                     const int32_t stride_x,
                                                     const int32_t skip_rows_top,
                                                     const int32_t skip_rows_bottom)
{

    const int32_t skip_pre_rows = skip_rows_top * rhs_cols * input_channels;
    const int32_t skip_post_rows = skip_rows_bottom * rhs_cols * input_channels;
    const int32_t rhs_rows_count = rhs_rows - skip_rows_top - skip_rows_bottom;

    int32_t input_count = input_x;
    for (; input_count > 3; input_count -= 4)
    {
        const int8_t *rhs_ptr = rhs;

        for (int32_t i_out_channel = 0; i_out_channel < output_channels; i_out_channel++)
        {
            rhs_ptr += skip_pre_rows;
            int32_t index = output_index;

            for (int32_t i_row = 0; i_row < rhs_rows_count; i_row++)
            {
                int32_t *output_ptr0 = output_start + index;

                for (int32_t i_col = 0; i_col < rhs_cols; i_col++)
                {
                    const int8_t *lhs_ptr0 = lhs;

                    int32_t result0 = 0;
                    int32_t result1 = 0;
                    int32_t result2 = 0;
                    int32_t result3 = 0;


                    int32_t rhs_sum = 0;
                    for (int32_t channel_count = 0; channel_count < input_channels / 2; channel_count++)
                    {
                        const int8_t *lhs_temp = lhs_ptr0;
                        const int32_t lhs_val00 = *lhs_temp;
                        lhs_temp += input_channels;
                        const int32_t lhs_val10 = *lhs_temp;
                        lhs_temp += input_channels;
                        const int32_t lhs_val20 = *lhs_temp;
                        lhs_temp += input_channels;
                        const int32_t lhs_val30 = *lhs_temp;
                        lhs_ptr0++;

                        lhs_temp = lhs_ptr0;
                        const int32_t lhs_val01 = *lhs_temp;
                        lhs_temp += input_channels;
                        const int32_t lhs_val11 = *lhs_temp;
                        lhs_temp += input_channels;
                        const int32_t lhs_val21 = *lhs_temp;
                        lhs_temp += input_channels;
                        const int32_t lhs_val31 = *lhs_temp;
                        lhs_ptr0++;

                        const int32_t rhs_val0 = *rhs_ptr++;
                        const int32_t rhs_val1 = *rhs_ptr++;

                        result0 += lhs_val00 * rhs_val0;
                        result0 += lhs_val01 * rhs_val1;

                        result1 += lhs_val10 * rhs_val0;
                        result1 += lhs_val11 * rhs_val1;

                        result2 += lhs_val20 * rhs_val0;
                        result2 += lhs_val21 * rhs_val1;

                        result3 += lhs_val30 * rhs_val0;
                        result3 += lhs_val31 * rhs_val1;

                        rhs_sum += rhs_val0;
                        rhs_sum += rhs_val1;
                    }

                    // Input channel tail-handling
                    if (input_channels & 0b1)
                    {
                        const int8_t *lhs_temp = lhs_ptr0;
                        const int32_t lhs_val00 = *lhs_temp;
                        lhs_temp += input_channels;
                        const int32_t lhs_val10 = *lhs_temp;
                        lhs_temp += input_channels;
                        const int32_t lhs_val20 = *lhs_temp;
                        lhs_temp += input_channels;
                        const int32_t lhs_val30 = *lhs_temp;
                        lhs_ptr0++;

                        const int32_t rhs_val0 = *rhs_ptr++;

                        result0 += lhs_val00 * rhs_val0;
                        result1 += lhs_val10 * rhs_val0;
                        result2 += lhs_val20 * rhs_val0;
                        result3 += lhs_val30 * rhs_val0;

                        rhs_sum += rhs_val0;
                    }
                    int32_t *output_temp = output_ptr0;
                    *output_ptr0 += result0 + rhs_sum * lhs_offset;
                    output_temp += stride_x * output_channels;
                    *output_temp += result1 + rhs_sum * lhs_offset;
                    output_temp += stride_x * output_channels;
                    *output_temp += result2 + rhs_sum * lhs_offset;
                    output_temp += stride_x * output_channels;
                    *output_temp += result3 + rhs_sum * lhs_offset;

                    output_ptr0 += output_channels;

                }

                // Next row, wrapping around the circular buffer
                index = (index + row_offset) % output_max;
            }
            // Next output_channel
            ++output_start;
            rhs_ptr += skip_post_rows;
        }

        output_start += (4 * stride_x - 1) * output_channels;
        lhs += 4 * input_channels;
    }

    // Input column tail handling
    if (input_count & 0b10)
    {
        const int8_t *rhs_ptr = rhs;

        for (int32_t i_out_channel = 0; i_out_channel < output_channels; i_out_channel++)
        {
            int32_t index = output_index;
            rhs_ptr += skip_pre_rows;

            for (int32_t i_row = 0; i_row < rhs_rows_count; i_row++)
            {
                int32_t *output_ptr0 = output_start + index;

                for (int32_t i_col = 0; i_col < rhs_cols; i_col++)
                {
                    const int8_t *lhs_ptr0 = lhs;

                    int32_t result0 = 0;
                    int32_t result1 = 0;


                    int32_t rhs_sum = 0;
                    for (int32_t channel_count = 0; channel_count < input_channels; channel_count++)
                    {
                        const int8_t *lhs_temp = lhs_ptr0;
                        const int32_t lhs_val00 = *lhs_temp;
                        lhs_temp += input_channels;
                        const int32_t lhs_val10 = *lhs_temp;
                        lhs_ptr0++;

                        const int32_t rhs_val0 = *rhs_ptr++;

                        result0 += lhs_val00 * rhs_val0;
                        result1 += lhs_val10 * rhs_val0;

                        rhs_sum += rhs_val0;
                    }
                    int32_t *output_temp = output_ptr0;
                    *output_ptr0 += result0 + rhs_sum * lhs_offset;
                    output_temp += stride_x * output_channels;
                    *output_temp += result1 + rhs_sum * lhs_offset;

                    output_ptr0 += output_channels;

                }

                // Next row, wrapping around the circular buffer
                index = (index + row_offset) % output_max;
            }

            // Next output_channel
            ++output_start;
            rhs_ptr += skip_post_rows;
        }

        output_start += (2 * stride_x - 1) * output_channels;
        lhs += 2 * input_channels;
    }

    if (input_count & 0b1)
    {
        const int8_t *rhs_ptr = rhs;

        for (int32_t i_out_channel = 0; i_out_channel < output_channels; i_out_channel++)
        {
            int32_t index = output_index;
            rhs_ptr += skip_pre_rows;

            for (int32_t i_row = 0; i_row < rhs_rows_count; i_row++)
            {
                int32_t *output_ptr0 = output_start + index;

                for (int32_t i_col = 0; i_col < rhs_cols; i_col++)
                {
                    const int8_t *lhs_ptr0 = lhs;

                    int32_t result0 = 0;

                    for (int32_t channel_count = 0; channel_count < input_channels; channel_count++)
                    {
                        const int32_t lhs_val00 = *lhs_ptr0;
                        lhs_ptr0++;

                        const int32_t rhs_val0 = *rhs_ptr++;

                        result0 += (lhs_val00 + lhs_offset) * rhs_val0;
                    }

                    *output_ptr0 += result0;
                    output_ptr0 += output_channels;
                }

                // Next row, wrapping around the circular buffer
                index = (index + row_offset) % output_max;
            }

            // Next output_channel
            ++output_start;
            rhs_ptr += skip_post_rows;
        }
    }
    return RISCV_CHMSIS_NN_SUCCESS;
}

/**
 * @} end of Doxygen group
 */
