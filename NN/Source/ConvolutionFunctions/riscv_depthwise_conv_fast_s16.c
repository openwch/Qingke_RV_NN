/*
 * SPDX-FileCopyrightText: Copyright 2022-2024 Arm Limited and/or its affiliates <open-source-office@arm.com>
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
 * Title:        riscv_depthwise_conv_fast_s16.c
 * Description:  Optimized s16 depthwise separable convolution function for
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
 * Optimized s16 depthwise convolution function with constraint that in_channel equals out_channel
 *
 *  Refer prototype header file for details.
 *
 */

riscv_chmsis_nn_status riscv_depthwise_conv_fast_s16(const chmsis_nn_context *ctx,
                                                const chmsis_nn_dw_conv_params *dw_conv_params,
                                                const chmsis_nn_per_channel_quant_params *quant_params,
                                                const chmsis_nn_dims *input_dims,
                                                const int16_t *input,
                                                const chmsis_nn_dims *filter_dims,
                                                const int8_t *kernel,
                                                const chmsis_nn_dims *bias_dims,
                                                const int64_t *bias,
                                                const chmsis_nn_dims *output_dims,
                                                int16_t *output)
{
    const int32_t input_ch = input_dims->c;
    const int32_t output_ch = output_dims->c;

    /* Check input constraints input_ch == output_ch */
    if (input_ch != output_ch)
    {
        return RISCV_CHMSIS_NN_ARG_ERROR;
    }

    if (filter_dims->w * filter_dims->h >= MAX_COL_COUNT)
    {
        return RISCV_CHMSIS_NN_ARG_ERROR;
    }

    if (ctx->buf == NULL && riscv_depthwise_conv_fast_s16_get_buffer_size(input_dims, filter_dims) > 0)
    {
        return RISCV_CHMSIS_NN_ARG_ERROR;
    }


    /* Run the following code as reference implementation for RISC-V Cores */
    return riscv_depthwise_conv_s16(ctx,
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


    /* Return to application */
    return RISCV_CHMSIS_NN_SUCCESS;
}

/**
 * @} end of NNConv group
 */
