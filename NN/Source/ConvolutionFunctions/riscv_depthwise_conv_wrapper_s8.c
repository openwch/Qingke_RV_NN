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
 * Title:        riscv_depthwise_conv_wrapper_s8.c
 * Description:  Wrapper API to select appropriate depthwise conv API based
 *               on dimensions.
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
 *  s8 Depthwise conv wrapper function
 *
 *  Refer header file for details.
 *
 */
 #if 0
riscv_chmsis_nn_status riscv_depthwise_conv_wrapper_s8(const chmsis_nn_context *ctx,
                                                  const chmsis_nn_dw_conv_params *dw_conv_params,
                                                  const chmsis_nn_per_channel_quant_params *quant_params,
                                                  const chmsis_nn_dims *input_dims,
                                                  const int8_t *input,
                                                  const chmsis_nn_dims *filter_dims,
                                                  const int8_t *filter,
                                                  const chmsis_nn_dims *bias_dims,
                                                  const int32_t *bias,
                                                  const chmsis_nn_dims *output_dims,
                                                  int8_t *output)
{
    riscv_chmsis_nn_status status = RISCV_CHMSIS_NN_SUCCESS;
    if (1 == dw_conv_params->ch_mult && input_dims->n == 1 && dw_conv_params->dilation.w == 1 &&
        dw_conv_params->dilation.h == 1)
    {
        if (filter_dims->w == 3 && filter_dims->h == 3 && dw_conv_params->padding.h <= 1 &&
            dw_conv_params->padding.w <= 1)
        {
            status = riscv_depthwise_conv_3x3_s8(ctx,
                                               dw_conv_params,
                                               quant_params,
                                               input_dims,
                                               input,
                                               filter_dims,
                                               filter,
                                               bias_dims,
                                               bias,
                                               output_dims,
                                               output);
        }
        else
        {
            status = riscv_depthwise_conv_s8_opt(ctx,
                                               dw_conv_params,
                                               quant_params,
                                               input_dims,
                                               input,
                                               filter_dims,
                                               filter,
                                               bias_dims,
                                               bias,
                                               output_dims,
                                               output);
        }
    }
    else
    {
                    // printf("conv_s8\n");
        status = riscv_depthwise_conv_s8(ctx,
                                       dw_conv_params,
                                       quant_params,
                                       input_dims,
                                       input,
                                       filter_dims,
                                       filter,
                                       bias_dims,
                                       bias,
                                       output_dims,
                                       output);
    }

    /* Return to application */
    return status;
}

#else 
//riscv_depthwise_conv_3x3_s8运算较慢，影响计算实际
riscv_chmsis_nn_status riscv_depthwise_conv_wrapper_s8(const chmsis_nn_context *ctx,
                                                  const chmsis_nn_dw_conv_params *dw_conv_params,
                                                  const chmsis_nn_per_channel_quant_params *quant_params,
                                                  const chmsis_nn_dims *input_dims,
                                                  const int8_t *input,
                                                  const chmsis_nn_dims *filter_dims,
                                                  const int8_t *filter,
                                                  const chmsis_nn_dims *bias_dims,
                                                  const int32_t *bias,
                                                  const chmsis_nn_dims *output_dims,
                                                  int8_t *output)
{
    riscv_chmsis_nn_status status = RISCV_CHMSIS_NN_SUCCESS;
    if (1 == dw_conv_params->ch_mult && input_dims->n == 1 && dw_conv_params->dilation.w == 1 &&
    dw_conv_params->dilation.h == 1)
    {
        #if !defined(USE_VEXT) && !defined(USE_PORTABLE_VEXT)
        if ((filter_dims->w == 3) && (filter_dims->h == 3) && (dw_conv_params->padding.h <= 1) &&
            (dw_conv_params->padding.w <= 1))
        {
            status = riscv_depthwise_conv_3x3_s8(ctx,
                                                    dw_conv_params,
                                                    quant_params,
                                                    input_dims,
                                                    input,
                                                    filter_dims,
                                                    filter,
                                                    bias_dims,
                                                    bias,
                                                    output_dims,
                                                    output);
        }
        else
        #endif
        {
            status = riscv_depthwise_conv_s8_opt(ctx,
                                                    dw_conv_params,
                                                    quant_params,
                                                    input_dims,
                                                    input,
                                                    filter_dims,
                                                    filter,
                                                    bias_dims,
                                                    bias,
                                                    output_dims,
                                                    output);
        }
    }
    else
    {

        status = riscv_depthwise_conv_s8(ctx,
                                              dw_conv_params,
                                              quant_params,
                                              input_dims,
                                              input,
                                              filter_dims,
                                              filter,
                                              bias_dims,
                                              bias,
                                              output_dims,
                                              output);
    }


    return status;
}



#endif
/**
 * @} end of NNConv group
 */
