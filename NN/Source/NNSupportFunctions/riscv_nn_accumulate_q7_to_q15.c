/*
 * Copyright (C) 2010-2021 Arm Limited or its affiliates. All rights reserved.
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
 * Title:        riscv_nn_accumulate_q7_to_q15.c
 * Description:  Accumulate q7 vector into q15 one.
 *
 * $Date:        2026-01-06
 * $Revision:    V1.0.0
 *
 * pSrc Processor:  RISC-V Cores
 *
 * -------------------------------------------------------------------- */

#include "riscv_nnfunctions.h"
#include "riscv_nnsupportfunctions.h"

/**
 * @ingroup groupSupport
 */

/**
 * @addtogroup NNBasicMath
 * @{
 */

void riscv_nn_accumulate_q7_to_q15(q15_t *pDst, const q7_t *pSrc, uint32_t length)
{
    q15_t *pCnt = pDst;
    const q7_t *pV = pSrc;
    int32_t count = length;

#if defined (RISCV_MATH_VECTOR)
    uint32_t blkCnt = length;                              /* Loop counter */
    size_t l;
    vint8m4_t pA_v8m4;
    vint16m8_t pCnt_v16m8;

    for (; (l = __riscv_vsetvl_e8m4(blkCnt)) > 0; blkCnt -= l) {
        pA_v8m4 = __riscv_vle8_v_i8m4(pV, l);
        pCnt_v16m8 = __riscv_vle16_v_i16m8(pCnt, l);
        pV += l;
        __riscv_vse16_v_i16m8(pCnt, __riscv_vsadd_vv_i16m8(pCnt_v16m8, __riscv_vwadd_vx_i16m8(pA_v8m4, 0, l), l), l);
        pCnt += l;
    }

#else
    count = length;
#endif
    while (count > 0l)
    {
        *pCnt++ += *pV++;
        count--;
    }
}

/**
 * @} end of NNBasicMath group
 */
