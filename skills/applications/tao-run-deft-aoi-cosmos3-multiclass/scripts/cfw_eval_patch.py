# SPDX-License-Identifier: Apache-2.0
"""Adapt the missing RL import in the TAO 7.2 Framework evaluator to its native helper."""


def apply_qwen3_vl_patch_embed_compat(model, mode):
    from cosmos_framework.model.generator.qwen3_vl_compat import (
        apply_qwen3_vl_patch_embed_compat as apply_native,
    )

    return apply_native(model, model_type=model.config.model_type, mode=mode)
