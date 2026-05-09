"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
------------------------------------------------------------------------------

modelcustom API requirements:

API requirements for Encoder module:
    1) Needs to be a pytorch module with 'forward()' function protocol:
        :param x: (Tensor) Video clip (shape=[batch_size x num_channels x num_frames x height x width])
        :returns: (Tensor) Representations of video clip (shape=[batch_size x num_encoder_tokens x feature_dim])
    2) Needs to have a public attribute called 'embed_dim' (int) describing its
        output feature dimension.

API requirements for Predictor module:
    1) Needs to be a pytorch module with 'forward()' function protocol:
        :param x: (Tensor) Video clip tokens (shape=[batch_size x num_encoder_tokens x feature_dim])
        :param anticipation_time: (Tensor) Seconds into the future to predict for each sample in batch
            (shape=[batch_size])
        :returns: (Tensor) Representations of future frames (shape=[batch_size x num_output_tokens x feature_dim])
    2) Needs to have a public attribute called 'embed_dim' (int) describing its
        output feature dimension.
"""

import logging

import torch

import src.models.vision_transformer as vit

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)


def _resolve_pretrained_dict(checkpoint, checkpoint_key):
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Expected checkpoint to be a dict, got {type(checkpoint)!r}")

    candidate_keys = [checkpoint_key]
    if checkpoint_key == "target_encoder":
        candidate_keys.extend(["ema_encoder", "encoder"])
    elif checkpoint_key == "ema_encoder":
        candidate_keys.extend(["target_encoder", "encoder"])
    else:
        candidate_keys.extend(["ema_encoder", "target_encoder", "encoder"])
    candidate_keys.extend(["state_dict", "model"])

    seen = set()
    for key in candidate_keys:
        if key in seen:
            continue
        seen.add(key)
        if key not in checkpoint:
            continue
        pretrained_dict = checkpoint[key]
        if isinstance(pretrained_dict, dict):
            if key != checkpoint_key:
                logger.info(
                    f'checkpoint key "{checkpoint_key}" not found; falling back to "{key}"'
                )
            return pretrained_dict

    if checkpoint and all(torch.is_tensor(value) for value in checkpoint.values()):
        logger.info("Checkpoint appears to be a flat state dict; loading it directly")
        return checkpoint

    raise KeyError(
        f'Checkpoint key "{checkpoint_key}" not found. Available top-level keys: {list(checkpoint.keys())}'
    )


def _strip_state_dict_prefixes(pretrained_dict):
    prefixes = ("module.", "backbone.", "encoder.", "target_encoder.", "ema_encoder.")
    cleaned = {}
    for key, value in pretrained_dict.items():
        for prefix in prefixes:
            if key.startswith(prefix):
                key = key[len(prefix):]
                break
        cleaned[key] = value
    return cleaned


def init_module(
    resolution: int,
    checkpoint: str,
    # --
    model_kwargs: dict,
    wrapper_kwargs: dict,
    **kwargs,
):
    logger.info(f"Loading pretrained model from {checkpoint=}")
    checkpoint = torch.load(checkpoint, map_location="cpu")
    register_prehook = kwargs.pop("register_prehook", True)

    img_as_video_nframes = wrapper_kwargs.get("img_as_video_nframes")
    # --
    enc_kwargs = model_kwargs["encoder"]
    enc_ckp_key = enc_kwargs.get("checkpoint_key")
    enc_model_name = enc_kwargs.get("model_name")

    model = vit.__dict__[enc_model_name](
        input_size=resolution,
        num_frames=img_as_video_nframes,
        **enc_kwargs,
    )

    def forward_prehook(module, input):
        input_tensor = input[0]
        if input_tensor.dim() == 4:
            input_tensor = input_tensor.unsqueeze(2).repeat(1, 1, img_as_video_nframes, 1, 1)
        elif input_tensor.dim() != 5:
            raise ValueError(
                f"Expected 4D image or 5D video input, got shape {tuple(input_tensor.shape)}"
            )
        return (input_tensor,)

    if register_prehook:
        model.register_forward_pre_hook(forward_prehook)

    pretrained_dict = _resolve_pretrained_dict(checkpoint, enc_ckp_key)
    pretrained_dict = _strip_state_dict_prefixes(pretrained_dict)
    for k, v in model.state_dict().items():
        if k not in pretrained_dict:
            logger.info(f'key "{k}" could not be found in loaded state dict')
        elif pretrained_dict[k].shape != v.shape:
            logger.info(f'key "{k}" is of different shape in model and loaded state dict')
            pretrained_dict[k] = v
    msg = model.load_state_dict(pretrained_dict, strict=False)
    logger.info(f"loaded pretrained model with msg: {msg}")
    print(model)

    del checkpoint
    return model
