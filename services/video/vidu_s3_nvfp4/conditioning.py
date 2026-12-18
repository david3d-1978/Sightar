"""Shared Vidu model and conditioning helpers for the CLI and resident service."""

from contextlib import contextmanager, nullcontext
import gc
import os
from pathlib import Path

from .models import LIGHT, TEXT, WAN

DEVICE = "cuda:0"


def t5gemma_int4_path():
    value = os.getenv("VIDU_S3_T5GEMMA_INT4")
    return Path(value).expanduser() if value else None


def wan_checkpoint(root):
    override = os.getenv("VIDU_S3_WAN_ENCODER")
    return Path(override).expanduser() if override else root / WAN


@contextmanager
def releasing(model):
    try:
        yield model
    finally:
        model.release()


def check_shape(name, tensor, expected):
    if tuple(tensor.shape) != tuple(expected):
        raise ValueError(
            f"{name}: got {tuple(tensor.shape)}, expected {tuple(expected)}"
        )


def encode_captions(root, prompts, device, *, validate_length=False):
    """Keep only the trimmed CPU embeddings after the text encoder is released."""
    import torch

    int4_directory = t5gemma_int4_path()
    if int4_directory is not None:
        from vidu_s3_nvfp4.t5_w4a16 import T5GemmaW4A16TextEncoder as TextEncoder

        text_path = str(int4_directory)
    else:
        from engine.text_encoder import T5GemmaTextEncoder as TextEncoder

        text_path = str(root / TEXT)

    target = torch.device(device)
    captions = {}
    with torch.cuda.device(target) if target.type == "cuda" else nullcontext():
        with releasing(
            TextEncoder(
                text_path,
                device=device,
                dtype="bf16",
                pipeline_parallel=False,
                tensor_parallel=False,
            )
        ) as text:
            for index, prompt in prompts.items():
                if (
                    validate_length
                    and len(text.tokenizer.encode(prompt, truncation=False)) > 4096
                ):
                    raise ValueError("Vidu segment exceeds 4096 tokens")
                hidden, mask = text.encode(prompt, return_attention_mask=True)
                tokens = int(mask[0].sum())
                captions[index] = (
                    hidden[:, :tokens].cpu().contiguous(),
                    mask[:, :tokens].cpu().contiguous(),
                )
                del hidden, mask
        del text
        gc.collect()
        if target.type == "cuda":
            torch.cuda.empty_cache()
    return captions


def make_vae(
    root, *, light=False, feedback=False, device=DEVICE, single_frame_conv2d=None
):
    import torch
    from engine.video_vae.wvae.wvae_processor import WVAEProcessor

    if os.getenv("VIDU_VAE_CUDNN_BENCHMARK") == "1":
        torch.backends.cudnn.benchmark = True
    options = dict(encoder_only=not light, parallel=False, dtype="bf16")
    if single_frame_conv2d is not None:
        options["single_frame_conv2d"] = single_frame_conv2d
    if light:
        options.update(
            use_light_decoder=True,
            studentPath=str(root / LIGHT),
            pruning_rate=0.75,
            use_ema=True,
            decoder_only=not feedback,
        )
    processor = WVAEProcessor(str(wan_checkpoint(root)), **options)
    # initialize() unconditionally joins NCCL and evaluates dist.get_rank() even
    # with parallel=False. Only its final model-building step is needed here.
    target = torch.device(device)
    processor.device = str(target)
    processor.model = processor._build_model(processor.dtype, target, parallel=False)
    if light and os.getenv("VIDU_VAE_FUSE_RMS_SILU") == "1":
        from vidu_s3_nvfp4.vae_fusion import fuse_vae_rms_silu

        fuse_vae_rms_silu(processor.model.model)
    if light and os.getenv("VIDU_VAE_CHANNELS_LAST") == "1":
        decoder_modules = [processor.model.model.conv2, processor.model.model.decoder]
        for module in decoder_modules:
            for parameter in module.parameters():
                if parameter.ndim == 5:
                    parameter.data = parameter.data.contiguous(
                        memory_format=torch.channels_last_3d
                    )
                elif parameter.ndim == 4:
                    parameter.data = parameter.data.contiguous(
                        memory_format=torch.channels_last
                    )
    return processor


def encode_reference(vae, image, name):
    latent = vae.encode_single_image(image.to(vae.device)).transpose(1, 2).cpu()
    h, w = image.shape[-2:]
    check_shape(name, latent, (1, 48, 1, h // 16, w // 16))
    if not latent.isfinite().all():
        raise ValueError(f"{name} contains non-finite values")
    return latent
