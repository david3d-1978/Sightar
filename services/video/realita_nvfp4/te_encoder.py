"""PromptEncoder equivalent for the nvfp4 Qwen3-VL TE.

Mirrors upstream sensenova_realita/models/text_encoder.py semantics with one
deliberate difference: upstream uses last_hidden_state when
hidden_state_index == len(layers), which in the original 64-layer model is
never the case for index 50 — the hook path (pre-final-norm layer-49 output)
is the true semantic. With the pruned 50-layer checkpoint layer 49 IS the
last layer, so we ALWAYS use the hook path.
"""
from __future__ import annotations

import torch

from .paths import resolve_paths
from .te_loader import load_text_encoder, NUM_TE_LAYERS

ASSETS = str(resolve_paths().video_vae_config.parent.parent)


class PromptEncoder:
    hidden_state_index = 50

    def __init__(self, device=torch.device('cuda'), dtype=torch.bfloat16, paths=None):
        from transformers import Qwen2TokenizerFast, Qwen3VLProcessor
        if paths is None:
            paths = resolve_paths().require(te=True, tokenizer=True, processor=True)
        self.dtype = dtype
        self.device = device
        self.tokenizer = Qwen2TokenizerFast.from_pretrained(str(paths.tokenizer_dir))
        self.processor = Qwen3VLProcessor.from_pretrained(
            str(paths.processor_dir), tokenizer_type='qwen2')
        self.encoder = load_text_encoder(
            path=str(paths.te_weights), device=device, config_path=str(paths.te_config))
        assert len(self.encoder.language_model.layers) == NUM_TE_LAYERS

    @torch.no_grad()
    def encode_text(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        token_ids = self.tokenizer(prompt, add_special_tokens=False)['input_ids']
        return self._forward(token_ids, [1] * len(token_ids))

    @torch.no_grad()
    def encode_reference_prompt(self, prompt, reference_images, num_audio_references):
        from .upstream.packing import build_image_presentation
        vision = self.processor.image_processor(images=reference_images, return_tensors='pt')
        pixel_values = vision['pixel_values']
        image_grid_thw = vision['image_grid_thw']
        merge = self.processor.image_processor.merge_size ** 2
        counts = [int(g.prod()) // merge for g in image_grid_thw]
        token_ids, token_tags = build_image_presentation(
            self.tokenizer, prompt, counts, num_audio_references)
        return self._forward(
            token_ids, token_tags,
            pixel_values=pixel_values.to(self.device, dtype=self.dtype),
            image_grid_thw=image_grid_thw.to(self.device))

    def _forward(self, token_ids, token_tags, *, pixel_values=None, image_grid_thw=None):
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        # transformers 5.x requires mm_token_type_ids when image_grid_thw is
        # passed: zeros everywhere, 1 at image_pad token positions (per the
        # processor implementation: ids == image_token_id 151655 -> 1).
        mm_token_type_ids = torch.zeros_like(input_ids)
        mm_token_type_ids[input_ids == 151655] = 1
        layers = self.encoder.language_model.layers
        captured = None

        def hook(module, args, output):
            nonlocal captured
            captured = output[0] if isinstance(output, tuple) else output

        handle = layers[self.hidden_state_index - 1].register_forward_hook(hook)
        try:
            self.encoder(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                mm_token_type_ids=mm_token_type_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                use_cache=False,
                output_hidden_states=False,
                return_dict=True,
            )
        finally:
            handle.remove()
        if not torch.is_tensor(captured):
            raise RuntimeError('hook did not capture layer-49 hidden state')
        embeds = captured.to(self.dtype)
        tags = torch.tensor(token_tags, dtype=torch.long, device=embeds.device)
        return embeds, tags
