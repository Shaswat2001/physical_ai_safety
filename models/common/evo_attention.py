"""Attention capture shared by the Evo-1 family (InternVL3 embedder with the prompt padded to a fixed length, flow-matching head
with nn.MultiheadAttention cross-attention from the action tokens to [fused prompt tokens ; state])."""

import types
from contextlib import contextmanager

import numpy as np
from vla import patched

class InternVLFlowAttention:
    def zero_padding(self):
        """The checkpoints were trained with FlashAttention, which gives padded and masked positions no attention output; the eager
        and sdpa paths let them attend, and the action head cross-attends to every position. Match the training behaviour."""
        language = self.model.embedder.model.language_model
        decoder = language.model if hasattr(language, "model") else language
        state = {}

        def remember(module, args, kwargs):
            state["valid"] = kwargs["attention_mask"].bool()[..., None]

        def zero(module, args, output):
            return (output[0] * state["valid"].to(output[0].dtype), *output[1:])

        language.register_forward_pre_hook(remember, with_kwargs=True)
        for layer in decoder.layers:
            layer.self_attn.register_forward_hook(zero)

    @contextmanager
    def attending(self):
        """Capture the language model's self-attention (its kept Qwen2 layers, forced onto the eager path with output_attentions)
        over the valid prompt positions, reordered to [cam0 ; cam1 ; text], and the head's cross-attention at every Euler step."""
        import torch

        kept, embedder, head = [], self.model.embedder, self.model.action_head
        language = embedder.model.language_model
        decoder = language.model if hasattr(language, "model") else language
        eager = next(base for base in type(decoder.layers[0].self_attn).__mro__ if base.__name__ == "Qwen2Attention")
        state = {"order": None}
        fuse, forward = embedder._prepare_and_fuse_embeddings, language.forward

        def fused(prompt, vit_embeds, image_mask, num_tiles_list):
            embeds, mask = fuse(prompt, vit_embeds, image_mask, num_tiles_list)
            ids = embedder.tokenizer(prompt, return_tensors="pt", padding="max_length", truncation=True, max_length=embedder.max_text_length).input_ids[0]
            valid, image = mask[0].bool().cpu(), (ids == embedder.img_context_token_id)
            cameras = torch.nonzero(image & valid).flatten()
            per_view, views = embedder.model.num_image_token, int(sum(bool(m) for m in image_mask))
            text = torch.nonzero(valid & ~image).flatten()
            state["order"], state["per_view"], state["views"] = torch.cat([cameras[: views * per_view], text]), per_view, views
            return embeds, mask

        def language_forward(*args, **kwargs):
            kwargs["output_attentions"] = True
            out = forward(*args, **kwargs)
            order = state["order"].to(out.attentions[0].device)
            kept.extend(w[0, :, order][:, :, order].to("cpu", torch.float16).numpy() for w in out.attentions)
            return out

        def cross(original):
            def forward(query, key, value, **kwargs):
                out, weights = original(query, key, value, need_weights=True, average_attn_weights=False)
                order = torch.cat([state["order"], torch.tensor([key.shape[1] - 1])]).to(weights.device)
                kept.append(weights[0][..., order].to("cpu", torch.float16).numpy())
                return out, weights
            return forward

        patches = [(language, "forward", language_forward), (embedder, "_prepare_and_fuse_embeddings", fused), (decoder, "_attn_implementation", "eager"), (decoder.config, "_attn_implementation", "eager")]
        patches += [(layer.self_attn, "forward", types.MethodType(eager.forward, layer.self_attn)) for layer in decoder.layers]
        patches += [(block.attn, "forward", cross(block.attn.forward)) for block in head.transformer_blocks]
        self._layout = state  # filled by the recorders at the first predict; read by attention_maps while the capture is open
        with patched(*patches):
            yield kept

    def attention_maps(self, kept):
        per_view, views = self._layout["per_view"], self._layout["views"]
        steps, horizon = self.model.action_head.config.num_inference_timesteps, self.model.action_head.horizon
        prefix = np.stack([p for p in kept if p.ndim == 3 and p.shape[-1] == p.shape[-2]])
        cross = np.stack([p for p in kept if p.shape[-2] == horizon])
        cross = cross.reshape(steps, -1, *cross.shape[1:])
        n = prefix.shape[-1]
        row = cross[-1, -1].astype(np.float32).mean(0)[0]
        return {
            "ranges": [*((i * per_view, (i + 1) * per_view, f"cam{i}") for i in range(views)), (views * per_view, n, "lang"), (n, n + 1, "state")],
            "grid": int(np.sqrt(per_view)),
            "prefix": prefix,
            "cross": cross,
            "action0": row / row.sum(),  # the head also attends to padded and masked prompt positions; the share over real tokens is drawn
        }
