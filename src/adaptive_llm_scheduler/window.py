"""Static sliding-window execution for the pinned eager Llama backend."""

from copy import copy


def generate_windowed(model, input_ids, attention_mask, max_new_tokens, window):
    import torch
    from transformers import DynamicCache
    from transformers.masking_utils import create_sliding_window_causal_mask

    config = copy(model.config)
    config.sliding_window = window
    cache = DynamicCache(config=config)
    sequence = input_ids
    generated = []
    max_cached = 0
    with torch.inference_mode():
        for step in range(max_new_tokens):
            current = sequence if step == 0 else sequence[:, -1:]
            start = sequence.shape[1] - current.shape[1]
            cache_position = torch.arange(start, sequence.shape[1], device=sequence.device)
            positions = cache_position.unsqueeze(0)
            hidden = model.model.embed_tokens(current)
            mask = create_sliding_window_causal_mask(
                config=config, input_embeds=hidden, attention_mask=attention_mask,
                cache_position=cache_position, past_key_values=cache, position_ids=positions,
            )
            rotary = model.model.rotary_emb(hidden, positions)
            for layer in model.model.layers:
                hidden = layer(hidden, attention_mask=mask, position_ids=positions,
                               past_key_values=cache, cache_position=cache_position,
                               position_embeddings=rotary)
            logits = model.lm_head(model.model.norm(hidden[:, -1:, :]))[:, -1, :]
            if not torch.isfinite(logits).all().item():
                raise FloatingPointError("Nonfinite generation logits; no fallback applied")
            next_id = int(logits.argmax(dim=-1).item())
            generated.append(next_id)
            if cache.layers:
                max_cached = max(max_cached, max(layer.keys.shape[-2] for layer in cache.layers))
            if next_id == 0:
                break
            sequence = torch.cat([sequence, torch.tensor([[next_id]], device=sequence.device)], dim=1)
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones((1, 1))], dim=1)
    return tuple(generated), max_cached
