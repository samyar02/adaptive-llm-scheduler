"""Quality-proxy controlled early exit with full-depth cache rebuilding."""

def _step(model, input_ids, attention_mask, cache, start, depth, check):
    import torch
    from transformers.masking_utils import create_causal_mask

    cache_position = torch.arange(start, start + input_ids.shape[1], device=input_ids.device)
    positions = cache_position.unsqueeze(0)
    hidden = model.model.embed_tokens(input_ids)
    mask = create_causal_mask(
        config=model.config, input_embeds=hidden, attention_mask=attention_mask,
        cache_position=cache_position, past_key_values=cache, position_ids=positions,
    )
    rotary = model.model.rotary_emb(hidden, positions)
    previous_logits = None
    for index, layer in enumerate(model.model.layers[:depth], start=1):
        hidden = layer(hidden, attention_mask=mask, position_ids=positions,
                       past_key_values=cache, cache_position=cache_position,
                       position_embeddings=rotary)
        if check and index == depth - 1:
            previous_logits = model.lm_head(model.model.norm(hidden[:, -1:, :]))[:, -1, :]
    logits = model.lm_head(model.model.norm(hidden[:, -1:, :]))[:, -1, :]
    if not torch.isfinite(logits).all().item() or (
            previous_logits is not None and not torch.isfinite(previous_logits).all().item()):
        raise FloatingPointError("Nonfinite intermediate generation logits")
    return logits, previous_logits


def _passes(logits, previous_logits, threshold):
    import torch
    if previous_logits is None:
        return False, None
    current = torch.softmax(logits.float(), dim=-1)
    previous = torch.softmax(previous_logits.float(), dim=-1)
    current_prob, current_id = current.max(dim=-1)
    previous_prob, previous_id = previous.max(dim=-1)
    confidence = min(float(current_prob.item()), float(previous_prob.item()))
    return (int(current_id.item()) == int(previous_id.item())
            and confidence >= threshold), confidence


def generate_with_early_exit(model, input_ids, attention_mask, max_new_tokens,
                             depth, threshold):
    import torch
    from transformers import DynamicCache

    total_layers = len(model.model.layers)
    if not 2 <= depth < total_layers:
        raise ValueError("Exit depth must be between 2 and the full model depth")
    cache = DynamicCache(config=model.config)
    sequence = input_ids
    generated = []
    full_depth = False
    checks = early_steps = fallbacks = executed_blocks = executed_token_blocks = 0
    minimum_confidence = None
    with torch.inference_mode():
        for step in range(max_new_tokens):
            current = sequence if step == 0 else sequence[:, -1:]
            start = sequence.shape[1] - current.shape[1]
            if full_depth:
                logits, _ = _step(model, current, attention_mask, cache, start,
                                  total_layers, False)
                executed_blocks += total_layers
                executed_token_blocks += total_layers * current.shape[1]
            else:
                logits, previous = _step(model, current, attention_mask, cache, start,
                                         depth, True)
                executed_blocks += depth
                executed_token_blocks += depth * current.shape[1]
                checks += 1
                passed, confidence = _passes(logits, previous, threshold)
                minimum_confidence = (confidence if minimum_confidence is None else
                                      min(minimum_confidence, confidence))
                if passed:
                    early_steps += 1
                else:
                    # Rebuild every deeper cache from the actual emitted prefix.
                    cache = DynamicCache(config=model.config)
                    logits, _ = _step(model, sequence, attention_mask, cache, 0,
                                      total_layers, False)
                    executed_blocks += total_layers
                    executed_token_blocks += total_layers * sequence.shape[1]
                    fallbacks += 1
                    full_depth = True
            next_id = int(logits.argmax(dim=-1).item())
            generated.append(next_id)
            if next_id == 0:
                break
            sequence = torch.cat([sequence, torch.tensor([[next_id]], device=sequence.device)], dim=1)
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones((1, 1))], dim=1)
    return tuple(generated), {
        "exit_depth": depth, "exit_threshold": threshold, "exit_checks": checks,
        "early_steps": early_steps, "fallbacks": fallbacks,
        "executed_decoder_blocks": executed_blocks,
        "executed_decoder_token_blocks": executed_token_blocks,
        "final_depth": total_layers if full_depth else depth,
        "minimum_confidence": minimum_confidence,
    }
