"""Reference log-probabilities from Hugging Face Transformers (eager attention, fp32).

Given token ids, returns the log-probability the reference model assigns to each
next token, plus whether that token is the reference's own top choice. Used for
the prefill texts and for the tokens vLLM generated, so the decode path is checked
against the same reference.
"""

import torch
from transformers import AutoModelForCausalLM


def load(model: str, device: str, dtype: torch.dtype = torch.float32) -> torch.nn.Module:
    """Load the reference model with eager attention."""
    m = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dtype, attn_implementation="eager")
    return m.to(device).eval()


@torch.no_grad()
def next_token_logprobs(model: torch.nn.Module, ids: list[int], start: int = 1) -> tuple[list[float], list[bool]]:
    """For k in [start, len(ids)): log p(ids[k] | ids[:k]) and whether ids[k] is the argmax."""
    device = next(model.parameters()).device
    x = torch.tensor([ids], device=device)
    logits = model(x).logits[0].float()
    lp = torch.log_softmax(logits[:-1], dim=-1)
    target = x[0, 1:]
    chosen = lp.gather(1, target[:, None])[:, 0]
    is_top = lp.argmax(dim=-1) == target
    return chosen[start - 1 :].tolist(), is_top[start - 1 :].tolist()
