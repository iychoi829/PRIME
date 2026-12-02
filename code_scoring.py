"""Bounded-choice readout: score every ICD code instead of generating text.

Motivation (Jev / "System One" framing)
---------------------------------------
PRIME's task is bounded — pick 3 codes from a fixed 357-code vocabulary — but it is
currently solved by free generation: the model writes `- Age 70y 10d: Diagnosis ICD-10 I25`
and we parse it back. Sampling returns the mode of the distribution, and the mode is almost
always a code the patient already has (PRIME: 0.5 % of slots on unseen codes; bare Qwen:
9.2 %; ground truth: 56.8 %). If the correct new code is ranked 4th, generation stops at 3
and we never observe it.

This module enumerates all 357 codes and scores each one, so the full ranking is visible.

Why this is exact and cheap
---------------------------
Every code in the canonical vocabulary tokenizes to exactly **3 tokens** (letter, digit,
digit) under the Qwen2.5 tokenizer, verified over all 357, with no collisions. So:

  * summed log-probabilities are directly comparable across codes — no length normalisation
  * the prompt prefix is forwarded ONCE per patient and its KV cache is batch-expanded over
    candidates, so the marginal cost per code is 2 token positions

Scoring uses the chain rule over the 3 tokens:
    log p(code) = log p(t0 | prefix) + log p(t1 | prefix,t0) + log p(t2 | prefix,t0,t1)
The first term comes from the prefix forward's final logits; the other two from a single
batched forward of (t0, t1) against the expanded cache.
"""

from __future__ import annotations

import copy

import torch

# The line stem the model would otherwise generate. Held CONSTANT across all candidates,
# so it cannot affect their relative ranking; only the code slot varies.
DEFAULT_STEM = "- Age 70y 0d: Diagnosis ICD-10 "


def build_code_token_matrix(tokenizer, codes: list[str], leading_space: bool = False):
    """(n_codes, 3) int64 tensor of token ids. Raises if any code is not 3 tokens."""
    prefix = " " if leading_space else ""
    rows, bad = [], []
    for c in codes:
        ids = tokenizer.encode(prefix + c, add_special_tokens=False)
        if len(ids) != 3:
            bad.append((c, len(ids)))
        rows.append(ids)
    if bad:
        raise ValueError(
            f"{len(bad)} codes do not tokenize to 3 tokens (e.g. {bad[:5]}); "
            "summed log-probs would not be comparable without length normalisation"
        )
    return torch.tensor(rows, dtype=torch.long)


@torch.no_grad()
def score_codes(
    model,
    tokenizer,
    formatted_prompt: str,
    code_tokens: torch.Tensor,
    device: str = "cuda",
    stem: str = DEFAULT_STEM,
    chunk_size: int = 128,
    max_prefix_len: int = 4096,
) -> torch.Tensor:
    """Summed log-probability of each candidate code. Returns (n_codes,) float32 on CPU.

    ``formatted_prompt`` must already carry the chat template (the same string
    generate_trajectory() feeds the model); ``stem`` is appended to it so the model is
    scored at the position where the code itself appears.
    """
    n_codes = code_tokens.shape[0]
    enc = tokenizer(formatted_prompt + stem, return_tensors="pt",
                    truncation=True, max_length=max_prefix_len)
    prefix_ids = enc["input_ids"].to(device)
    L = prefix_ids.shape[1]

    out = model(input_ids=prefix_ids, use_cache=True)
    prefix_cache = out.past_key_values
    # log p(t0 | prefix) for the whole tokenizer vocab
    lp0_all = torch.log_softmax(out.logits[0, -1, :].float(), dim=-1).cpu()

    scores = torch.empty(n_codes, dtype=torch.float32)
    for start in range(0, n_codes, chunk_size):
        blk = code_tokens[start:start + chunk_size]
        B = blk.shape[0]
        blk_dev = blk.to(device)

        cache = copy.deepcopy(prefix_cache)
        cache.batch_repeat_interleave(B)
        # feed t0,t1 — their logits predict t1,t2 respectively
        step_ids = blk_dev[:, :2]
        attn = torch.ones((B, L + 2), dtype=torch.long, device=device)
        step = model(input_ids=step_ids, attention_mask=attn,
                     past_key_values=cache, use_cache=False)
        lg = torch.log_softmax(step.logits.float(), dim=-1)      # (B, 2, V)

        s = lp0_all[blk[:, 0]].clone()                            # log p(t0)
        s += lg[torch.arange(B, device=device), 0, blk_dev[:, 1]].cpu()   # log p(t1 | t0)
        s += lg[torch.arange(B, device=device), 1, blk_dev[:, 2]].cpu()   # log p(t2 | t0,t1)
        scores[start:start + B] = s

        del cache, step, lg
    return scores


def rank_of(scores: torch.Tensor, codes: list[str], wanted: set[str]) -> dict[str, int]:
    """1-indexed rank of each wanted code under ``scores`` (descending)."""
    order = torch.argsort(scores, descending=True).tolist()
    pos = {codes[j]: i + 1 for i, j in enumerate(order)}
    return {c: pos[c] for c in wanted if c in pos}


def topk_codes(scores: torch.Tensor, codes: list[str], k: int,
               exclude: set[str] | None = None) -> list[str]:
    """Top-k codes by score, optionally excluding a set (e.g. the patient's history)."""
    order = torch.argsort(scores, descending=True).tolist()
    out = []
    for j in order:
        c = codes[j]
        if exclude and c in exclude:
            continue
        out.append(c)
        if len(out) >= k:
            break
    return out


__all__ = ["DEFAULT_STEM", "build_code_token_matrix", "score_codes", "rank_of", "topk_codes"]
