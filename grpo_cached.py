"""GRPOTrainer with KV cache prefix sharing for faster log-prob computation.

Subclasses the base GRPOTrainer and overrides _batched_log_probs to compute
the prompt's KV cache once and reuse it across k completions, avoiding
redundant computation of the long prompt prefix.
"""

import os
import sys
from pathlib import Path

# Ensure tinylora is importable (same path setup as train.py)
_TINYLORA_ROOT = Path(
    os.environ.get("TINYLORA_ROOT", str(Path(__file__).resolve().parent / "third_party" / "tinylora"))
)
if str(_TINYLORA_ROOT) not in sys.path:
    sys.path.append(str(_TINYLORA_ROOT))

import torch
import torch.nn.functional as F
from grpo import GRPOTrainer


class CachedGRPOTrainer(GRPOTrainer):
    """GRPO trainer with KV cache prefix sharing in log-prob computation."""

    def _batched_log_probs(
        self,
        model,
        prompts: list[str],
        completions: list[list[str]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute log probs with KV cache prefix sharing.

        For each prompt, computes the prompt KV cache once, then reuses it
        for each of the k completions. This avoids recomputing the prompt
        (often 500-2000 tokens) for every completion.

        Returns:
            Tuple of (log_probs, token_counts), both shape (batch_size, k).
        """
        batch_size = len(prompts)
        log_probs = torch.zeros(batch_size, self.k, device=self.device)
        token_counts = torch.zeros(batch_size, self.k, dtype=torch.float32, device=self.device)

        for i, prompt in enumerate(prompts):
            # Tokenize prompt once
            prompt_text = self._format_prompt(prompt)
            prompt_inputs = self.tokenizer(
                prompt_text,
                return_tensors="pt",
                truncation=True,
                max_length=2048,
            ).to(self.device)
            prompt_ids = prompt_inputs["input_ids"]          # (1, prompt_len)
            prompt_mask = prompt_inputs["attention_mask"]     # (1, prompt_len)
            prompt_len = prompt_ids.shape[1]

            # Compute prompt KV cache once (no grad since this is shared)
            with torch.no_grad():
                prompt_out = model(
                    input_ids=prompt_ids,
                    attention_mask=prompt_mask,
                    use_cache=True,
                )
            cached_kv = prompt_out.past_key_values
            # Last prompt logit predicts first completion token
            last_prompt_logit = prompt_out.logits[:, -1:, :]  # (1, 1, vocab)

            # Process each completion using cached KV
            for j in range(self.k):
                full_text, _ = self._format_prompt_completion(prompt, completions[i][j])
                full_tokens = self.tokenizer(
                    full_text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=2048,
                ).to(self.device)

                full_ids = full_tokens["input_ids"][0]       # (full_len,)
                full_len = full_ids.shape[0]

                if full_len <= prompt_len:
                    continue

                comp_ids = full_ids[prompt_len:]              # (comp_len,)
                comp_len = comp_ids.shape[0]

                # Attention mask covers prompt (cached) + completion
                comp_mask = torch.ones(1, comp_len, dtype=torch.long, device=self.device)
                full_mask = torch.cat([prompt_mask, comp_mask], dim=1)

                # Forward only completion tokens, reusing prompt KV cache
                comp_out = model(
                    input_ids=comp_ids.unsqueeze(0),
                    attention_mask=full_mask,
                    past_key_values=cached_kv,
                    use_cache=False,
                )
                comp_logits = comp_out.logits  # (1, comp_len, vocab)

                # last_prompt_logit predicts comp_ids[0],
                # comp_logits[:, t, :] predicts comp_ids[t+1]
                all_logits = torch.cat(
                    [last_prompt_logit, comp_logits[:, :-1, :]], dim=1
                )  # (1, comp_len, vocab)

                token_log_probs = F.log_softmax(all_logits[0], dim=-1)
                selected = token_log_probs.gather(1, comp_ids.unsqueeze(1)).squeeze(1)
                log_probs[i, j] = selected.mean()
                token_counts[i, j] = comp_len

        return log_probs, token_counts
