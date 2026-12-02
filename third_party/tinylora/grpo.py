"""GRPO (Group Relative Policy Optimization) for next-event prediction.

Implements the GRPO algorithm adapted for clinical event prediction with TinyLoRA.
"""

import os
import re
import torch
import torch.nn.functional as F
import numpy as np
from typing import Optional, Callable
from dataclasses import dataclass


@dataclass
class GRPOBatchResult:
    """Results from a single GRPO training step."""
    loss: float
    mean_reward: float
    mean_advantage: float
    exact_match_rate: float
    chapter_match_rate: float
    format_parse_rate: float
    completions: list[list[str]] = None
    target_labels: list[str] = None
    skipped: bool = False


def parse_generated_event(text: str) -> tuple[str, str, str]:
    """Parse a generated event string into (type, code_system, code).

    Examples:
        "Diagnosis ICD-10 I25" -> ("diagnosis", "10", "I25")
        "Drug Furosemide" -> ("drug", "", "Furosemide")
        "Procedure ICD-9 549" -> ("procedure", "9", "549")
    """
    text = text.strip()

    if text.startswith("Diagnosis ICD-"):
        rest = text[len("Diagnosis ICD-"):]
        # rest is like "10 I25" or "9 401"
        parts = rest.split(" ", 1)
        if len(parts) == 2:
            return ("diagnosis", parts[0], parts[1].strip())
        return ("diagnosis", "", rest)
    elif text.startswith("Drug "):
        return ("drug", "", text[5:].strip())
    elif text.startswith("Procedure ICD-"):
        rest = text[len("Procedure ICD-"):]
        parts = rest.split(" ", 1)
        if len(parts) == 2:
            return ("procedure", parts[0], parts[1].strip())
        return ("procedure", "", rest)

    return ("unknown", "", text)


def label_to_components(label: str) -> tuple[str, str, str]:
    """Convert a raw Delphi label to (type, code_system, code).

    Handles Delphi two-level prefix convention (obs_dx_10_I25, tx_drug_Furosemide, etc.).

    Examples:
        "obs_dx_10_I25" -> ("diagnosis", "10", "I25")
        "tx_drug_Furosemide" -> ("drug", "", "Furosemide")
        "tx_proc_9_549" -> ("procedure", "9", "549")
    """
    from data.prepare_mimic_text import _strip_delphi_prefix
    inner = _strip_delphi_prefix(label)
    if inner.startswith("dx_"):
        parts = inner.split("_", 2)
        return ("diagnosis", parts[1], parts[2])
    elif inner.startswith("proc_"):
        parts = inner.split("_", 2)
        return ("procedure", parts[1], parts[2])
    elif inner.startswith("drug_"):
        return ("drug", "", inner[5:])
    return ("unknown", "", label)


def get_icd_chapter(code: str) -> str:
    """Extract the ICD-10 chapter letter from a code. Returns '' for non-ICD-10."""
    if code and code[0].isalpha():
        return code[0].upper()
    return ""


def _code_prefix_match(gen_code: str, act_code: str) -> int:
    """Return the length of the longest common prefix between two codes."""
    n = min(len(gen_code), len(act_code))
    for i in range(n):
        if gen_code[i] != act_code[i]:
            return i
    return n


def compute_reward(generated_text: str, actual_label: str) -> float:
    """Compute shaped reward for a generated event prediction vs ground truth.

    ICD codes (diagnosis/procedure) are truncated to 3 characters for comparison,
    grouping related conditions (e.g., I2510 → I25).

    Returns:
        0.0   — unparseable (gen_type == "unknown")
        0.1   — parseable format, wrong event type
        0.2   — correct event type, wrong code system
        0.25  — correct type + code system, no code overlap
        0.5   — same ICD chapter (1-char prefix match)
        0.75  — 2-char code prefix match
        1.0   — exact match (3-char ICD code or exact drug name)
    """
    gen_type, gen_sys, gen_code = parse_generated_event(generated_text)
    act_type, act_sys, act_code = label_to_components(actual_label)

    # Unparseable generation
    if gen_type == "unknown":
        return 0.0

    # Wrong event type
    if gen_type != act_type:
        return 0.1

    # Truncate ICD codes to 3 characters for diagnosis/procedure
    if gen_type in ("diagnosis", "procedure") and gen_sys:
        gen_code = gen_code[:3]
    if act_type in ("diagnosis", "procedure") and act_sys:
        act_code = act_code[:3]

    # Exact match (type + code system + truncated code, or exact drug name)
    if gen_sys == act_sys and gen_code == act_code:
        return 1.0

    # Correct type, wrong code system
    if gen_sys != act_sys:
        return 0.2

    # Correct type + code system — grade by prefix overlap
    prefix_len = _code_prefix_match(gen_code, act_code)

    if prefix_len >= 2:
        return 0.75
    if prefix_len >= 1:
        return 0.5

    return 0.25


def compute_mortality_reward(generated_text: str, actual_label: int) -> float:
    """Compute reward for a mortality prediction.

    Args:
        generated_text: Model's generated text (should be "Yes" or "No").
        actual_label: Ground truth (1 = died, 0 = alive).

    Returns:
        1.0 if correct, 0.1 if parseable but wrong, 0.0 if unparseable.
    """
    # Extract first word, lowercase, strip punctuation
    text = generated_text.strip().split()[0].lower().rstrip(".,!?;:") if generated_text.strip() else ""

    if text in ("yes", "y"):
        predicted = 1
    elif text in ("no", "n"):
        predicted = 0
    else:
        return 0.0  # unparseable

    return 1.0 if predicted == actual_label else 0.1


# ---------------------------------------------------------------------------
# Mortality probability (continuous) reward
# ---------------------------------------------------------------------------

def parse_mortality_prob(text: str) -> float:
    """Extract a probability (0-100) from generated text. Returns -1.0 if unparseable."""
    text = text.strip()
    match = re.search(r'\d+\.?\d*', text)
    if match is None:
        return -1.0
    value = float(match.group())
    if value > 100:
        return -1.0
    return value


def compute_mortality_prob_reward(generated_text: str, actual_label: int) -> float:
    """Brier-score-based reward. actual_label: 1=died, 0=alive."""
    prob = parse_mortality_prob(generated_text)
    if prob < 0:
        return 0.0
    p = prob / 100.0  # normalize to [0, 1]
    return 1.0 - (p - actual_label) ** 2


# ---------------------------------------------------------------------------
# Time-horizon (ordinal bucket) reward
# ---------------------------------------------------------------------------
_TIME_HORIZON_PATTERNS = [
    # bucket 0: dies within 3 months (0-90 days)
    (0, ["dies within 3 month", "within 3 month", "<3 month", "less than 3 month"]),
    # bucket 1: dies within 1 year (91-365 days)
    (1, ["dies within 1 year", "within 1 year", "within a year", "<1 year", "less than 1 year"]),
    # bucket 2: survives over 1 year (>365 / alive)
    (2, ["survives over 1 year", "over 1 year", ">1 year", "more than 1 year", "survives"]),
]

# Ordinal reward table: reward_for_distance[distance]
_ORDINAL_REWARDS = [1.0, 0.5, 0.2]


def parse_time_horizon(text: str) -> int:
    """Parse generated text into a time-horizon bucket index (0-2), or -1 if unparseable."""
    text_lower = text.strip().lower()
    for bucket, patterns in _TIME_HORIZON_PATTERNS:
        for pattern in patterns:
            if pattern in text_lower:
                return bucket
    return -1


def compute_time_horizon_reward(generated_text: str, actual_bucket: int) -> float:
    """Compute ordinal-shaped reward for time-horizon prediction.

    Args:
        generated_text: Model's generated text.
        actual_bucket: Ground truth bucket index (0-2).

    Returns:
        1.0 exact match, 0.5 off-by-1, 0.2 off-by-2, 0.0 unparseable.
    """
    predicted_bucket = parse_time_horizon(generated_text)
    if predicted_bucket < 0:
        return 0.0
    distance = abs(predicted_bucket - actual_bucket)
    return _ORDINAL_REWARDS[distance]


def compute_group_advantages(
    rewards: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute group-relative advantages: A_i = (R_i - mean(R)) / (std(R) + eps).

    Args:
        rewards: Tensor of shape (batch_size, k) with rewards per completion.
        eps: Small constant for numerical stability.

    Returns:
        Advantages tensor of same shape.
    """
    mean_r = rewards.mean(dim=1, keepdim=True)
    std_r = rewards.std(dim=1, keepdim=True)
    advantages = (rewards - mean_r) / (std_r + eps)
    return advantages


class GRPOTrainer:
    """GRPO trainer for next-event prediction with TinyLoRA adapters."""

    def __init__(
        self,
        model,
        tokenizer,
        ref_model=None,
        k: int = 4,
        beta: float = 0.0,
        eps: float = 1e-8,
        max_gen_tokens: int = 32,
        temperature: float = 0.7,
        device: str = "cuda",
        max_grad_norm: float | None = None,
        multiline: bool = False,
    ):
        """
        Args:
            model: The TinyLoRA-adapted model (or its base_model for generation).
            tokenizer: HuggingFace tokenizer.
            ref_model: Frozen reference model for KL penalty (optional).
            k: Number of completions per prompt.
            beta: KL penalty coefficient.
            eps: Epsilon for advantage normalization.
            max_gen_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            device: Device to run on.
            max_grad_norm: Max gradient norm for clipping (None = disabled).
            multiline: If True, keep full generated text instead of first line only.
        """
        self.model = model
        self.tokenizer = tokenizer
        self.ref_model = ref_model
        self.k = k
        self.beta = beta
        self.eps = eps
        self.max_gen_tokens = max_gen_tokens
        self.temperature = temperature
        self.device = device
        self.max_grad_norm = max_grad_norm
        self.multiline = multiline

        # Moving average baseline for advantage computation
        self._reward_baseline = 0.0
        self._baseline_momentum = 0.1

        # Check if tokenizer has a chat template (instruction-tuned models)
        self._has_chat_template = hasattr(tokenizer, "chat_template") and tokenizer.chat_template is not None

    def _format_prompt(self, prompt: str) -> str:
        """Wrap prompt in chat template if the tokenizer has one."""
        if self._has_chat_template:
            messages = [{"role": "user", "content": prompt}]
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return prompt

    def _format_prompt_completion(self, prompt: str, completion: str) -> tuple[str, str]:
        """Return (full_text, prompt_text) wrapped in chat template if available."""
        if self._has_chat_template:
            prompt_text = self._format_prompt(prompt)
            messages = [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": completion},
            ]
            full_text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            return full_text, prompt_text
        return prompt + "\n" + completion, prompt

    @torch.no_grad()
    def generate_completions(
        self,
        prompts: list[str],
    ) -> list[list[str]]:
        """Generate k completions for each prompt.

        Processes one prompt at a time (k sequences per call) to limit GPU memory.

        Args:
            prompts: List of text prompts.

        Returns:
            List of lists: completions[i][j] is the j-th completion for prompt i.
        """
        all_completions = []

        for prompt in prompts:
            formatted_prompt = self._format_prompt(prompt)
            inputs = self.tokenizer(
                formatted_prompt,
                return_tensors="pt",
                truncation=True,
                max_length=2048,
            ).to(self.device)

            prompt_len = inputs["input_ids"].shape[1]

            # Generate k completions for this prompt
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_gen_tokens,
                do_sample=True,
                temperature=self.temperature,
                num_return_sequences=self.k,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )

            completions = []
            for seq in outputs:
                gen_tokens = seq[prompt_len:]
                text = self.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
                if self.multiline:
                    completions.append(text)
                else:
                    first_line = text.split("\n")[0].strip()
                    completions.append(first_line)

            all_completions.append(completions)

        return all_completions

    def _batched_log_probs(
        self,
        model,
        prompts: list[str],
        completions: list[list[str]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute log probs of completions under a given model (batched per prompt).

        For each prompt, batches all k completions into a single forward pass.
        Returns sum of per-token log-probs (not mean) along with token counts
        so the caller can normalize by total tokens across the batch.

        Args:
            model: The model to compute log probs with.
            prompts: List of prompt strings.
            completions: completions[i][j] = j-th completion for i-th prompt.

        Returns:
            Tuple of:
              - log_probs: Tensor of shape (batch_size, k) with summed log probs.
              - token_counts: Tensor of shape (batch_size, k) with completion token counts.
        """
        batch_size = len(prompts)
        # Collect log probs in a list to build the computation graph properly.
        # Using in-place assignment on a leaf tensor can break autograd when
        # some slots are skipped (empty completions).
        log_prob_list = []
        token_count_list = []

        for i, prompt in enumerate(prompts):
            # Build all k full texts for this prompt
            full_texts = []
            for j in range(self.k):
                full_text, prompt_text = self._format_prompt_completion(prompt, completions[i][j])
                full_texts.append(full_text)

            # Get prompt length (same for all k since they share the same prompt)
            prompt_inputs = self.tokenizer(
                prompt_text,
                return_tensors="pt",
                truncation=True,
                max_length=2048,
            ).to(self.device)
            prompt_len = prompt_inputs["input_ids"].shape[1]

            # Tokenize all k full texts together with right-padding
            inputs = self.tokenizer(
                full_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2048,
            ).to(self.device)

            input_ids = inputs["input_ids"]       # (k, seq_len)
            attention_mask = inputs["attention_mask"]  # (k, seq_len)

            # Single forward pass for all k completions
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            logits = outputs.logits  # (k, seq_len, vocab_size)

            # Extract log probs for each completion
            row_lps = []
            row_tcs = []
            for j in range(self.k):
                # Actual sequence length (excluding padding)
                seq_len_j = attention_mask[j].sum().item()

                if seq_len_j <= prompt_len:
                    # Empty completion — use a zero that's connected to the
                    # computation graph via logits so gradients still flow.
                    row_lps.append(logits[j, 0, 0] * 0.0)
                    row_tcs.append(0)
                    continue

                # Shift: logits[t] predicts token[t+1]
                completion_logits = logits[j, prompt_len - 1 : seq_len_j - 1, :]  # (comp_len, vocab)
                completion_ids = input_ids[j, prompt_len : seq_len_j]  # (comp_len,)

                token_log_probs = F.log_softmax(completion_logits, dim=-1)
                selected_log_probs = token_log_probs.gather(
                    1, completion_ids.unsqueeze(1)
                ).squeeze(1)

                row_lps.append(selected_log_probs.mean())
                row_tcs.append(len(completion_ids))

            log_prob_list.append(torch.stack(row_lps))
            token_count_list.append(row_tcs)

        log_probs = torch.stack(log_prob_list)
        token_counts = torch.tensor(token_count_list, dtype=torch.float32, device=self.device)
        return log_probs, token_counts

    def compute_log_probs(
        self,
        prompts: list[str],
        completions: list[list[str]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute log probabilities of completions under current policy (batched).

        Args:
            prompts: List of prompt strings.
            completions: completions[i][j] = j-th completion for i-th prompt.

        Returns:
            Tuple of:
              - log_probs: Tensor of shape (batch_size, k) with summed log probs.
              - token_counts: Tensor of shape (batch_size, k) with completion token counts.
        """
        return self._batched_log_probs(self.model, prompts, completions)

    def compute_ref_log_probs(
        self,
        prompts: list[str],
        completions: list[list[str]],
    ) -> torch.Tensor:
        """Compute log probs under the frozen reference model (batched)."""
        if self.ref_model is None:
            return torch.zeros(len(prompts), self.k, device=self.device)

        with torch.no_grad():
            log_probs, _ = self._batched_log_probs(self.ref_model, prompts, completions)
            return log_probs

    def train_step(
        self,
        prompts: list[str],
        target_labels,
        optimizer: torch.optim.Optimizer,
        reward_fn=None,
        should_apply_fn: Optional[Callable[["GRPOBatchResult"], bool]] = None,
        defer_optimizer_step: bool = False,
    ) -> GRPOBatchResult:
        """Execute one GRPO training step.

        Args:
            prompts: List of patient history prompts.
            target_labels: List of ground-truth labels (format depends on task).
            optimizer: Optimizer over TinyLoRA v parameters.
            reward_fn: Reward function(generated_text, label) -> float.
                       Defaults to compute_reward (next-event prediction).

        Returns:
            GRPOBatchResult with metrics for this step.
        """
        if reward_fn is None:
            reward_fn = compute_reward

        batch_size = len(prompts)

        # Step 1: Generate k completions per prompt (no grad)
        self.model.eval()
        with torch.no_grad():
            completions = self.generate_completions(prompts)
        self.model.train()

        # Step 2: Compute rewards
        rewards = torch.zeros(batch_size, self.k, device=self.device)
        exact_matches = 0
        chapter_matches = 0
        format_parses = 0
        total_comps = batch_size * self.k

        for i in range(batch_size):
            for j in range(self.k):
                r = reward_fn(completions[i][j], target_labels[i])
                rewards[i, j] = r
                if r == 1.0:
                    exact_matches += 1
                if r >= 0.5:
                    chapter_matches += 1
                if r >= 0.1:
                    format_parses += 1

        # Step 3: Compute advantages (batch-level normalization, like TRL)
        # Normalize across the entire batch (all prompts × all k completions).
        # This preserves cross-prompt difficulty signal that per-group methods lose.
        flat_rewards = rewards.reshape(-1)
        # GRPO_ADV_NORM=group: standard GRPO, advantages normalized within each prompt's
        # k completions (compares samples for the SAME patient; removes patient difficulty).
        # Default (unset / "batch") keeps the original batch-level normalization.
        if os.environ.get("GRPO_ADV_NORM", "batch") == "group":
            _mu = rewards.mean(dim=1, keepdim=True)
            _sd = rewards.std(dim=1, keepdim=True)
            advantages = (rewards - _mu) / (_sd + self.eps)
        else:
            advantages = (rewards - flat_rewards.mean()) / (flat_rewards.std() + self.eps)

        # Step 4: Compute log probs of completions under current policy
        log_probs, token_counts = self.compute_log_probs(prompts, completions)

        # Step 5: Policy gradient loss
        # L = -mean(A_i * mean_log_prob_i) — standard RLHF formulation
        pg_loss = -(advantages * log_probs).mean()

        # Diagnostic logging (controlled by environment variable)
        if os.environ.get("GRPO_DEBUG"):
            reward_std_within = rewards.std(dim=1).mean().item()
            reward_std_batch = flat_rewards.std().item()
            adv_abs = advantages.abs().mean().item()
            lp_mean = log_probs.mean().item()
            # Adapter L2 norm — are parameters moving?
            v_l2 = sum(p.data.norm() ** 2 for p in self.model.trainable_parameters()) ** 0.5
            print(f"  [DEBUG] r_std_within={reward_std_within:.4f} r_std_batch={reward_std_batch:.4f} "
                  f"adv_abs={adv_abs:.4f} lp_mean={lp_mean:.4f} v_l2={v_l2:.6f}")

        # Step 6: Optional KL penalty
        total_loss = pg_loss
        if self.beta > 0 and self.ref_model is not None:
            ref_log_probs = self.compute_ref_log_probs(prompts, completions)
            kl = (log_probs - ref_log_probs).mean()
            total_loss = pg_loss + self.beta * kl

        # Build result before update so should_apply_fn can inspect it
        result = GRPOBatchResult(
            loss=total_loss.item(),
            mean_reward=rewards.mean().item(),
            mean_advantage=advantages.mean().item(),
            exact_match_rate=exact_matches / total_comps,
            chapter_match_rate=chapter_matches / total_comps,
            format_parse_rate=format_parses / total_comps,
            completions=completions,
            target_labels=target_labels,
        )

        # Step 7: Update (skip if callback vetoes)
        if should_apply_fn is not None and not should_apply_fn(result):
            optimizer.zero_grad()
            result.skipped = True
            return result

        optimizer.zero_grad()
        total_loss.backward()

        # Diagnostic: log gradient norm and reward distribution before clipping
        if os.environ.get("GRPO_DEBUG"):
            v_grad = sum(
                p.grad.norm() ** 2 for p in self.model.trainable_parameters()
                if p.grad is not None
            ) ** 0.5
            # Reward histogram: count completions in each reward bracket
            fr = flat_rewards
            hist = (f"r<0.1:{(fr < 0.1).sum().item()} "
                    f"0.1-0.3:{((fr >= 0.1) & (fr < 0.3)).sum().item()} "
                    f"0.3-0.5:{((fr >= 0.3) & (fr < 0.5)).sum().item()} "
                    f"≥0.5:{(fr >= 0.5).sum().item()}")
            print(f"  [DEBUG] v_grad={v_grad:.6f} loss={total_loss.item():.6f} | {hist}")

        if not defer_optimizer_step:
            if self.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.model.trainable_parameters(),
                    self.max_grad_norm,
                )
            optimizer.step()

        return result
