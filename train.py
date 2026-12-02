"""Main training script: TinyLoRA + GEPA + GRPO for per-cohort trajectory prediction.

Modes:
- tinylora_only: GRPO weight training with default/provided instruction
- gepa_only: evolve trajectory prompt, no weight training
- sequential: GEPA evolves prompt, then TinyLoRA GRPO with frozen prompt
- interleaved: alternating GRPO + GEPA co-evolution
"""

import os
import sys
import json
import time
import argparse
import importlib.util
import numpy as np
import torch
from pathlib import Path
from datetime import datetime

# Path setup: add tinylora to END of path for non-conflicting imports.
# Ensure local directory is always first (Delphi's prepare_mimic_text.py
# inserts Delphi at position 0 when loaded, which can shadow local modules).
_TINYLORA_ROOT = Path(
    os.environ.get("TINYLORA_ROOT", str(Path(__file__).resolve().parent / "third_party" / "tinylora"))
)
_LOCAL_DIR = str(Path(__file__).resolve().parent)
if str(_TINYLORA_ROOT) not in sys.path:
    sys.path.append(str(_TINYLORA_ROOT))
if _LOCAL_DIR not in sys.path:
    sys.path.insert(0, _LOCAL_DIR)

# Local imports (from tinylora_trajectory)
from config import TrainConfig, PRESETS
from data.prepare_trajectory import (
    MIMICTextDataset,
    build_trajectory_prompt,
    choose_cutoff,
    format_ground_truth_as_text,
    extract_patient_chapters,
    DEFAULT_TRAJECTORY_INSTRUCTION,
    DEFAULT_TRAJECTORY_INSTRUCTION_DX_ONLY,
)
from gepa_trajectory import FORMAT_BLOCK, FORMAT_BLOCK_DX_ONLY


def _v22_few_shot_prefix(traj) -> str | None:
    """Return the v22 / v25 system prompt + (optional) few-shot prefix.

    For training (GRPO/IPO/SFT), the system prompt is inlined at the top of
    the user prompt because the in-tree GRPOTrainer only supports user-role
    chat templating. Eval can use the real system role separately.

    v22 mode: system prompt + 4 few-shot examples
    v25 mode: system prompt only (no few-shot — forces GEPA to do real work)
    """
    if getattr(traj, 'use_v26_seeds', False):
        from data.prompt_v26 import SYSTEM_PROMPT_V26
        return SYSTEM_PROMPT_V26.strip()
    if getattr(traj, 'use_v25_prompt', False):
        from data.prompt_v25 import SYSTEM_PROMPT_V25, FEW_SHOT_EXAMPLES_V25
        prefix = SYSTEM_PROMPT_V25.strip()
        if FEW_SHOT_EXAMPLES_V25.strip():
            prefix += "\n\n" + FEW_SHOT_EXAMPLES_V25.strip()
        return prefix
    if not getattr(traj, 'use_v22_prompt', False):
        return None
    from data.prompt_v22 import SYSTEM_PROMPT_V22, FEW_SHOT_EXAMPLES_V22
    return SYSTEM_PROMPT_V22.strip() + "\n\n" + FEW_SHOT_EXAMPLES_V22.strip()
from rewards import (
    compute_trajectory_reward,
    compute_hit_rate_reward,
    compute_multigran_f1_reward,
    compute_ccsr_f1_reward,
    compute_prefix2_f1_reward,
    compute_cohort_distribution_reward,
    compute_cohort_enrichment_bonus,
    compute_code_enrichment,
    patient_specificity_score,
    _get_cohort_top_chapters,
    extract_patient_history_chapter_set,
    _get_diagnosis_chapter,
    parse_trajectory_output,
)
from evaluate import evaluate_trajectory, print_eval_summary
from gepa_trajectory import TrajectoryGEPAOptimizer

# Import from tinylora (parent project) — non-conflicting names
from tinylora import TinyLoRAModel
from grpo import GRPOTrainer
from grpo_cached import CachedGRPOTrainer


def _import_from_file(name, filepath):
    """Import a module from an explicit file path."""
    spec = importlib.util.spec_from_file_location(name, str(filepath))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# data.cohorts and data.prepare_mimic_text conflict with local data/ package.
# Pre-register tinylora's data.prepare_mimic_text in sys.modules so that when
# cohorts.py does `from data.prepare_mimic_text import ...`, it finds it.
_mimic_text_mod = _import_from_file(
    "data.prepare_mimic_text",
    _TINYLORA_ROOT / "data" / "prepare_mimic_text.py",
)
sys.modules["data.prepare_mimic_text"] = _mimic_text_mod

_cohorts_mod = _import_from_file(
    "data.cohorts", _TINYLORA_ROOT / "data" / "cohorts.py"
)
sys.modules["data.cohorts"] = _cohorts_mod

assign_cohorts = _cohorts_mod.assign_cohorts
get_cohort_split = _cohorts_mod.get_cohort_split
print_cohort_summary = _cohorts_mod.print_cohort_summary

# Re-ensure local dir is at front of sys.path (loading prepare_mimic_text.py
# inserts Delphi's dir at position 0, which can shadow our local modules)
if sys.path[0] != _LOCAL_DIR:
    if _LOCAL_DIR in sys.path:
        sys.path.remove(_LOCAL_DIR)
    sys.path.insert(0, _LOCAL_DIR)


def _make_profile_fn(traj):
    """Return the profile builder for prompt injection.

    Default is the legacy chapter summary (extract_patient_chapters).  With
    traj.tag_code_status the status-tagged profile is used instead, and the SAME
    function is handed to GEPA via profile_builder= so evolution, training and
    evaluation all see one prompt format (they historically did not).
    """
    if not getattr(traj, "tag_code_status", False):
        return None
    from hypernetwork import build_patient_profile
    window = int(getattr(traj, "status_window_days", 365))

    def _fn(pdata, labels, cutoff_idx):
        return build_patient_profile(pdata, labels, cutoff_idx,
                                     tag_code_status=True, active_window_days=window)
    return _fn


def load_base_model(config: TrainConfig):
    """Load the base LLM with optional 4-bit quantization."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # MODEL_DTYPE env override — e.g. bfloat16 for models that overflow in fp16
    # (Gemma/GPT-OSS produce inf/nan logits in fp16). Default keeps fp16.
    import os as _os
    _dt = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    model_kwargs = {
        "torch_dtype": _dt.get(_os.environ.get("MODEL_DTYPE", "float16"), torch.float16),
        "device_map": "auto",
    }

    if config.load_in_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        model_kwargs["quantization_config"] = quant_config

    model = AutoModelForCausalLM.from_pretrained(config.model_name, **model_kwargs)
    model.eval()

    return model, tokenizer


def _compute_cohort_chapter_distribution(
    patient_indices: list[int],
    dataset,
    labels: list[str],
    event_types: set[str] | None = None,
    max_patients: int = 500,
) -> dict[str, float]:
    """Compute the ICD chapter probability distribution for a cohort.

    Scans patient events to count how often each ICD chapter appears,
    then normalizes to probabilities. Used as the target distribution
    for the cohort-distribution reward component.

    Args:
        patient_indices: List of patient indices in the cohort.
        dataset: MIMICTextDataset.
        labels: Event label list.
        event_types: If set, only count events of these types.
        max_patients: Cap on patients to scan (for speed).

    Returns:
        Dict mapping ICD chapter letter -> probability.
    """
    from collections import Counter
    from data.prepare_trajectory import parse_event_label
    from rewards import _get_diagnosis_chapter

    chapter_counts = Counter()
    n_scanned = 0
    for pidx in patient_indices[:max_patients]:
        pdata = dataset.get_patient_data(int(pidx))
        for row in pdata:
            token_id = int(row[2])
            if token_id < 0 or token_id >= len(labels):
                continue
            label = labels[token_id]
            if label in ("Padding", "No event"):
                continue
            parsed = parse_event_label(label)
            etype = parsed["type"]
            if event_types and etype not in event_types:
                continue
            code = parsed.get("code", parsed.get("name", ""))
            version = parsed.get("version", "")
            ch = _get_diagnosis_chapter(code, version)
            if ch:
                chapter_counts[ch] += 1
        n_scanned += 1

    total = sum(chapter_counts.values())
    if total == 0:
        return {}
    return {ch: cnt / total for ch, cnt in chapter_counts.items()}


def _make_trajectory_reward_fn(
    ground_truth_map, traj_config, event_types=None,
    cohort_chapter_probs=None,
    cohort_enrichment=None,
    steep_override=None,
    exact_override=False,
    use_hit_rate_reward=False,
    use_multigran_f1_reward=False,
    residual_reference_map=None,   # v43: per-patient GEPA-only top-K codes
    residual_novel_weight=1.5,
    residual_overlap_weight=0.3,
):
    """Create a reward function compatible with GRPOTrainer.train_step().

    GRPOTrainer calls reward_fn(generated_text, label) for each completion.
    For trajectory, the label is a patient index key, and we look up the
    ground truth events from the map.

    Reward = (1 - w_distrib - w_enrich) * graded_match
             + w_distrib * cohort_distribution
             + w_enrich * cohort_enrichment_bonus

    Args:
        steep_override: If not None, overrides traj_config.use_steep_reward.
            Use False for GRPO training (steep kills gradient signal).
        cohort_enrichment: Dict mapping 3-char ICD-10 code -> enrichment score.
            Pre-computed via compute_code_enrichment().
        use_hit_rate_reward: If True, use the v22 multi-granularity Hit Rate
            reward instead of the graded F1 reward. Equal-weight average of
            hit rates at chapter, ccsr_body, clinical_group, and code levels.
    """
    w_distrib = getattr(traj_config, 'cohort_distrib_weight', 0.0)
    w_enrich = getattr(traj_config, 'cohort_enrichment_weight', 0.0)
    use_distrib = w_distrib > 0 and cohort_chapter_probs is not None
    use_enrich = w_enrich > 0 and cohort_enrichment is not None
    steep = steep_override if steep_override is not None else getattr(traj_config, 'use_steep_reward', False)

    w_graded = max(0.0, 1.0 - w_distrib - w_enrich)

    use_ccsr_f1 = getattr(traj_config, 'use_ccsr_f1_reward', False)
    use_prefix2_f1 = getattr(traj_config, 'use_prefix2_f1_reward', False)

    def reward_fn(generated_text, patient_key):
        gt_events = ground_truth_map.get(patient_key, [])

        # v30: 2-char prefix F1 (harder than CCSR, denser than Code F1)
        if use_prefix2_f1:
            return compute_prefix2_f1_reward(
                generated_text, gt_events,
                event_types=event_types,
            )

        # v26: CCSR body system F1 (single clean metric)
        if use_ccsr_f1:
            return compute_ccsr_f1_reward(
                generated_text, gt_events,
                event_types=event_types,
            )

        # v24: continuous multi-granularity F1 reward (precision-aware)
        if use_multigran_f1_reward:
            return compute_multigran_f1_reward(
                generated_text, gt_events,
                event_types=event_types,
            )

        # v22: multi-granularity Hit Rate reward (equal weights at 4 levels)
        if use_hit_rate_reward:
            return compute_hit_rate_reward(
                generated_text, gt_events,
                event_types=event_types,
            )

        if exact_override:
            from rewards import compute_exact_code_reward
            return compute_exact_code_reward(
                generated_text, gt_events,
                event_types=event_types,
            )

        # v43: residual-match reward — train adapter on what GEPA-only misses
        if residual_reference_map is not None:
            from rewards import compute_residual_match_reward
            # patient_key looks like "p123_c45"; extract pidx for lookup
            try:
                pidx_str = patient_key.split("_")[0][1:]
                pidx = int(pidx_str)
            except (IndexError, ValueError):
                pidx = -1
            ref_codes = residual_reference_map.get(pidx, [])
            return compute_residual_match_reward(
                generated_text, gt_events, ref_codes,
                novel_weight=residual_novel_weight,
                overlap_weight=residual_overlap_weight,
                event_types=event_types,
                use_ranked_parser=getattr(traj_config, 'use_ranked_parser', False),
            )

        if getattr(traj_config, 'use_dcg_reward', False):
            from rewards import compute_dcg_rank_reward
            return compute_dcg_rank_reward(
                generated_text, gt_events,
                event_types=event_types,
                max_rank=getattr(traj_config, 'dcg_max_rank', 5),
            )

        if getattr(traj_config, 'use_rankw_reward', False):
            from rewards import compute_rank_weighted_reward
            return compute_rank_weighted_reward(
                generated_text, gt_events,
                event_types=event_types,
                weights=getattr(traj_config, 'rankw_weights', (1.0, 0.3, 0.1)),
            )

        _ranked = getattr(traj_config, 'use_ranked_parser', False)
        graded = compute_trajectory_reward(
            generated_text, gt_events,
            tau=traj_config.timing_tau,
            weights=traj_config.reward_weights,
            event_types=event_types,
            steep=steep,
            ranked=_ranked,
            ranked_top_k=getattr(traj_config, 'ranked_top_k', 3),
        )
        if not use_distrib and not use_enrich:
            return graded

        reward = w_graded * graded
        if use_distrib:
            distrib = compute_cohort_distribution_reward(
                generated_text, cohort_chapter_probs,
                event_types=event_types,
            )
            reward += w_distrib * distrib
        if use_enrich:
            enrich = compute_cohort_enrichment_bonus(
                generated_text, cohort_enrichment,
                event_types=event_types,
            )
            reward += w_enrich * enrich
        return reward

    return reward_fn


def _compute_gepa_baselines(
    base_model,
    tokenizer,
    valid_train: list[int],
    dataset,
    config: TrainConfig,
    instruction: str,
    clinical_guidance: str,
    event_types: set[str] | None = None,
    input_event_types: set[str] | None = None,
    device: str = "cuda",
) -> dict[int, float]:
    """Compute GEPA-only baseline scores for each training patient.

    Temporarily removes the adapter (if any), generates K completions per patient
    using GEPA guidance only, and returns mean graded match per patient index.

    Args:
        base_model: The base LLM (adapter will be temporarily disabled).
        tokenizer: Tokenizer.
        valid_train: List of valid training patient indices.
        dataset: MIMICTextDataset.
        config: Training configuration.
        instruction: Full instruction text (with format block).
        clinical_guidance: GEPA-evolved clinical guidance.
        event_types: Event types to filter predictions.
        input_event_types: Event types to include in history.
        device: Device string.

    Returns:
        Dict mapping patient_idx -> mean graded match score (float).
    """
    traj = config.trajectory
    baseline_k = getattr(traj, 'baseline_k', 4)
    max_patients = getattr(traj, 'baseline_max_patients', 2000)

    patients_to_eval = valid_train[:max_patients]
    n_patients = len(patients_to_eval)

    print(f"\n  [Phase 2.5] Computing GEPA-only baselines...")
    print(f"    Patients: {n_patients}, K={baseline_k} generations each")

    rng = np.random.default_rng(config.seed + 777)  # deterministic but different from training
    gt_types = set(event_types) if event_types else None

    # Put model in eval mode for inference
    base_model.eval()

    baseline_scores = {}
    t0 = time.time()

    # Process in mini-batches for efficiency
    batch_size = 4  # smaller than training batch — no log-probs needed
    for batch_start in range(0, n_patients, batch_size):
        batch_patients = patients_to_eval[batch_start:batch_start + batch_size]

        for pidx in batch_patients:
            pdata = dataset.get_patient_data(int(pidx))
            cutoff = choose_cutoff(
                pdata,
                min_history=traj.min_history,
                min_future=traj.min_future,
                rng=rng,
                gt_event_types=gt_types,
                labels=dataset.labels,
                n_predict=traj.n_predict,
            )
            if cutoff is None:
                continue

            use_chapters = getattr(traj, 'use_patient_chapters', True)
            chapter_summary = None
            if use_chapters:
                _pf = _make_profile_fn(traj)
                chapter_summary = (_pf(pdata, dataset.labels, cutoff) if _pf
                                   else extract_patient_chapters(pdata, dataset.labels, cutoff)) or None

            prompt, gt_events = build_trajectory_prompt(
                pdata, dataset.labels, cutoff,
                n_predict=traj.n_predict,
                max_events=traj.max_events,
                instruction=instruction,
                input_event_types=input_event_types,
                gt_event_types=event_types,
                clinical_guidance=clinical_guidance or None,
                patient_chapter_summary=chapter_summary,
                few_shot_prefix=_v22_few_shot_prefix(traj),
                use_nl_expansion=getattr(traj, 'use_nl_expansion', False),
                use_age_prefix=getattr(traj, 'use_age_prefix', True),
            )

            if not gt_events:
                continue

            # Generate K completions in one call and score each
            scores = []
            messages = [{"role": "user", "content": prompt}]
            input_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
            input_ids = tokenizer.encode(input_text, return_tensors="pt").to(device)

            with torch.no_grad():
                output_ids = base_model.generate(
                    input_ids,
                    max_new_tokens=config.grpo.max_gen_tokens,
                    temperature=1.0,
                    do_sample=True,
                    num_return_sequences=baseline_k,
                    pad_token_id=tokenizer.pad_token_id,
                )
                prompt_len = input_ids.shape[1]
                for seq in output_ids:
                    gen_ids = seq[prompt_len:]
                    gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)

                    score = compute_trajectory_reward(
                        gen_text, gt_events,
                        tau=traj.timing_tau,
                        weights=traj.reward_weights,
                        event_types=event_types,
                    )
                    scores.append(score)

            baseline_scores[int(pidx)] = float(np.mean(scores))

        # Progress logging
        n_done = min(batch_start + batch_size, n_patients)
        if n_done % 100 < batch_size or n_done == n_patients:
            elapsed = time.time() - t0
            rate = n_done / elapsed if elapsed > 0 else 0
            eta = (n_patients - n_done) / rate if rate > 0 else 0
            print(f"    Progress: {n_done}/{n_patients} patients "
                  f"({elapsed:.0f}s elapsed, ~{eta:.0f}s remaining)")

    elapsed = time.time() - t0
    scores_arr = np.array(list(baseline_scores.values()))
    print(f"    Done: {len(baseline_scores)} patients in {elapsed:.0f}s")
    print(f"    Baseline scores: mean={scores_arr.mean():.4f}, "
          f"std={scores_arr.std():.4f}, "
          f"min={scores_arr.min():.4f}, max={scores_arr.max():.4f}")

    # Restore train mode
    base_model.train()
    base_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    return baseline_scores


def _make_trajectory_reward_fn_v10(
    ground_truth_map,
    traj_config,
    baseline_scores: dict[int, float],
    patient_history_chapters: dict[str, set[str]],
    cohort_top_chapters: set[str],
    event_types=None,
):
    """Create a v10 residual reward function for GRPOTrainer.

    R_v10 = clip(residual, -clip, +clip) + specificity_weight * specificity_bonus

    Where:
        residual = graded_match(adapter+GEPA) - baseline_score[patient_idx]
        specificity_bonus = |pred_chapters ∩ patient_specific| / |pred_chapters|

    Args:
        ground_truth_map: Dict mapping patient_key -> ground truth events.
        traj_config: TrajectoryConfig with v10 parameters.
        baseline_scores: Dict mapping patient_idx (int) -> mean GEPA-only score.
        patient_history_chapters: Dict mapping patient_key -> set of chapter letters.
        cohort_top_chapters: Set of top-k chapter letters for this cohort.
        event_types: Event types to filter predictions.
    """
    clip_val = getattr(traj_config, 'residual_clip', 0.5)
    spec_weight = getattr(traj_config, 'specificity_weight', 0.3)

    def reward_fn(generated_text, patient_key):
        gt_events = ground_truth_map.get(patient_key, [])

        # Compute graded match (same as standard reward)
        graded = compute_trajectory_reward(
            generated_text, gt_events,
            tau=traj_config.timing_tau,
            weights=traj_config.reward_weights,
            event_types=event_types,
        )

        # Extract patient_idx from key format "p{idx}_c{cutoff}"
        try:
            pidx = int(patient_key.split("_")[0][1:])  # "p123_c45" -> 123
        except (ValueError, IndexError):
            pidx = -1

        # Residual: improvement over GEPA-only baseline
        baseline = baseline_scores.get(pidx, graded)  # fallback to no residual
        residual = graded - baseline
        residual = max(-clip_val, min(clip_val, residual))  # clip

        # Patient specificity bonus
        hist_chapters = patient_history_chapters.get(patient_key, set())
        predicted = parse_trajectory_output(generated_text)
        if event_types:
            predicted = [p for p in predicted if p.event_type in event_types]
        spec_bonus = patient_specificity_score(
            predicted, hist_chapters, cohort_top_chapters,
        )

        return residual + spec_weight * spec_bonus

    return reward_fn


_USE_RANKED_PARSER_FOR_VETO = False   # set from config in train_cohort_trajectory


def real_parse_rate(result, use_ranked: bool | None = None) -> float:
    """Fraction of completions that actually PARSE into >=1 event.

    GRPOBatchResult.format_parse_rate is NOT a parse rate: grpo.py counts a
    completion when ``reward >= 0.1`` (grpo.py:555). That is a serviceable proxy
    for the graded reward, where a well-formed total miss still scores 0.25 and so
    clears the bar — but it is wrong for any SPARSE reward. Under the v43 residual
    reward a well-formed miss scores exactly 0.0, so ``format_parse_rate`` silently
    degrades into a HIT rate and the veto below discards well-formed steps.

    Measured: the residual sweep (job 8730917) vetoed 60/93 and 106/134 steps with
    nothing malformed. This function looks at the completions instead, so the veto
    means the same thing under every reward.
    """
    from data.prepare_trajectory import parse_trajectory_output
    ranked = _USE_RANKED_PARSER_FOR_VETO if use_ranked is None else use_ranked
    if ranked:
        from data.prepare_trajectory import parse_ranked_output as _parse
    else:
        _parse = parse_trajectory_output
    comps = getattr(result, "completions", None)
    if not comps:
        return float(getattr(result, "format_parse_rate", 0.0))
    ok = tot = 0
    for group in comps:
        for c in (group if isinstance(group, (list, tuple)) else [group]):
            tot += 1
            try:
                if _parse(c):
                    ok += 1
            except Exception:
                pass
    return ok / tot if tot else 0.0


def _parse_rate_check(result) -> bool:
    """Callback for GRPOTrainer.train_step: veto updates only on real malformation.

    Uses real_parse_rate (completions), not result.format_parse_rate (reward
    threshold), so the veto behaves identically under graded and sparse rewards.
    """
    return real_parse_rate(result) >= 0.1


def train_cohort_trajectory(
    cohort_name: str,
    train_patients: list[int],
    val_patients: list[int],
    dataset: MIMICTextDataset,
    base_model,
    tokenizer,
    config: TrainConfig,
    device: str = "cuda",
    instruction: str = None,
    clinical_guidance: str = "",
    event_types: set[str] | None = None,
    input_event_types: set[str] | None = None,
    warmup_adapter_path: str | None = None,
    baseline_scores: dict[int, float] | None = None,
    cohort_top_chapters: set[str] | None = None,
) -> dict:
    """Train a TinyLoRA adapter for trajectory prediction using GRPO.

    Args:
        cohort_name: Name of the cohort.
        train_patients: Training patient indices.
        val_patients: Validation patient indices.
        dataset: MIMIC dataset.
        base_model: Pre-trained base model.
        tokenizer: Tokenizer.
        config: Training configuration.
        device: Device.
        instruction: Custom instruction. If None, uses default.
        event_types: If set, filter output predictions/scoring to these types.
        input_event_types: If set, filter input history to these types.
        warmup_adapter_path: If set, load this adapter as starting point instead of random init.

    Returns:
        Dict with training results and metrics.
    """
    traj = config.trajectory
    # the veto's parser must match the reward's parser (see real_parse_rate)
    global _USE_RANKED_PARSER_FOR_VETO
    _USE_RANKED_PARSER_FOR_VETO = bool(getattr(traj, "use_ranked_parser", False))

    print(f"\n{'='*60}")
    print(f"Training cohort (trajectory): {cohort_name}")
    print(f"  Train patients: {len(train_patients)}")
    print(f"  Val patients:   {len(val_patients)}")
    print(f"  n_predict: {traj.n_predict}")
    print(f"  max_events: {traj.max_events}")
    print(f"{'='*60}")

    # Filter to patients with enough events AND at least n_predict target-type
    # events after a valid cutoff. Without the gt_event_types check, batches
    # waste slots on patients that pass min_history+min_future but have zero
    # ground-truth events of the target type (e.g. no diagnoses after cutoff).
    gt_types = set(event_types) if event_types else None
    valid_train = []
    n_short = 0
    n_no_target = 0
    for p in train_patients:
        pdata = dataset.get_patient_data(p)
        if len(pdata) < traj.min_history + traj.min_future:
            n_short += 1
            continue
        # Check that at least one valid cutoff exists with enough target events
        if gt_types is not None:
            test_cutoff = choose_cutoff(
                pdata, min_history=traj.min_history, min_future=traj.min_future,
                gt_event_types=gt_types, labels=dataset.labels,
                n_predict=traj.n_predict,
            )
            if test_cutoff is None:
                n_no_target += 1
                continue
        valid_train.append(p)
    print(f"  Valid train patients: {len(valid_train)}/{len(train_patients)}"
          f" (dropped: {n_short} too short, {n_no_target} no target events after cutoff)")

    if len(valid_train) < 4:
        print("  Skipping: not enough valid patients.")
        return {"cohort": cohort_name, "skipped": True}

    # Compute cohort ICD chapter distribution for combined reward
    cohort_chapter_probs = None
    if getattr(traj, 'cohort_distrib_weight', 0.0) > 0:
        cohort_chapter_probs = _compute_cohort_chapter_distribution(
            valid_train, dataset, dataset.labels,
            event_types=event_types,
        )
        top_ch = sorted(cohort_chapter_probs.items(), key=lambda x: -x[1])[:5]
        print(f"  Cohort chapter distribution (top 5): "
              + ", ".join(f"{ch}={p:.2f}" for ch, p in top_ch))
        print(f"  Cohort distrib weight: {traj.cohort_distrib_weight}")

    # Compute cohort code enrichment for diversity reward (v13+)
    cohort_enrichment = None
    if getattr(traj, 'cohort_enrichment_weight', 0.0) > 0:
        # Need all training patients across all cohorts for global baseline
        all_train_pids = list(range(dataset.num_patients))
        cohort_enrichment = compute_code_enrichment(
            valid_train, all_train_pids, dataset, dataset.labels,
            event_types=event_types,
        )
        top_enriched = sorted(cohort_enrichment.items(), key=lambda x: -x[1])[:5]
        top_depleted = sorted(cohort_enrichment.items(), key=lambda x: x[1])[:3]
        print(f"  Cohort enrichment (top 5): "
              + ", ".join(f"{code}={e:+.2f}" for code, e in top_enriched))
        print(f"  Cohort depleted (bottom 3): "
              + ", ".join(f"{code}={e:+.2f}" for code, e in top_depleted))
        print(f"  Cohort enrichment weight: {traj.cohort_enrichment_weight}")

    # Initialize adapter — TinyLoRA or standard LoRA via env var LORA_TYPE
    lora_type = os.environ.get("LORA_TYPE", "tinylora")
    if lora_type == "lora":
        from lora_wrapper import LoRAWrapper
        lora_r = int(os.environ.get("LORA_R", "4"))
        lora_model = LoRAWrapper(
            base_model=base_model,
            r=lora_r, lora_alpha=int(os.environ.get("LORA_ALPHA", str(lora_r*4))),
            target_modules=config.lora.target_modules,
        )
        print(f"[train] Using standard LoRA: r={lora_r}, trainable={lora_model.num_trainable_params():,}")
    else:
        lora_model = TinyLoRAModel(
            base_model=base_model,
            r=config.lora.r,
            u=config.lora.u,
            n_tie=config.lora.n_tie,
            target_modules=config.lora.target_modules,
            random_seed=config.lora.random_seed,
        )
        print(lora_model.summary())
    if warmup_adapter_path:
        lora_model.load_adapter(warmup_adapter_path)
        print(f"  Loaded warmup adapter: {warmup_adapter_path}")

    # Ensure train mode (GEPA may have left base_model in eval mode)
    base_model.train()
    base_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    optimizer = torch.optim.Adam(
        lora_model.trainable_parameters(),
        lr=config.learning_rate,
    )

    # GRPO trainer — multiline=True so multi-event trajectory lines aren't truncated
    grpo = GRPOTrainer(
        model=lora_model,
        tokenizer=tokenizer,
        k=config.grpo.k,
        beta=config.grpo.beta,
        eps=config.grpo.eps,
        max_gen_tokens=config.grpo.max_gen_tokens,
        temperature=config.grpo.temperature,
        device=device,
        max_grad_norm=config.max_grad_norm,
        multiline=True,
    )

    # Baseline eval (v=0)
    baseline = evaluate_trajectory(
        lora_model, tokenizer, val_patients, dataset, config, device,
        instruction=instruction, clinical_guidance=clinical_guidance,
        event_types=event_types, input_event_types=input_event_types,
    )
    print_eval_summary(baseline, "BASELINE")

    rng = np.random.default_rng(config.seed)
    results = {
        "cohort": cohort_name,
        "task": "trajectory",
        "num_train": len(valid_train),
        "num_val": len(val_patients),
        "num_trainable_params": lora_model.num_trainable_params(),
        "n_predict": traj.n_predict,
        "baseline": baseline,
        "steps": [],
        "evals": [],
    }

    # Early stopping state
    es_patience = getattr(config, 'early_stop_patience', 0)
    es_metric = getattr(config, 'early_stop_metric', 'graded_match')
    best_es_value = -float('inf')
    es_wait = 0
    best_adapter_state = None
    best_es_step = 0

    dx_only = event_types and set(event_types) == {"diagnosis"}
    fmt_block = FORMAT_BLOCK_DX_ONLY if dx_only else FORMAT_BLOCK
    if instruction is None:
        default_instr = DEFAULT_TRAJECTORY_INSTRUCTION_DX_ONLY if dx_only else DEFAULT_TRAJECTORY_INSTRUCTION
        instruction_text = default_instr.format(n_predict=traj.n_predict) + fmt_block
    else:
        instr = instruction.format(n_predict=traj.n_predict) if "{n_predict}" in instruction else instruction
        # Append format block only if not already included (e.g. by GEPA/sequential Phase 3)
        instruction_text = instr if "OUTPUT FORMAT" in instr else instr + fmt_block

    # Per-patient chapter injection
    use_chapters = getattr(traj, 'use_patient_chapters', True)

    # v10: residual reward mode
    use_v10_reward = (
        getattr(traj, 'use_residual_reward', False)
        and baseline_scores is not None
    )
    if use_v10_reward:
        print(f"  [v10] Residual reward enabled: clip={traj.residual_clip}, "
              f"specificity_weight={traj.specificity_weight}")
        print(f"  [v10] Baselines available for {len(baseline_scores)} patients")
        if cohort_top_chapters:
            print(f"  [v10] Cohort top chapters excluded from specificity: {sorted(cohort_top_chapters)}")

    # SFT auxiliary loss config (v15)
    sft_lambda = getattr(traj, 'sft_lambda', 0.0)
    sft_max_tokens = getattr(traj, 'sft_max_tokens', 256)
    use_sft = sft_lambda > 0.0
    if use_sft:
        import torch.nn.functional as _F
        print(f"  [v15] SFT auxiliary loss enabled: lambda={sft_lambda}, max_tokens={sft_max_tokens}")

    # Temperature annealing parameters
    t_start = getattr(traj, 'temperature_start', config.grpo.temperature)
    t_end = getattr(traj, 'temperature_end', config.grpo.temperature)

    # Training loop
    for step in range(1, config.num_steps + 1):
        # Temperature annealing
        progress = step / config.num_steps
        grpo.temperature = t_start + (t_end - t_start) * progress

        # Sample batch of patients
        batch_indices = rng.choice(
            valid_train, size=min(config.batch_size, len(valid_train)), replace=False,
        )

        # Build trajectory prompts and ground truth
        prompts = []
        # For trajectory, target_labels is a key to look up ground truth
        target_keys = []
        ground_truth_map = {}
        batch_patient_chapters = {}  # v10: patient_key -> set of chapter letters
        n_no_cutoff = 0
        n_no_gt = 0

        for pidx in batch_indices:
            pdata = dataset.get_patient_data(int(pidx))
            cutoff = choose_cutoff(
                pdata,
                min_history=traj.min_history,
                min_future=traj.min_future,
                rng=rng,
                gt_event_types=gt_types,
                labels=dataset.labels,
                n_predict=traj.n_predict,
            )
            if cutoff is None:
                n_no_cutoff += 1
                continue

            # Per-patient chapter summary
            chapter_summary = None
            if use_chapters:
                _pf = _make_profile_fn(traj)
                chapter_summary = (_pf(pdata, dataset.labels, cutoff) if _pf
                                   else extract_patient_chapters(pdata, dataset.labels, cutoff)) or None

            prompt, gt_events = build_trajectory_prompt(
                pdata, dataset.labels, cutoff,
                n_predict=traj.n_predict,
                max_events=traj.max_events,
                instruction=instruction_text,
                input_event_types=input_event_types,
                gt_event_types=event_types,
                clinical_guidance=clinical_guidance or None,
                patient_chapter_summary=chapter_summary,
                few_shot_prefix=_v22_few_shot_prefix(traj),
                use_nl_expansion=getattr(traj, 'use_nl_expansion', False),
                use_age_prefix=getattr(traj, 'use_age_prefix', True),
            )

            if not gt_events:
                n_no_gt += 1
                continue

            key = f"p{pidx}_c{cutoff}"
            prompts.append(prompt)
            target_keys.append(key)
            ground_truth_map[key] = gt_events

            # v10: extract patient history chapter set for specificity bonus
            if use_v10_reward:
                batch_patient_chapters[key] = extract_patient_history_chapter_set(
                    pdata, dataset.labels, cutoff,
                )

        if len(prompts) < 2:
            if step % config.log_every == 0:
                print(f"  Step {step:4d}/{config.num_steps} | SKIPPED (batch too small: "
                      f"{len(batch_indices)} sampled, {n_no_cutoff} no_cutoff, "
                      f"{n_no_gt} no_gt, {len(prompts)} valid)")
            continue

        # Create reward function that uses ground truth map
        if use_v10_reward:
            reward_fn = _make_trajectory_reward_fn_v10(
                ground_truth_map, traj,
                baseline_scores=baseline_scores or {},
                patient_history_chapters=batch_patient_chapters,
                cohort_top_chapters=cohort_top_chapters or set(),
                event_types=event_types,
            )
        else:
            _steep = getattr(traj, 'use_steep_reward', False)
            _exact = getattr(traj, 'use_exact_reward', False)
            reward_fn = _make_trajectory_reward_fn(
                ground_truth_map, traj, event_types=event_types,
                cohort_chapter_probs=cohort_chapter_probs,
                cohort_enrichment=cohort_enrichment,
                steep_override=_steep,
                exact_override=_exact,
                use_hit_rate_reward=getattr(traj, 'use_hit_rate_reward', False),
                use_multigran_f1_reward=getattr(traj, 'use_multigran_f1_reward', False),
                residual_reference_map=getattr(traj, 'residual_reference_map', None),
                residual_novel_weight=getattr(traj, 'residual_novel_weight', 1.5),
                residual_overlap_weight=getattr(traj, 'residual_overlap_weight', 0.3),
            )

        # GRPO step — catch gradient errors from empty/degenerate batches
        try:
            step_result = grpo.train_step(
                prompts, target_keys, optimizer,
                reward_fn=reward_fn,
                should_apply_fn=_parse_rate_check,
                defer_optimizer_step=use_sft,
            )
        except RuntimeError as e:
            if "does not require grad" in str(e):
                print(f"  Step {step:4d}/{config.num_steps} | SKIPPED (no gradient signal) | n_prompts={len(prompts)}", flush=True)
                continue
            raise

        # Parse rate floor: update was skipped inside train_step
        if step_result.skipped:
            print(
                f"  Step {step:4d}/{config.num_steps} | "
                f"SKIPPED (real parse {real_parse_rate(step_result):.3f} < 0.1 floor; rwd>=0.1 frac {step_result.format_parse_rate:.3f}) | "
                f"Reward: {step_result.mean_reward:.4f}"
            )
            continue

        # --- SFT auxiliary loss (v15) ---
        sft_loss_val = 0.0
        if use_sft:
            sft_losses = []
            for i, prompt in enumerate(prompts):
                key = target_keys[i]
                gt_events = ground_truth_map.get(key, [])
                if not gt_events:
                    continue
                gt_text = format_ground_truth_as_text(
                    gt_events,
                    use_nl_expansion=getattr(traj, 'use_nl_expansion', False),
                    use_age_prefix=getattr(traj, 'use_age_prefix', True),
                )

                # Build prompt + GT continuation
                messages = [{"role": "user", "content": prompt}]
                prompt_text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                )
                full_text = prompt_text + gt_text

                inputs = tokenizer(
                    full_text, return_tensors="pt",
                    truncation=True, max_length=2048,
                ).to(device)
                prompt_tokens = tokenizer(
                    prompt_text, return_tensors="pt",
                    truncation=True, max_length=2048,
                )
                p_len = prompt_tokens["input_ids"].shape[1]

                # Cap GT tokens
                total_len = min(inputs["input_ids"].shape[1], p_len + sft_max_tokens)
                input_ids = inputs["input_ids"][:, :total_len]

                if input_ids.shape[1] <= p_len:
                    continue

                out = lora_model(input_ids=input_ids, use_cache=False)
                gt_logits = out.logits[0, p_len - 1:-1, :]
                gt_ids = input_ids[0, p_len:]
                sft_loss_i = _F.cross_entropy(gt_logits, gt_ids)
                sft_losses.append(sft_loss_i)

            if sft_losses:
                sft_loss = torch.stack(sft_losses).mean()
                (sft_lambda * sft_loss).backward()
                sft_loss_val = sft_loss.item()

            # Clip and step (deferred from GRPO)
            if grpo.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    lora_model.trainable_parameters(),
                    grpo.max_grad_norm,
                )
            optimizer.step()

        if step % config.log_every == 0:
            # Log advantage variance for zero-signal detection
            adv_std = ""
            if hasattr(step_result, 'advantages') and step_result.advantages is not None:
                import torch as _torch
                if isinstance(step_result.advantages, _torch.Tensor):
                    adv_std = f" | AdvStd: {step_result.advantages.std().item():.4f}"
                elif isinstance(step_result.advantages, (list, np.ndarray)):
                    adv_std = f" | AdvStd: {np.std(step_result.advantages):.4f}"

            sft_str = f" | SFT: {sft_loss_val:.4f}" if use_sft else ""
            print(
                f"  Step {step:4d}/{config.num_steps} | "
                f"Loss: {step_result.loss:7.4f}{sft_str} | "
                f"Reward: {step_result.mean_reward:.4f} | "
                f"Parse: {real_parse_rate(step_result):.3f} (rwd>=0.1 {step_result.format_parse_rate:.3f}){adv_std}"
            )
            # Show example on first log step
            if step == config.log_every and step_result.completions:
                print("  --- Example trajectory generation ---")
                for idx in range(min(1, len(step_result.target_labels))):
                    key = step_result.target_labels[idx]
                    gt = ground_truth_map.get(key, [])
                    gt_text = format_ground_truth_as_text(gt)
                    comps = step_result.completions[idx]
                    print(f"  Ground truth:\n    {gt_text[:200]}")
                    print(f"  Generation[0]:\n    {comps[0][:200]}")
                    print()

            results["steps"].append({
                "step": step,
                "loss": step_result.loss,
                "mean_reward": step_result.mean_reward,
                "parse_rate": step_result.format_parse_rate,
            })

        # Periodic checkpoint save (configurable interval, default 250)
        ckpt_interval = int(os.environ.get("CKPT_INTERVAL", "250"))
        if config.save_adapters and step % ckpt_interval == 0:
            ckpt_dir = Path(config.output_dir) / f"{cohort_name}_trajectory"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = ckpt_dir / "adapter.pt"
            lora_model.save_adapter(str(ckpt_path))
            # Also save step-numbered checkpoint for learning curve analysis
            lora_model.save_adapter(str(ckpt_dir / f"adapter_step{step}.pt"))
            print(f"  [CHECKPOINT] Saved adapter at step {step}: {ckpt_path}")

        # Evaluation
        if step % config.eval_every == 0:
            eval_result = evaluate_trajectory(
                lora_model, tokenizer, val_patients, dataset, config, device,
                instruction=instruction, clinical_guidance=clinical_guidance,
                event_types=event_types, input_event_types=input_event_types,
            )
            print_eval_summary(eval_result, f"EVAL step={step}")
            results["evals"].append({"step": step, **eval_result})

            # Early stopping check
            if es_patience > 0:
                current_value = eval_result.get(es_metric, eval_result.get('mean_reward', 0))
                if current_value > best_es_value:
                    best_es_value = current_value
                    es_wait = 0
                    best_es_step = step
                    # Save best adapter state (v_params)
                    best_adapter_state = [p.data.clone() for p in lora_model.trainable_parameters()]
                    print(f"  [ES] New best {es_metric}={current_value:.4f} at step {step}")
                else:
                    es_wait += 1
                    print(f"  [ES] No improvement for {es_wait}/{es_patience} evals "
                          f"(best={best_es_value:.4f} at step {best_es_step})")
                    if es_wait >= es_patience:
                        print(f"  [ES] Early stopping triggered at step {step}. "
                              f"Restoring best from step {best_es_step}.")
                        if best_adapter_state is not None:
                            for param, saved in zip(lora_model.trainable_parameters(), best_adapter_state):
                                param.data.copy_(saved)
                        break

    # Early stopping summary
    if es_patience > 0:
        results["early_stopping"] = {
            "metric": es_metric,
            "patience": es_patience,
            "best_value": best_es_value,
            "best_step": best_es_step,
            "stopped_at": step if es_wait >= es_patience else config.num_steps,
        }

    # Save adapter
    if config.save_adapters:
        adapter_dir = Path(config.output_dir) / f"{cohort_name}_trajectory"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        adapter_path = adapter_dir / "adapter.pt"
        lora_model.save_adapter(str(adapter_path))
        adapter_size = os.path.getsize(adapter_path)
        print(f"  Saved adapter: {adapter_path} ({adapter_size} bytes)")
        results["adapter_path"] = str(adapter_path)

    lora_model.reset_adapter()
    return results


def run_gepa_trajectory(
    cohort_name: str,
    train_patients: list[int],
    val_patients: list[int],
    dataset: MIMICTextDataset,
    base_model,
    tokenizer,
    config: TrainConfig,
    device: str = "cuda",
    event_types: set[str] | None = None,
    input_event_types: set[str] | None = None,
    use_api_reflection: bool = False,
    gepa_variant: str = "focused",
) -> dict:
    """Run GEPA-only trajectory prompt evolution (no weight training)."""
    print(f"\n{'='*60}")
    print(f"GEPA Trajectory Evolution: {cohort_name}")
    print(f"{'='*60}")

    gepa_opt = TrajectoryGEPAOptimizer(
        model=base_model,
        tokenizer=tokenizer,
        dataset=dataset,
        train_patients=train_patients,
        val_patients=val_patients,
        config=config.gepa,
        traj_config=config.trajectory,
        cohort_name=cohort_name,
        device=device,
        max_gen_tokens=config.grpo.max_gen_tokens,
        input_event_types=input_event_types,
        event_types=event_types,
        reflection_model=base_model,
        use_api_reflection=use_api_reflection,
        gepa_variant=gepa_variant,
        profile_builder=_make_profile_fn(config.trajectory),
    )

    # Checkpoint after every accepted mutation. run_sequential_trajectory already
    # does this; without it a SLURM walltime kill loses the whole evolution.
    output_dir = Path(config.output_dir) / f"{cohort_name}_gepa_trajectory"
    output_dir.mkdir(parents=True, exist_ok=True)
    gepa_opt.set_checkpoint_dir(output_dir)

    best = gepa_opt.run()

    # Save results

    instruction_path = output_dir / "instruction.txt"
    with open(instruction_path, "w") as f:
        f.write(best.instruction)
    print(f"  Saved instruction: {instruction_path}")

    gepa_opt.save_results(best, output_dir / "gepa_results.json")

    return {
        "cohort": cohort_name,
        "mode": "gepa_only",
        "best_instruction": best.instruction,
        "best_metrics": best.val_metrics,
        "best_generation": best.generation,
        "population_size": len(gepa_opt.population),
    }


def run_sequential_trajectory(
    cohort_name: str,
    train_patients: list[int],
    val_patients: list[int],
    dataset: MIMICTextDataset,
    base_model,
    tokenizer,
    config: TrainConfig,
    device: str = "cuda",
    event_types: set[str] | None = None,
    input_event_types: set[str] | None = None,
    use_api_reflection: bool = False,
    gepa_source_dir: str | None = None,
    gepa_variant: str = "focused",
    init_adapter_dir: str | None = None,
) -> dict:
    """Sequential: GRPO warmup -> GEPA evolves prompt -> GRPO main training.

    Order:
      Phase 1: Short GRPO warmup (50 steps, base seed instruction, no clinical guidance)
      Phase 2: GEPA evolves prompt on the ADAPTED model from phase 1
      Phase 3: Continue GRPO (remaining 150 steps, with evolved clinical guidance)
    Total GRPO steps ~ config.num_steps (split 50 warmup + remainder main).
    """
    import copy
    traj = config.trajectory

    # Allow overriding warmup steps via config (default 50 for backward compat).
    # Set to 0 to skip Phase 1 entirely (GEPA-only mode while keeping the
    # sequential directory layout that downstream scripts expect).
    warmup_steps = getattr(config, 'gepa_warmup_steps', 50)
    if init_adapter_dir is not None:
        warmup_steps = 0
    main_steps = max(config.num_steps - warmup_steps, 0)

    print(f"\n{'='*60}")
    print(f"Sequential GRPO-warmup-GEPA-GRPO (trajectory): {cohort_name}")
    print(f"  Phase 1: GRPO warmup ({warmup_steps} steps, base seed)")
    print(f"  Phase 2: GEPA ({config.gepa.num_iterations} iters, adapted model)")
    print(f"  Phase 3: GRPO main ({main_steps} steps, evolved prompt)")
    print(f"{'='*60}")

    output_dir = Path(config.output_dir) / f"{cohort_name}_sequential_trajectory"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1: Short GRPO warmup to teach the model basic parsing.
    # Skipped entirely when warmup_steps == 0 (GEPA evaluates on base model).
    if warmup_steps > 0:
        print(f"\n--- Phase 1: GRPO warmup ({warmup_steps} steps) ---")
        warmup_config = copy.copy(config)
        warmup_config.num_steps = warmup_steps
        warmup_result = train_cohort_trajectory(
            cohort_name, train_patients, val_patients,
            dataset, base_model, tokenizer, warmup_config, device,
            instruction=None,  # default instruction
            clinical_guidance="",
            event_types=event_types, input_event_types=input_event_types,
        )

        # Load the warmup adapter onto the base model for GEPA.
        warmup_adapter_path = warmup_result.get("adapter_path")
        if warmup_adapter_path:
            warmup_lora = TinyLoRAModel(
                base_model=base_model,
                r=config.lora.r,
                u=config.lora.u,
                n_tie=config.lora.n_tie,
                target_modules=config.lora.target_modules,
                random_seed=config.lora.random_seed,
            )
            warmup_lora.load_adapter(warmup_adapter_path)
            print(f"  Loaded warmup adapter for GEPA: {warmup_adapter_path}")
            gepa_model = warmup_lora
        else:
            gepa_model = base_model
    else:
        print(f"\n--- Phase 1: SKIPPED (warmup_steps=0) ---")
        warmup_adapter_path = None
        warmup_result = {}
        gepa_model = base_model

    # Phase 2: GEPA evolves prompt (or load from previous run via --skip-gepa)
    if gepa_source_dir is not None:
        # Load pre-evolved instruction/guidance from a previous adapter dir
        source_dir = Path(gepa_source_dir) / f"{cohort_name}_sequential_trajectory"
        print(f"\n--- Phase 2: SKIPPED (loading GEPA results from {source_dir}) ---")

        instruction_full_path = source_dir / "instruction_full.txt"
        guidance_path = source_dir / "clinical_guidance.txt"

        if not instruction_full_path.exists():
            raise FileNotFoundError(f"Missing instruction_full.txt: {instruction_full_path}")

        with open(instruction_full_path) as f:
            loaded_full_instruction = f.read()
        loaded_guidance = ""
        if guidance_path.exists():
            with open(guidance_path) as f:
                loaded_guidance = f.read()

        print(f"  Loaded instruction ({len(loaded_full_instruction)} chars)")
        if loaded_guidance:
            print(f"  Loaded guidance ({len(loaded_guidance)} chars): {loaded_guidance[:200]}")

        # Create a minimal "best" object for downstream code
        class _FakeBest:
            def __init__(self, inst, guid):
                self.instruction = inst
                self.clinical_guidance = guid
                self.val_metrics = {"source": "skip-gepa", "loaded_from": str(source_dir)}
                self.generation = -1
        best = _FakeBest(loaded_full_instruction, loaded_guidance)
        # Flag that full_instruction is already complete (has format block)
        _skip_gepa_full_instruction = loaded_full_instruction
    else:
        _skip_gepa_full_instruction = None
        # Both model and reflection_model use the adapted model.
        print(f"\n--- Phase 2: GEPA prompt evolution ({config.gepa.num_iterations} iters, adapted model) ---")
        gepa_opt = TrajectoryGEPAOptimizer(
            model=gepa_model,
            tokenizer=tokenizer,
            dataset=dataset,
            train_patients=train_patients,
            val_patients=val_patients,
            config=config.gepa,
            traj_config=traj,
            cohort_name=cohort_name,
            device=device,
            max_gen_tokens=config.grpo.max_gen_tokens,
            input_event_types=input_event_types,
            event_types=event_types,
            reflection_model=gepa_model,
            use_api_reflection=use_api_reflection,
            gepa_variant=gepa_variant,
            profile_builder=_make_profile_fn(config.trajectory),
        )
        # Defensive: checkpoint after every accepted mutation so SLURM kills
        # don't lose progress. Writes to the same dir we'd save to anyway.
        gepa_opt.set_checkpoint_dir(output_dir)
        best = gepa_opt.run()

        # Save GEPA results
        instruction_path = output_dir / "instruction.txt"
        with open(instruction_path, "w") as f:
            f.write(best.instruction)
        guidance_path = output_dir / "clinical_guidance.txt"
        with open(guidance_path, "w") as f:
            f.write(best.clinical_guidance or "")
        gepa_opt.save_results(best, output_dir / "gepa_results.json")

    best_instruction = best.instruction
    best_guidance = best.clinical_guidance or ""
    mean_r = best.val_metrics.get('mean_reward', 0) if isinstance(best.val_metrics, dict) else 0
    print(f"\n  Best instruction (fitness={mean_r:.3f}):")
    print(f"  {best_instruction[:120]}...")
    if best_guidance:
        print(f"  Clinical guidance: {best_guidance[:200]}")

    # Clean up warmup adapter before phase 3
    if warmup_adapter_path:
        warmup_lora.reset_adapter()

    # Build full_instruction: if loaded from --skip-gepa, it already has format block
    if _skip_gepa_full_instruction is not None:
        full_instruction = _skip_gepa_full_instruction
    else:
        # Append format block — use diagnosis-only version when appropriate.
        dx_only = event_types and set(event_types) == {"diagnosis"}
        fmt_block = FORMAT_BLOCK_DX_ONLY if dx_only else FORMAT_BLOCK
        full_instruction = best_instruction.format(n_predict=traj.n_predict) + fmt_block

    # Save full instruction (with format block) for AUC evaluation
    full_instruction_path = output_dir / "instruction_full.txt"
    with open(full_instruction_path, "w") as f:
        f.write(full_instruction)

    gepa_result = {
        "best_instruction": best_instruction,
        "best_clinical_guidance": best_guidance,
        "best_metrics": best.val_metrics,
        "best_generation": best.generation,
    }

    # Phase 2.5 (v10 only): Compute GEPA-only baselines for residual reward
    v10_baseline_scores = None
    v10_cohort_top_chapters = None
    if getattr(traj, 'use_residual_reward', False):
        print(f"\n--- Phase 2.5: Compute GEPA-only baselines (v10 residual reward) ---")

        # Filter valid training patients (same as train_cohort_trajectory does)
        gt_types = set(event_types) if event_types else None
        valid_for_baseline = []
        for p in train_patients:
            pdata = dataset.get_patient_data(p)
            if len(pdata) < traj.min_history + traj.min_future:
                continue
            if gt_types is not None:
                test_cutoff = choose_cutoff(
                    pdata, min_history=traj.min_history, min_future=traj.min_future,
                    gt_event_types=gt_types, labels=dataset.labels,
                    n_predict=traj.n_predict,
                )
                if test_cutoff is None:
                    continue
            valid_for_baseline.append(p)

        # Compute baselines with GEPA-only (no adapter on base model)
        v10_baseline_scores = _compute_gepa_baselines(
            base_model, tokenizer, valid_for_baseline, dataset, config,
            instruction=full_instruction,
            clinical_guidance=best_guidance,
            event_types=event_types, input_event_types=input_event_types,
            device=device,
        )

        # Compute cohort top-k chapters
        cohort_chapter_probs = _compute_cohort_chapter_distribution(
            valid_for_baseline, dataset, dataset.labels,
            event_types=event_types,
        )
        v10_cohort_top_chapters = _get_cohort_top_chapters(
            cohort_chapter_probs,
            k=getattr(traj, 'cohort_top_k_chapters', 3),
        )
        print(f"  Cohort top-{traj.cohort_top_k_chapters} chapters: {sorted(v10_cohort_top_chapters)}")

    # Override warmup adapter with --init-adapter if provided
    if init_adapter_dir is not None:
        init_path = Path(init_adapter_dir) / f"{cohort_name}_trajectory" / "adapter.pt"
        if init_path.exists():
            warmup_adapter_path = str(init_path)
            print(f"\n--- Init adapter: {init_path} (skipping Phase 1 warmup) ---")
        else:
            print(f"  WARNING: --init-adapter path not found: {init_path}, using warmup adapter")

    # Phase 3: TinyLoRA GRPO main training with evolved prompt and guidance.
    # Continue from warmup adapter (not random init) so Phase 1 learning is preserved.
    print(f"\n--- Phase 3: TinyLoRA GRPO main ({main_steps} steps, evolved prompt) ---")
    main_config = copy.copy(config)
    main_config.num_steps = main_steps
    train_result = train_cohort_trajectory(
        cohort_name, train_patients, val_patients,
        dataset, base_model, tokenizer, main_config, device,
        instruction=full_instruction,
        clinical_guidance=best_guidance,
        event_types=event_types, input_event_types=input_event_types,
        warmup_adapter_path=warmup_adapter_path,
        baseline_scores=v10_baseline_scores,
        cohort_top_chapters=v10_cohort_top_chapters,
    )

    # Reload the saved adapter for final evaluation.
    adapter_path = train_result.get("adapter_path")
    if adapter_path:
        lora_model = TinyLoRAModel(
            base_model=base_model,
            r=config.lora.r,
            u=config.lora.u,
            n_tie=config.lora.n_tie,
            target_modules=config.lora.target_modules,
            random_seed=config.lora.random_seed,
        )
        lora_model.load_adapter(adapter_path)
        print(f"  Reloaded adapter for final evaluation: {adapter_path}")
        eval_model = lora_model
    else:
        eval_model = base_model

    # Final evaluation: adapter trained on P* evaluated with P*.
    print(f"\n--- Final evaluation: adapter + evolved prompt ---")
    final_eval = evaluate_trajectory(
        eval_model, tokenizer, val_patients, dataset, config, device,
        instruction=full_instruction, clinical_guidance=best_guidance,
        event_types=event_types, input_event_types=input_event_types,
    )
    print_eval_summary(final_eval, f"FINAL {cohort_name}")

    if adapter_path:
        lora_model.reset_adapter()

    return {
        "cohort": cohort_name,
        "mode": "sequential",
        "gepa_result": gepa_result,
        "warmup_result": warmup_result,
        "train_result": train_result,
        "final_eval": final_eval,
    }


def run_interleaved_trajectory(
    cohort_name: str,
    train_patients: list[int],
    val_patients: list[int],
    dataset: MIMICTextDataset,
    base_model,
    tokenizer,
    config: TrainConfig,
    device: str = "cuda",
    event_types: set[str] | None = None,
    input_event_types: set[str] | None = None,
    use_api_reflection: bool = False,
    gepa_variant: str = "focused",
) -> dict:
    """Interleaved GEPA + TinyLoRA co-evolution for trajectory prediction."""
    traj = config.trajectory

    print(f"\n{'='*60}")
    print(f"Interleaved Co-Evolution (trajectory): {cohort_name}")
    print(f"  Rounds: {config.interleaved_rounds}")
    print(f"  GRPO steps/round: {config.grpo_steps_per_round}")
    print(f"  GEPA iters/round: {config.gepa_iters_per_round}")
    total_grpo = config.interleaved_rounds * config.grpo_steps_per_round
    total_gepa = config.interleaved_rounds * config.gepa_iters_per_round
    print(f"  Total GRPO steps: {total_grpo}, Total GEPA iters: {total_gepa}")
    print(f"{'='*60}")

    # Filter valid patients (enough events + target-type events after cutoff)
    gt_types = set(event_types) if event_types else None
    valid_train = []
    for p in train_patients:
        pdata = dataset.get_patient_data(p)
        if len(pdata) < traj.min_history + traj.min_future:
            continue
        if gt_types is not None:
            test_cutoff = choose_cutoff(
                pdata, min_history=traj.min_history, min_future=traj.min_future,
                gt_event_types=gt_types, labels=dataset.labels,
                n_predict=traj.n_predict,
            )
            if test_cutoff is None:
                continue
        valid_train.append(p)
    print(f"  Valid train patients: {len(valid_train)}/{len(train_patients)}")

    if len(valid_train) < 4:
        print("  Skipping: not enough valid patients.")
        return {"cohort": cohort_name, "skipped": True}

    # Initialize model + adapter
    lora_model = TinyLoRAModel(
        base_model=base_model,
        r=config.lora.r,
        u=config.lora.u,
        n_tie=config.lora.n_tie,
        target_modules=config.lora.target_modules,
        random_seed=config.lora.random_seed,
    )
    print(lora_model.summary())

    # Ensure train mode (GEPA may have left base_model in eval mode)
    base_model.train()
    base_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    optimizer = torch.optim.Adam(
        lora_model.trainable_parameters(),
        lr=config.learning_rate,
    )

    grpo = GRPOTrainer(
        model=lora_model,
        tokenizer=tokenizer,
        k=config.grpo.k,
        beta=config.grpo.beta,
        eps=config.grpo.eps,
        max_gen_tokens=config.grpo.max_gen_tokens,
        temperature=config.grpo.temperature,
        device=device,
        max_grad_norm=config.max_grad_norm,
        multiline=True,
    )

    # GEPA optimizer (shares base_model by reference)
    gepa_opt = TrajectoryGEPAOptimizer(
        model=base_model,
        tokenizer=tokenizer,
        dataset=dataset,
        train_patients=valid_train,
        val_patients=val_patients,
        config=config.gepa,
        traj_config=traj,
        cohort_name=cohort_name,
        device=device,
        max_gen_tokens=config.grpo.max_gen_tokens,
        input_event_types=input_event_types,
        event_types=event_types,
        reflection_model=base_model,
        use_api_reflection=use_api_reflection,
        gepa_variant=gepa_variant,
        profile_builder=_make_profile_fn(config.trajectory),
    )

    rng = np.random.default_rng(config.seed)

    # Initialize GEPA seeds
    print("\n--- Phase 0: Initialize GEPA seeds ---")
    gepa_opt.initialize_seeds()
    best_seed = gepa_opt.get_best()
    current_instruction = best_seed.instruction
    print(f"  Best seed: reward={best_seed.val_metrics.get('mean_reward', 0):.3f}")

    # Format instruction for use
    if "{n_predict}" in current_instruction:
        instruction_text = current_instruction.format(n_predict=traj.n_predict)
    else:
        instruction_text = current_instruction

    # Baseline eval
    baseline = evaluate_trajectory(
        lora_model, tokenizer, val_patients, dataset, config, device,
        instruction=current_instruction, event_types=event_types,
        input_event_types=input_event_types,
    )
    print_eval_summary(baseline, "BASELINE")

    results = {
        "cohort": cohort_name,
        "mode": "interleaved",
        "baseline": baseline,
        "rounds": [],
    }

    global_step = 0
    gepa_iteration = 0
    total_grpo_steps = config.interleaved_rounds * config.grpo_steps_per_round
    use_chapters = getattr(traj, 'use_patient_chapters', True)

    # Temperature annealing parameters
    t_start = getattr(traj, 'temperature_start', config.grpo.temperature)
    t_end = getattr(traj, 'temperature_end', config.grpo.temperature)

    for round_num in range(1, config.interleaved_rounds + 1):
        print(f"\n{'='*60}")
        print(f"=== Round {round_num}/{config.interleaved_rounds} ===")
        print(f"{'='*60}")

        round_result = {"round": round_num}

        # --- GRPO sub-phase ---
        print(f"\n--- GRPO sub-phase: {config.grpo_steps_per_round} steps ---")
        print(f"  Using instruction: {instruction_text[:80]}...")

        for local_step in range(1, config.grpo_steps_per_round + 1):
            global_step += 1

            # Temperature annealing
            progress = global_step / total_grpo_steps
            grpo.temperature = t_start + (t_end - t_start) * progress

            batch_indices = rng.choice(
                valid_train, size=min(config.batch_size, len(valid_train)), replace=False,
            )

            prompts = []
            target_keys = []
            ground_truth_map = {}

            for pidx in batch_indices:
                pdata = dataset.get_patient_data(int(pidx))
                cutoff = choose_cutoff(
                    pdata,
                    min_history=traj.min_history,
                    min_future=traj.min_future,
                    rng=rng,
                    gt_event_types=gt_types,
                    labels=dataset.labels,
                    n_predict=traj.n_predict,
                )
                if cutoff is None:
                    continue

                # Per-patient chapter summary
                chapter_summary = None
                if use_chapters:
                    _pf = _make_profile_fn(traj)
                    chapter_summary = (_pf(pdata, dataset.labels, cutoff) if _pf
                                       else extract_patient_chapters(pdata, dataset.labels, cutoff)) or None

                prompt, gt_events = build_trajectory_prompt(
                    pdata, dataset.labels, cutoff,
                    n_predict=traj.n_predict,
                    max_events=traj.max_events,
                    instruction=instruction_text,
                    input_event_types=input_event_types,
                    gt_event_types=event_types,
                    patient_chapter_summary=chapter_summary,
                    few_shot_prefix=_v22_few_shot_prefix(traj),
                    use_nl_expansion=getattr(traj, 'use_nl_expansion', False),
                    use_age_prefix=getattr(traj, 'use_age_prefix', True),
                )

                if not gt_events:
                    continue

                key = f"p{pidx}_c{cutoff}"
                prompts.append(prompt)
                target_keys.append(key)
                ground_truth_map[key] = gt_events

            if len(prompts) < 2:
                continue

            reward_fn = _make_trajectory_reward_fn(
                ground_truth_map, traj, event_types=event_types,
                cohort_chapter_probs=locals().get('cohort_chapter_probs'),
                cohort_enrichment=locals().get('cohort_enrichment'),
                steep_override=False,
                use_hit_rate_reward=getattr(traj, 'use_hit_rate_reward', False),
                use_multigran_f1_reward=getattr(traj, 'use_multigran_f1_reward', False),
                residual_reference_map=getattr(traj, 'residual_reference_map', None),
                residual_novel_weight=getattr(traj, 'residual_novel_weight', 1.5),
                residual_overlap_weight=getattr(traj, 'residual_overlap_weight', 0.3),
            )
            try:
                step_result = grpo.train_step(
                    prompts, target_keys, optimizer,
                    reward_fn=reward_fn,
                    should_apply_fn=_parse_rate_check,
                )
            except RuntimeError as e:
                if "does not require grad" in str(e):
                    print(f"  Step {global_step:4d} (R{round_num} L{local_step}) | SKIPPED (no gradient signal)")
                    continue
                raise

            # Parse rate floor: update was skipped inside train_step
            if step_result.skipped:
                print(
                    f"  Step {global_step:4d} (R{round_num} L{local_step}) | "
                    f"SKIPPED (parse rate {step_result.format_parse_rate:.3f} < 0.8)"
                )
                continue

            if local_step % config.log_every == 0:
                print(
                    f"  Step {global_step:4d} (R{round_num} L{local_step}) | "
                    f"Loss: {step_result.loss:7.4f} | "
                    f"Reward: {step_result.mean_reward:.4f} | "
                    f"Parse: {step_result.format_parse_rate:.3f}"
                )

        # Eval after GRPO sub-phase
        grpo_eval = evaluate_trajectory(
            lora_model, tokenizer, val_patients, dataset, config, device,
            instruction=current_instruction, event_types=event_types,
            input_event_types=input_event_types,
        )
        print_eval_summary(grpo_eval, f"GRPO R{round_num}")
        round_result["grpo_eval"] = grpo_eval

        # --- GEPA sub-phase ---
        print(f"\n--- GEPA sub-phase: {config.gepa_iters_per_round} iterations ---")
        for local_iter in range(1, config.gepa_iters_per_round + 1):
            gepa_iteration += 1
            gepa_opt.evolve_step(gepa_iteration)

        # Check for instruction update
        new_best = gepa_opt.get_best()
        instruction_changed = (new_best.instruction != current_instruction)
        if instruction_changed:
            current_instruction = new_best.instruction
            if "{n_predict}" in current_instruction:
                instruction_text = current_instruction.format(n_predict=traj.n_predict)
            else:
                instruction_text = current_instruction

            print(f"  [GEPA R{round_num}] Instruction UPDATED")
            print(f"    New: {instruction_text[:100]}...")

            # v-decay
            decay = config.v_decay_on_prompt_change
            if decay < 1.0:
                for p in lora_model.trainable_parameters():
                    p.data.mul_(decay)
                print(f"    v-decay applied: {decay}")

        round_result["instruction_changed"] = instruction_changed
        round_result["current_instruction"] = current_instruction[:200]
        results["rounds"].append(round_result)

    # Final eval
    final_eval = evaluate_trajectory(
        lora_model, tokenizer, val_patients, dataset, config, device,
        instruction=current_instruction, event_types=event_types,
        input_event_types=input_event_types,
    )
    print_eval_summary(final_eval, "FINAL")
    results["final_eval"] = final_eval

    # Save adapter + instruction
    if config.save_adapters:
        output_dir = Path(config.output_dir) / f"{cohort_name}_interleaved_trajectory"
        output_dir.mkdir(parents=True, exist_ok=True)

        adapter_path = output_dir / "adapter.pt"
        lora_model.save_adapter(str(adapter_path))
        print(f"  Saved adapter: {adapter_path}")

        instruction_path = output_dir / "instruction.txt"
        with open(instruction_path, "w") as f:
            f.write(current_instruction)
        print(f"  Saved instruction: {instruction_path}")

        gepa_opt.save_results(gepa_opt.get_best(), output_dir / "gepa_results.json")

        results_path = output_dir / "training_results.json"
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"  Saved results: {results_path}")

    lora_model.reset_adapter()
    return results


def run_cooptimize_trajectory(
    cohort_name: str,
    train_patients: list[int],
    val_patients: list[int],
    dataset: MIMICTextDataset,
    base_model,
    tokenizer,
    config: TrainConfig,
    device: str = "cuda",
    event_types: set[str] | None = None,
    input_event_types: set[str] | None = None,
    use_api_reflection: bool = False,
    gepa_variant: str = "focused",
) -> dict:
    """Co-optimize GEPA + TinyLoRA: GEPA evolves instructions using the trained adapter.

    Unlike interleaved mode (GEPA on base model), GEPA evaluates candidates against
    the trained adapter so evolved instructions stay on-distribution.

    Structure:
        Phase 0: GEPA seeds (adapter untrained = base model) -> pick best instruction
        Phase 1: GRPO trains adapter with best seed instruction
        For round in 1..N:
            Phase 2a: GEPA evolves instruction using TRAINED ADAPTER
            Phase 2b: If instruction changed: v-decay + GRPO fine-tune
        Final: Save adapter + instruction
    """
    traj = config.trajectory

    print(f"\n{'='*60}")
    print(f"Co-Optimize GEPA + TinyLoRA (trajectory): {cohort_name}")
    print(f"  Rounds: {config.interleaved_rounds}")
    print(f"  GRPO steps/round: {config.grpo_steps_per_round}")
    print(f"  GEPA iters/round: {config.gepa_iters_per_round}")
    gt_types = set(event_types) if event_types else None
    total_gepa = config.interleaved_rounds * config.gepa_iters_per_round
    print(f"  Total GEPA iters: {total_gepa}")
    print(f"  GEPA evaluates: trained adapter (co-optimize)")
    print(f"{'='*60}")

    # Filter valid patients (enough events + target-type events after cutoff)
    valid_train = []
    for p in train_patients:
        pdata = dataset.get_patient_data(p)
        if len(pdata) < traj.min_history + traj.min_future:
            continue
        if gt_types is not None:
            test_cutoff = choose_cutoff(
                pdata, min_history=traj.min_history, min_future=traj.min_future,
                gt_event_types=gt_types, labels=dataset.labels,
                n_predict=traj.n_predict,
            )
            if test_cutoff is None:
                continue
        valid_train.append(p)
    print(f"  Valid train patients: {len(valid_train)}/{len(train_patients)}")

    if len(valid_train) < 4:
        print("  Skipping: not enough valid patients.")
        return {"cohort": cohort_name, "skipped": True}

    # Initialize model + adapter
    lora_model = TinyLoRAModel(
        base_model=base_model,
        r=config.lora.r,
        u=config.lora.u,
        n_tie=config.lora.n_tie,
        target_modules=config.lora.target_modules,
        random_seed=config.lora.random_seed,
    )
    print(lora_model.summary())

    # Ensure train mode (GEPA may have left base_model in eval mode)
    base_model.train()
    base_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    optimizer = torch.optim.Adam(
        lora_model.trainable_parameters(),
        lr=config.learning_rate,
    )

    grpo = GRPOTrainer(
        model=lora_model,
        tokenizer=tokenizer,
        k=config.grpo.k,
        beta=config.grpo.beta,
        eps=config.grpo.eps,
        max_gen_tokens=config.grpo.max_gen_tokens,
        temperature=config.grpo.temperature,
        device=device,
        max_grad_norm=config.max_grad_norm,
        multiline=True,
    )

    # GEPA optimizer — KEY DIFFERENCE: uses lora_model (trained adapter), not base_model
    # Reflection model stays as base_model (clean model for meta-reasoning)
    # API reflection uses Claude for higher-quality prompt mutations
    gepa_opt = TrajectoryGEPAOptimizer(
        model=lora_model,
        tokenizer=tokenizer,
        dataset=dataset,
        train_patients=valid_train,
        val_patients=val_patients,
        config=config.gepa,
        traj_config=traj,
        cohort_name=cohort_name,
        device=device,
        max_gen_tokens=config.grpo.max_gen_tokens,
        input_event_types=input_event_types,
        event_types=event_types,
        reflection_model=base_model,
        use_api_reflection=use_api_reflection,
        gepa_variant=gepa_variant,
        profile_builder=_make_profile_fn(config.trajectory),
    )

    rng = np.random.default_rng(config.seed)

    # Phase 0: Initialize GEPA seeds (adapter untrained = base model)
    print("\n--- Phase 0: Initialize GEPA seeds ---")
    gepa_opt.initialize_seeds()
    best_seed = gepa_opt.get_best()
    current_instruction = best_seed.instruction
    print(f"  Best seed: fitness={best_seed.val_metrics.get('mean_reward', 0):.3f}")

    # Format instruction for use
    if "{n_predict}" in current_instruction:
        instruction_text = current_instruction.format(n_predict=traj.n_predict)
    else:
        instruction_text = current_instruction

    # Baseline eval
    baseline = evaluate_trajectory(
        lora_model, tokenizer, val_patients, dataset, config, device,
        instruction=current_instruction, event_types=event_types,
        input_event_types=input_event_types,
    )
    print_eval_summary(baseline, "BASELINE")

    results = {
        "cohort": cohort_name,
        "mode": "cooptimize",
        "baseline": baseline,
        "rounds": [],
    }

    global_step = 0
    gepa_iteration = 0
    use_chapters = getattr(traj, 'use_patient_chapters', True)

    # Temperature annealing parameters
    t_start = getattr(traj, 'temperature_start', config.grpo.temperature)
    t_end = getattr(traj, 'temperature_end', config.grpo.temperature)

    def _run_grpo_steps(n_steps, total_steps_for_anneal):
        """Run n_steps of GRPO training. Returns list of logged steps."""
        nonlocal global_step
        logged = []
        for local_step in range(1, n_steps + 1):
            global_step += 1

            # Temperature annealing
            progress = global_step / max(total_steps_for_anneal, 1)
            grpo.temperature = t_start + (t_end - t_start) * min(progress, 1.0)

            batch_indices = rng.choice(
                valid_train, size=min(config.batch_size, len(valid_train)), replace=False,
            )

            prompts = []
            target_keys = []
            ground_truth_map = {}

            for pidx in batch_indices:
                pdata = dataset.get_patient_data(int(pidx))
                cutoff = choose_cutoff(
                    pdata,
                    min_history=traj.min_history,
                    min_future=traj.min_future,
                    rng=rng,
                    gt_event_types=gt_types,
                    labels=dataset.labels,
                    n_predict=traj.n_predict,
                )
                if cutoff is None:
                    continue

                # Per-patient chapter summary
                chapter_summary = None
                if use_chapters:
                    _pf = _make_profile_fn(traj)
                    chapter_summary = (_pf(pdata, dataset.labels, cutoff) if _pf
                                       else extract_patient_chapters(pdata, dataset.labels, cutoff)) or None

                prompt, gt_events = build_trajectory_prompt(
                    pdata, dataset.labels, cutoff,
                    n_predict=traj.n_predict,
                    max_events=traj.max_events,
                    instruction=instruction_text,
                    input_event_types=input_event_types,
                    gt_event_types=event_types,
                    patient_chapter_summary=chapter_summary,
                    few_shot_prefix=_v22_few_shot_prefix(traj),
                    use_nl_expansion=getattr(traj, 'use_nl_expansion', False),
                    use_age_prefix=getattr(traj, 'use_age_prefix', True),
                )

                if not gt_events:
                    continue

                key = f"p{pidx}_c{cutoff}"
                prompts.append(prompt)
                target_keys.append(key)
                ground_truth_map[key] = gt_events

            if len(prompts) < 2:
                continue

            reward_fn = _make_trajectory_reward_fn(
                ground_truth_map, traj, event_types=event_types,
                cohort_chapter_probs=locals().get('cohort_chapter_probs'),
                cohort_enrichment=locals().get('cohort_enrichment'),
                steep_override=False,
                use_hit_rate_reward=getattr(traj, 'use_hit_rate_reward', False),
                use_multigran_f1_reward=getattr(traj, 'use_multigran_f1_reward', False),
                residual_reference_map=getattr(traj, 'residual_reference_map', None),
                residual_novel_weight=getattr(traj, 'residual_novel_weight', 1.5),
                residual_overlap_weight=getattr(traj, 'residual_overlap_weight', 0.3),
            )
            try:
                step_result = grpo.train_step(
                    prompts, target_keys, optimizer,
                    reward_fn=reward_fn,
                    should_apply_fn=_parse_rate_check,
                )
            except RuntimeError as e:
                if "does not require grad" in str(e):
                    print(f"  Step {global_step:4d} (L{local_step}) | SKIPPED (no gradient signal)")
                    continue
                raise

            # Parse rate floor: update was skipped inside train_step
            if step_result.skipped:
                print(
                    f"  Step {global_step:4d} (L{local_step}) | "
                    f"SKIPPED (parse rate {step_result.format_parse_rate:.3f} < 0.8)"
                )
                continue

            if local_step % config.log_every == 0:
                print(
                    f"  Step {global_step:4d} (L{local_step}) | "
                    f"Loss: {step_result.loss:7.4f} | "
                    f"Reward: {step_result.mean_reward:.4f} | "
                    f"Parse: {step_result.format_parse_rate:.3f}"
                )
                logged.append({
                    "step": global_step,
                    "loss": step_result.loss,
                    "mean_reward": step_result.mean_reward,
                    "parse_rate": step_result.format_parse_rate,
                })
        return logged

    # Estimate total GRPO steps for temperature annealing
    # Phase 1 + up to interleaved_rounds rounds of GRPO
    total_grpo_estimate = config.grpo_steps_per_round * (1 + config.interleaved_rounds)

    # Phase 1: GRPO trains adapter with best seed instruction (NOT default)
    print(f"\n--- Phase 1: GRPO with seed instruction ({config.grpo_steps_per_round} steps) ---")
    print(f"  Using instruction: {instruction_text[:80]}...")

    _run_grpo_steps(config.grpo_steps_per_round, total_grpo_estimate)

    grpo_eval = evaluate_trajectory(
        lora_model, tokenizer, val_patients, dataset, config, device,
        instruction=current_instruction, event_types=event_types,
        input_event_types=input_event_types,
    )
    print_eval_summary(grpo_eval, "GRPO Phase 1")
    results["phase1_eval"] = grpo_eval

    # Phase 2: Rounds of GEPA evolution + conditional GRPO
    for round_num in range(1, config.interleaved_rounds + 1):
        print(f"\n{'='*60}")
        print(f"=== Co-optimize Round {round_num}/{config.interleaved_rounds} ===")
        print(f"{'='*60}")

        round_result = {"round": round_num}

        # Phase 2a: GEPA evolves instruction using TRAINED ADAPTER
        print(f"\n--- GEPA sub-phase: {config.gepa_iters_per_round} iterations ---")
        for local_iter in range(1, config.gepa_iters_per_round + 1):
            gepa_iteration += 1
            gepa_opt.evolve_step(gepa_iteration)

        # Check for instruction update
        new_best = gepa_opt.get_best()
        instruction_changed = (new_best.instruction != current_instruction)
        if instruction_changed:
            current_instruction = new_best.instruction
            if "{n_predict}" in current_instruction:
                instruction_text = current_instruction.format(n_predict=traj.n_predict)
            else:
                instruction_text = current_instruction

            print(f"  [GEPA R{round_num}] Instruction UPDATED")
            print(f"    New: {instruction_text[:100]}...")

            # Phase 2b: v-decay + GRPO fine-tune with new instruction
            decay = config.v_decay_on_prompt_change
            if decay < 1.0:
                for p in lora_model.trainable_parameters():
                    p.data.mul_(decay)
                print(f"    v-decay applied: {decay}")

            print(f"\n--- GRPO fine-tune: {config.grpo_steps_per_round} steps ---")
            _run_grpo_steps(config.grpo_steps_per_round, total_grpo_estimate)

            grpo_eval = evaluate_trajectory(
                lora_model, tokenizer, val_patients, dataset, config, device,
                instruction=current_instruction, event_types=event_types,
                input_event_types=input_event_types,
            )
            print_eval_summary(grpo_eval, f"GRPO R{round_num}")
            round_result["grpo_eval"] = grpo_eval
        else:
            print(f"  [GEPA R{round_num}] Instruction unchanged, skipping GRPO")

        round_result["instruction_changed"] = instruction_changed
        round_result["current_instruction"] = current_instruction[:200]
        results["rounds"].append(round_result)

    # Final eval
    final_eval = evaluate_trajectory(
        lora_model, tokenizer, val_patients, dataset, config, device,
        instruction=current_instruction, event_types=event_types,
        input_event_types=input_event_types,
    )
    print_eval_summary(final_eval, "FINAL")
    results["final_eval"] = final_eval

    # Save adapter + instruction
    if config.save_adapters:
        output_dir = Path(config.output_dir) / f"{cohort_name}_cooptimize_trajectory"
        output_dir.mkdir(parents=True, exist_ok=True)

        adapter_path = output_dir / "adapter.pt"
        lora_model.save_adapter(str(adapter_path))
        print(f"  Saved adapter: {adapter_path}")

        instruction_path = output_dir / "instruction.txt"
        with open(instruction_path, "w") as f:
            f.write(current_instruction)
        print(f"  Saved instruction: {instruction_path}")

        gepa_opt.save_results(gepa_opt.get_best(), output_dir / "gepa_results.json")

        results_path = output_dir / "training_results.json"
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"  Saved results: {results_path}")

    lora_model.reset_adapter()
    return results


def main():
    parser = argparse.ArgumentParser(description="TinyLoRA + GEPA Trajectory Prediction")
    parser.add_argument(
        "--preset", type=str, default="trajectory_224params",
        choices=list(PRESETS.keys()),
        help="Configuration preset to use",
    )
    parser.add_argument(
        "--mode", type=str, default="tinylora_only",
        choices=["tinylora_only", "gepa_only", "sequential", "interleaved", "cooptimize"],
        help="Training mode",
    )
    parser.add_argument("--cohort-method", type=str, default=None,
                        help="Override cohort method (icd_chapter, embedding, global)")
    parser.add_argument("--cohorts", type=str, nargs="*", default=None,
                        help="Train only specific cohorts (by name)")
    parser.add_argument("--event-types", type=str, nargs="*", default=None,
                        help="Output event types to predict/score (e.g. diagnosis procedure drug lab vital)")
    parser.add_argument("--input-event-types", type=str, nargs="*", default=None,
                        help="Input event types to include in patient history (e.g. diagnosis procedure drug lab vital)")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--embedding-cluster-path", type=str, default=None,
                        help="Override embedding cluster path")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Override output directory")
    parser.add_argument("--target-modules", type=str, nargs="+", default=None,
                        help="Override config.lora.target_modules")
    parser.add_argument("--lora-u", type=int, default=None,
                        help="Override config.lora.u")
    parser.add_argument("--num-steps", type=int, default=None,
                        help="Override number of GRPO training steps")
    parser.add_argument("--learning-rate", type=float, default=None,
                        help="Override learning rate")
    parser.add_argument("--seed", type=int, default=None,
                        help="Override training seed (config.seed and config.lora.random_seed) — for E13 seed variance")
    parser.add_argument("--model-name-override", type=str, default=None,
                        help="Override base LLM (config.model_name), e.g. Qwen/Qwen2.5-14B-Instruct — for E19 larger-backbone")
    parser.add_argument("--cohort-distrib-weight", type=float, default=None,
                        help="Weight for cohort-distribution reward (0-1). Combined: (1-w)*graded + w*distrib")
    parser.add_argument("--api-reflection", action="store_true",
                        help="Use an API-served model for GEPA reflection (requires DATABRICKS_TOKEN and DATABRICKS_BASE_URL)")
    parser.add_argument("--skip-gepa", type=str, default=None,
                        help="Skip GEPA Phase 2, load instruction/guidance from this adapter dir")
    parser.add_argument("--tag-code-status", action="store_true",
                        help="[proposal 1] inject the NEW/RECURRING/RESOLVED status-tagged profile "
                             "(data/code_status.py) in GEPA, training and eval instead of the legacy "
                             "chapter summary")
    parser.add_argument("--status-window-days", type=int, default=365,
                        help="[proposal 1] recency window separating RECURRING from RESOLVED")
    parser.add_argument("--gepa-variant", type=str, default="focused",
                        choices=["ifthen", "focused", "strategy", "conditional", "data_grounded", "broad"],
                        help="GEPA reflection variant")
    parser.add_argument("--use-hit-rate-reward", action="store_true",
                        help="Use v22 multi-granularity Hit Rate reward (chapter+ccsr+clin_group+code)")
    parser.add_argument("--gepa-iterations", type=int, default=None,
                        help="Override GEPA num_iterations (smoke testing)")
    parser.add_argument("--gepa-val-batch-size", type=int, default=None,
                        help="Override GEPA val_batch_size (smoke testing)")
    parser.add_argument("--gepa-train-batch-size", type=int, default=None,
                        help="Override GEPA train_batch_size")
    parser.add_argument("--gepa-early-stop", type=int, default=None,
                        help="Override GEPA early_stop_patience")
    parser.add_argument("--gepa-fitness", type=str, default=None,
                        choices=["ccsr", "chapter", "clinical_group", "multigran", "hit_rate", "hier"],
                        help="Override GEPA fitness function (Phase 2a ablation)")
    parser.add_argument("--grpo-reward", type=str, default=None,
                        choices=["ccsr", "prefix2", "multigran", "hit_rate", "graded", "steep", "exact", "dcg", "rankw", "rankw_steep", "residual"],
                        help="Override GRPO reward function. steep=sharper grading (1.0/0.5/0.2/0.0), "
                             "exact=binary (1.0 exact match, 0.0 else), "
                             "residual=v43 reward against GEPA-only top-K reference (requires --gepa-reference-file)")
    parser.add_argument("--gepa-reference-file", type=str, default=None,
                        help="Path to JSON file mapping patient_idx -> GEPA-only top-K codes "
                             "(used by --grpo-reward residual). Format: {\"123\": [\"I25\", \"E11\", \"N18\"], ...}")
    parser.add_argument("--residual-novel-weight", type=float, default=1.5,
                        help="v43: reward for predicted GT codes NOT in GEPA reference top-K")
    parser.add_argument("--residual-overlap-weight", type=float, default=0.3,
                        help="v43: reward for predicted GT codes IN GEPA reference top-K")
    parser.add_argument("--use-ranked-parser", action="store_true",
                        help="Use parse_ranked_output instead of parse_trajectory_output for reward")
    parser.add_argument("--init-adapter", type=str, default=None,
                        help="Path to adapter dir to initialize from (e.g. adapters_v31_cellC_full). "
                             "Loads emb_N_trajectory/adapter.pt as starting point, skips Phase 1 warmup.")
    parser.add_argument("--ranked-reward", action="store_true",
                        help="Use ranked-retrieval parser for reward computation. "
                             "Expects model output like '1. I25\\n2. E11\\n...' and computes "
                             "graded_match reward on top-3 of the ranked list.")
    parser.add_argument("--ranked-top-k", type=int, default=3,
                        help="For ranked reward, number of top predictions to score.")
    parser.add_argument("--grpo-k", type=int, default=None,
                        help="Override GRPO k (completions per patient). v8 used k=4.")
    parser.add_argument("--train-temp-start", type=float, default=None,
                        help="Override training temperature_start (default from config, usually 1.0).")
    parser.add_argument("--train-temp-end", type=float, default=None,
                        help="Override training temperature_end (default from config, usually 0.7).")
    parser.add_argument("--max-train-patients", type=int, default=None,
                        help="Cap training patients per cohort (Phase 2 smoke)")
    parser.add_argument("--use-residual-reward", action="store_true",
                        help="Enable v10 residual reward (adapter learns delta over GEPA-only baseline)")
    parser.add_argument("--specificity-weight", type=float, default=None,
                        help="Weight for patient_specificity bonus when residual reward is enabled")
    parser.add_argument("--max-gen-tokens", type=int, default=None,
                        help="Override max generation tokens per completion (default 128). Smaller = faster training.")
    args = parser.parse_args()

    config = PRESETS[args.preset]
    if args.cohort_method:
        config.cohort_method = args.cohort_method
    if args.embedding_cluster_path:
        config.embedding_cluster_path = args.embedding_cluster_path
    if args.output_dir:
        config.output_dir = args.output_dir
    if args.target_modules is not None:
        config.lora.target_modules = list(args.target_modules)
    if args.lora_u is not None:
        config.lora.u = args.lora_u
    if args.num_steps is not None:
        config.num_steps = args.num_steps
    if args.learning_rate is not None:
        config.learning_rate = args.learning_rate
    if args.seed is not None:
        config.seed = args.seed
        config.lora.random_seed = args.seed
    if args.model_name_override is not None:
        config.model_name = args.model_name_override
    if args.tag_code_status:
        config.trajectory.tag_code_status = True
        config.trajectory.status_window_days = args.status_window_days
        config.trajectory.use_patient_chapters = True   # the profile slot must be on
    if args.cohort_distrib_weight is not None:
        config.trajectory.cohort_distrib_weight = args.cohort_distrib_weight
    if args.use_residual_reward:
        config.trajectory.use_residual_reward = True
    if args.specificity_weight is not None:
        config.trajectory.specificity_weight = args.specificity_weight
    if args.max_gen_tokens is not None:
        config.grpo.max_gen_tokens = args.max_gen_tokens
    if args.gepa_iterations is not None:
        config.gepa.num_iterations = args.gepa_iterations
    if args.gepa_val_batch_size is not None:
        config.gepa.val_batch_size = args.gepa_val_batch_size
    if args.gepa_train_batch_size is not None:
        config.gepa.train_batch_size = args.gepa_train_batch_size
    if args.gepa_early_stop is not None:
        config.gepa.early_stop_patience = args.gepa_early_stop
    if args.gepa_fitness is not None:
        # Reset all fitness flags then enable the chosen one
        config.trajectory.use_ccsr_f1_reward = False
        config.trajectory.use_chapter_f1_reward = False
        config.trajectory.use_clinical_group_f1_reward = False
        config.trajectory.use_multigran_f1_reward = False
        config.trajectory.use_hit_rate_reward = False
        if args.gepa_fitness == "ccsr":
            config.trajectory.use_ccsr_f1_reward = True
        elif args.gepa_fitness == "chapter":
            config.trajectory.use_chapter_f1_reward = True
        elif args.gepa_fitness == "clinical_group":
            config.trajectory.use_clinical_group_f1_reward = True
        elif args.gepa_fitness == "multigran":
            config.trajectory.use_multigran_f1_reward = True
        elif args.gepa_fitness == "hit_rate":
            config.trajectory.use_hit_rate_reward = True
        # "hier" leaves all flags False → falls through to hier_f1 default

    if args.grpo_k is not None:
        config.grpo.k = args.grpo_k

    if args.train_temp_start is not None:
        config.trajectory.temperature_start = args.train_temp_start
    if args.train_temp_end is not None:
        config.trajectory.temperature_end = args.train_temp_end

    if args.grpo_reward is not None:
        # Override GRPO reward (same flags, different CLI entry point)
        config.trajectory.use_ccsr_f1_reward = False
        config.trajectory.use_prefix2_f1_reward = False
        config.trajectory.use_multigran_f1_reward = False
        config.trajectory.use_hit_rate_reward = False
        if args.grpo_reward == "ccsr":
            config.trajectory.use_ccsr_f1_reward = True
        elif args.grpo_reward == "prefix2":
            config.trajectory.use_prefix2_f1_reward = True
        elif args.grpo_reward == "multigran":
            config.trajectory.use_multigran_f1_reward = True
        elif args.grpo_reward == "hit_rate":
            config.trajectory.use_hit_rate_reward = True
        elif args.grpo_reward == "steep":
            config.trajectory.use_steep_reward = True
        elif args.grpo_reward == "exact":
            config.trajectory.use_exact_reward = True
        elif args.grpo_reward == "dcg":
            config.trajectory.use_dcg_reward = True
            config.trajectory.dcg_max_rank = 5
        elif args.grpo_reward == "rankw":
            config.trajectory.use_rankw_reward = True
            config.trajectory.rankw_weights = (1.0, 0.3, 0.1)
        elif args.grpo_reward == "rankw_steep":
            config.trajectory.use_rankw_reward = True
            config.trajectory.rankw_weights = (1.0, 0.1, 0.03)  # even steeper
        elif args.grpo_reward == "residual":
            # v43: load GEPA reference and configure residual reward
            if not args.gepa_reference_file:
                raise ValueError("--grpo-reward residual requires --gepa-reference-file")
            import json as _json
            with open(args.gepa_reference_file) as _f:
                _ref_raw = _json.load(_f)
            # Normalize JSON keys (str) -> int patient_idx
            config.trajectory.residual_reference_map = {int(k): v for k, v in _ref_raw.items()}
            config.trajectory.residual_novel_weight = args.residual_novel_weight
            config.trajectory.residual_overlap_weight = args.residual_overlap_weight
            print(f"  [v43 residual] loaded {len(config.trajectory.residual_reference_map)} "
                  f"GEPA-only references from {args.gepa_reference_file}")
            print(f"  [v43 residual] novel_weight={args.residual_novel_weight}, "
                  f"overlap_weight={args.residual_overlap_weight}")
        # "graded" leaves all flags False → falls through to compute_trajectory_reward (graded match)

    if args.use_ranked_parser:
        config.trajectory.use_ranked_parser = True

    if args.ranked_reward:
        config.trajectory.use_ranked_parser = True
        config.trajectory.ranked_top_k = args.ranked_top_k

    event_types = set(args.event_types) if args.event_types else None
    input_event_types = set(args.input_event_types) if args.input_event_types else None

    device = args.device if torch.cuda.is_available() else "cpu"

    print(f"{'='*60}")
    print(f"TinyLoRA Trajectory Prediction")
    print(f"  Preset: {args.preset}")
    print(f"  Mode: {args.mode}")
    print(f"  Model: {config.model_name}")
    print(f"  Cohort method: {config.cohort_method}")
    print(f"  Output event types: {sorted(event_types) if event_types else 'all'}")
    print(f"  Input event types:  {sorted(input_event_types) if input_event_types else 'all'}")
    print(f"  Device: {device}")
    print(f"  n_predict: {config.trajectory.n_predict}")
    print(f"  Start time: {datetime.now().isoformat()}")
    print(f"{'='*60}")

    # Load data
    print("\nLoading MIMIC data...")
    dataset = MIMICTextDataset(
        split="train",
        data_dir=Path(config.data_dir),
        max_events=config.max_events,
        min_history=config.min_history,
    )
    print(f"  Patients: {dataset.num_patients}")

    # Assign cohorts
    cohort_kwargs = {"min_cohort_size": config.min_cohort_size}
    if config.cohort_method == "embedding":
        cohort_kwargs["cluster_path"] = config.embedding_cluster_path
        cohort_kwargs["selected_clusters"] = config.selected_clusters
    cohorts = assign_cohorts(dataset, method=config.cohort_method, **cohort_kwargs)
    print_cohort_summary(cohorts)

    # Filter to requested cohorts
    if args.cohorts:
        cohorts = {k: v for k, v in cohorts.items() if k in args.cohorts}
        print(f"\nFiltered to cohorts: {list(cohorts.keys())}")

    # Load base model
    print(f"\nLoading model: {config.model_name}...", flush=True)
    base_model, tokenizer = load_base_model(config)
    print(f"  Model loaded successfully.", flush=True)

    # Dispatch to training mode for each cohort
    all_results = {}
    for cohort_name in sorted(cohorts.keys()):
        train_patients, val_patients = get_cohort_split(
            cohorts[cohort_name], val_fraction=config.val_fraction, seed=config.seed,
        )
        if args.max_train_patients is not None:
            train_patients = train_patients[: args.max_train_patients]
            print(f"  [{cohort_name}] capped train to {len(train_patients)} patients")

        use_api = getattr(args, 'api_reflection', False)
        gepa_var = getattr(args, 'gepa_variant', 'focused')

        if args.mode == "tinylora_only":
            result = train_cohort_trajectory(
                cohort_name, train_patients, val_patients,
                dataset, base_model, tokenizer, config, device,
                event_types=event_types, input_event_types=input_event_types,
            )
        elif args.mode == "gepa_only":
            result = run_gepa_trajectory(
                cohort_name, train_patients, val_patients,
                dataset, base_model, tokenizer, config, device,
                event_types=event_types, input_event_types=input_event_types,
                use_api_reflection=use_api,
                gepa_variant=gepa_var,
            )
        elif args.mode == "sequential":
            result = run_sequential_trajectory(
                cohort_name, train_patients, val_patients,
                dataset, base_model, tokenizer, config, device,
                event_types=event_types, input_event_types=input_event_types,
                use_api_reflection=use_api,
                gepa_source_dir=args.skip_gepa,
                gepa_variant=gepa_var,
                init_adapter_dir=args.init_adapter,
            )
        elif args.mode == "interleaved":
            result = run_interleaved_trajectory(
                cohort_name, train_patients, val_patients,
                dataset, base_model, tokenizer, config, device,
                event_types=event_types, input_event_types=input_event_types,
                use_api_reflection=use_api,
                gepa_variant=gepa_var,
            )
        elif args.mode == "cooptimize":
            result = run_cooptimize_trajectory(
                cohort_name, train_patients, val_patients,
                dataset, base_model, tokenizer, config, device,
                event_types=event_types, input_event_types=input_event_types,
                use_api_reflection=use_api,
                gepa_variant=gepa_var,
            )
        else:
            raise ValueError(f"Unknown mode: {args.mode}")

        all_results[cohort_name] = result

    # Save summary (merge with existing to support parallel per-cohort jobs)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / f"summary_{args.preset}_{args.mode}.json"
    existing = {}
    if summary_path.exists():
        try:
            with open(summary_path) as f:
                existing = json.load(f)
        except (json.JSONDecodeError, IOError):
            existing = {}
    existing.update(all_results)
    with open(summary_path, "w") as f:
        json.dump(existing, f, indent=2, default=str)
    print(f"\nSummary saved to: {summary_path} (cohorts: {list(existing.keys())})")
    print(f"Done. Finished at {datetime.now().isoformat()}")


if __name__ == "__main__":
    main()
