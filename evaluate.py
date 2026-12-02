"""Trajectory evaluation metrics for TinyLoRA per-cohort adapters.

Evaluates generated patient trajectories against actual future events:
- Event accuracy (exact match and type-level)
- Per-category accuracy (diagnosis, procedure, drug, lab)
- Timing MAE and rank correlation
- Parse rate
- Mean trajectory reward

Supports multi-cutoff evaluation: evaluate the same patients at multiple
positions in their timeline (e.g. 0.3, 0.5, 0.7) for fair comparison
with teacher-forced baselines like Delphi.
"""

import numpy as np
import torch
from collections import defaultdict
from scipy import stats as scipy_stats

from data.prepare_trajectory import (
    MIMICTextDataset,
    build_trajectory_prompt,
    parse_trajectory_output,
    parse_event_label,
    choose_cutoff,
    format_ground_truth_as_text,
    format_event,
    extract_patient_chapters,
)
from rewards import (
    compute_trajectory_reward,
    compute_trajectory_reward_detailed,
    event_match_score,
    timing_match_score,
    value_match_score,
    DEFAULT_REWARD_WEIGHTS,
)
from config import TrainConfig
from trajectory_metrics import compute_patient_set_metrics
from distrib_schema import StandardEvent, PatientPrediction


def _build_filtered_ground_truth(
    patient_data, cutoff_idx, labels, n_predict, event_types,
):
    """Build ground truth filtered to specified event types."""
    future = patient_data[cutoff_idx:]
    ground_truth = []
    for row in future:
        if len(ground_truth) >= n_predict:
            break
        token_id = int(row[2])
        if token_id < 0 or token_id >= len(labels):
            continue
        label = labels[token_id]
        if label in ("Padding", "No event"):
            continue
        parsed = parse_event_label(label)
        if parsed["type"] in ("special", "unknown"):
            continue
        if parsed["type"] not in event_types:
            continue
        ground_truth.append({
            "age_days": int(row[1]),
            "event_type": parsed["type"],
            "event_code": parsed.get("code", parsed.get("name", "")),
            "icd_version": parsed.get("version", ""),
            "raw_label": label,
            "formatted": format_event(label),
        })
    return ground_truth


def _make_empty_accumulators():
    """Create a fresh set of metric accumulators."""
    return {
        "total_reward": 0.0,
        "total_event_score": 0.0,
        "total_timing_score": 0.0,
        "total_parse_score": 0.0,
        "graded_matches": [],
        "type_f1s": [],
        "icd_chapter_f1s": [],
        "code_f1s": [],
        "pred_diversities": [],
        "n_evaluated": 0,
        "total_positions": 0,
        "exact_matches": 0,
        "type_matches": 0,
        "per_category": defaultdict(lambda: {
            "exact": 0, "type_correct": 0, "total": 0,
            "timing_diffs": [],
        }),
        "all_pred_ages": [],
        "all_actual_ages": [],
        "timing_diffs": [],
        "total_lines": 0,
        "parsed_lines": 0,
        "n_unparseable_patients": 0,
        "per_icd_chapter": defaultdict(lambda: {"correct": 0, "total": 0}),
    }


def _finalize_accumulators(acc):
    """Convert raw accumulators into a summary metrics dict."""
    n_evaluated = acc["n_evaluated"]
    total_positions = acc["total_positions"]

    if n_evaluated == 0:
        return {
            "mean_reward": 0.0,
            "event_only_reward": 0.0,
            "event_accuracy": 0.0,
            "type_accuracy": 0.0,
            "timing_mae": 0.0,
            "timing_rank_correlation": 0.0,
            "parse_rate": 0.0,
            "n_eval": 0,
        }

    # Timing rank correlation
    timing_rank_corr = 0.0
    if len(acc["all_pred_ages"]) >= 3:
        try:
            corr, _ = scipy_stats.spearmanr(acc["all_pred_ages"], acc["all_actual_ages"])
            if not np.isnan(corr):
                timing_rank_corr = float(corr)
        except Exception:
            pass

    # Per-category summary
    per_cat_summary = {}
    for etype, counts in acc["per_category"].items():
        t = counts["total"]
        diffs = counts["timing_diffs"]
        per_cat_summary[etype] = {
            "exact_accuracy": counts["exact"] / t if t > 0 else 0,
            "type_accuracy": counts["type_correct"] / t if t > 0 else 0,
            "timing_mae": float(np.mean(diffs)) if diffs else 0,
            "total": t,
        }

    # Event-only reward: excludes timing component to remove teacher-forced bias
    avg_event = acc["total_event_score"] / n_evaluated
    avg_parse = acc["total_parse_score"] / n_evaluated
    event_only_reward = 0.8 * avg_event + 0.2 * avg_parse

    return {
        "mean_reward": acc["total_reward"] / n_evaluated,
        "event_only_reward": event_only_reward,
        "avg_event_score": acc["total_event_score"] / n_evaluated,
        "avg_timing_score": acc["total_timing_score"] / n_evaluated,
        "event_accuracy": acc["exact_matches"] / max(total_positions, 1),
        "type_accuracy": acc["type_matches"] / max(total_positions, 1),
        "timing_mae": float(np.mean(acc["timing_diffs"])) if acc["timing_diffs"] else 0,
        "timing_rank_correlation": timing_rank_corr,
        "parse_rate": acc["parsed_lines"] / max(acc["total_lines"], 1),
        "n_eval": n_evaluated,
        "n_unparseable_patients": acc["n_unparseable_patients"],
        "graded_match": float(np.mean(acc["graded_matches"])) if acc["graded_matches"] else 0.0,
        "type_f1": float(np.mean(acc["type_f1s"])) if acc["type_f1s"] else 0.0,
        "icd_chapter_f1": float(np.mean(acc["icd_chapter_f1s"])) if acc["icd_chapter_f1s"] else 0.0,
        "code_f1": float(np.mean(acc["code_f1s"])) if acc["code_f1s"] else 0.0,
        "pred_diversity": float(np.mean(acc["pred_diversities"])) if acc["pred_diversities"] else 0.0,
        "per_category": per_cat_summary,
        "per_icd_chapter": {
            ch: {
                "accuracy": counts["correct"] / counts["total"] if counts["total"] > 0 else 0,
                "correct": counts["correct"],
                "total": counts["total"],
            }
            for ch, counts in acc["per_icd_chapter"].items()
        },
    }


def _accumulate_patient_result(
    acc, predicted, ground_truth, gen_text, traj,
):
    """Score one (patient, cutoff) result and accumulate into acc."""
    weights = traj.reward_weights or DEFAULT_REWARD_WEIGHTS
    w_event = weights.get("event", 0.5)
    w_timing = weights.get("timing", 0.3)
    w_value = weights.get("value", 0.1)
    w_parse = weights.get("parse", 0.1)

    if not predicted:
        acc["n_unparseable_patients"] += 1

    n_pos = len(ground_truth)
    pos_total_event = 0.0
    pos_total_timing = 0.0
    pos_total_value = 0.0
    pos_total_parse = 0.0
    per_position = []

    for i in range(n_pos):
        actual = ground_truth[i]
        pos_info = {"position": i, "actual_type": actual["event_type"], "actual_code": actual["event_code"]}

        if i < len(predicted):
            pred = predicted[i]
            parse_score = 1.0 if pred.event_type != "unknown" else 0.5
            e_score = event_match_score(pred, actual)
            t_score = timing_match_score(pred.age_days, actual["age_days"], tau=traj.timing_tau)
            v_score = value_match_score(pred.value, None)

            pos_info.update({
                "pred_type": pred.event_type, "pred_code": pred.event_code,
                "event_score": e_score, "timing_score": t_score,
                "value_score": v_score, "parse_score": parse_score,
                "timing_diff_days": abs(pred.age_days - actual["age_days"]),
            })
        else:
            e_score = t_score = v_score = parse_score = 0.0
            pos_info.update({
                "pred_type": None, "pred_code": None,
                "event_score": 0.0, "timing_score": 0.0,
                "value_score": 0.0, "parse_score": 0.0,
            })

        pos_total_event += e_score
        pos_total_timing += t_score
        pos_total_value += v_score
        pos_total_parse += parse_score
        per_position.append(pos_info)

    avg_e = pos_total_event / n_pos
    avg_t = pos_total_timing / n_pos
    avg_v = pos_total_value / n_pos
    avg_p = pos_total_parse / n_pos
    reward = w_event * avg_e + w_timing * avg_t + w_value * avg_v + w_parse * avg_p

    acc["total_reward"] += reward
    acc["total_event_score"] += avg_e
    acc["total_timing_score"] += avg_t
    acc["total_parse_score"] += avg_p
    acc["n_evaluated"] += 1

    # Per-position analysis
    for pos_info in per_position:
        acc["total_positions"] += 1
        idx = pos_info["position"]
        actual = ground_truth[idx]
        atype = actual["event_type"]

        acc["per_category"][atype]["total"] += 1

        if pos_info.get("event_score", 0) == 1.0:
            acc["exact_matches"] += 1
            acc["per_category"][atype]["exact"] += 1

        if pos_info.get("event_score", 0) >= 0.1:
            acc["type_matches"] += 1
            acc["per_category"][atype]["type_correct"] += 1

        if pos_info.get("timing_diff_days") is not None:
            diff = pos_info["timing_diff_days"]
            acc["timing_diffs"].append(diff)
            acc["per_category"][atype]["timing_diffs"].append(diff)

        # For rank correlation
        if idx < len(predicted):
            acc["all_pred_ages"].append(predicted[idx].age_days)
            acc["all_actual_ages"].append(actual["age_days"])

    # Count parse lines
    gen_lines = [l.strip() for l in gen_text.strip().split("\n") if l.strip()]
    acc["total_lines"] += len(gen_lines)
    acc["parsed_lines"] += len(predicted)

    # Per-ICD-chapter tracking (ground truth chapter vs predicted chapter)
    for i in range(min(len(ground_truth), len(predicted))):
        actual_code = ground_truth[i].get("event_code", "")
        pred_code = predicted[i].event_code or ""
        actual_ch = actual_code[0].upper() if actual_code and actual_code[0].isalpha() else ""
        pred_ch = pred_code[0].upper() if pred_code and pred_code[0].isalpha() else ""
        if actual_ch:
            acc["per_icd_chapter"][actual_ch]["total"] += 1
            if pred_ch == actual_ch:
                acc["per_icd_chapter"][actual_ch]["correct"] += 1

    # Graded match (set-based bipartite matching)
    pred_std = [
        StandardEvent(
            age_days=p.age_days, event_type=p.event_type,
            event_code=p.event_code, icd_version=p.icd_version,
        )
        for p in predicted
    ]
    gt_std = [
        StandardEvent(
            age_days=d["age_days"], event_type=d["event_type"],
            event_code=d["event_code"], icd_version=d.get("icd_version", ""),
        )
        for d in ground_truth
    ]
    if pred_std:
        pp = PatientPrediction(
            patient_idx=0, cutoff_idx=0, cutoff_fraction=0.0,
            n_history_events=0, n_future_events=len(gt_std),
            predicted=pred_std, ground_truth=gt_std,
        )
        pm = compute_patient_set_metrics(pp)
        acc["graded_matches"].append(pm["graded_match"])
        acc["type_f1s"].append(pm["type"]["f1"])
        acc["icd_chapter_f1s"].append(pm["icd_chapter"]["f1"])
        acc["code_f1s"].append(pm["code"]["f1"])
        acc["pred_diversities"].append(pm["pred_diversity"]["code_diversity"])
    else:
        acc["graded_matches"].append(0.0)
        acc["type_f1s"].append(0.0)
        acc["icd_chapter_f1s"].append(0.0)
        acc["code_f1s"].append(0.0)
        acc["pred_diversities"].append(0.0)


@torch.no_grad()
def evaluate_trajectory(
    model,
    tokenizer,
    val_patients: list[int],
    dataset: MIMICTextDataset,
    config: TrainConfig,
    device: str = "cuda",
    max_eval_patients: int = 100,
    instruction: str = None,
    clinical_guidance: str = "",
    seed: int = 42,
    event_types: set[str] | None = None,
    input_event_types: set[str] | None = None,
    use_patient_chapters: bool | None = None,
) -> dict:
    """Evaluate trajectory prediction quality on validation patients.

    Supports multi-cutoff evaluation via config.trajectory.eval_cutoff_fractions.
    When set, evaluates each patient at multiple timeline positions and reports
    both global (aggregated) and per-cutoff metrics.

    Args:
        model: TinyLoRA-adapted model (or base model).
        tokenizer: HuggingFace tokenizer.
        val_patients: List of patient indices to evaluate.
        dataset: MIMIC dataset.
        config: Training configuration.
        device: Device to run on.
        max_eval_patients: Max patients to evaluate.
        instruction: Custom instruction (from GEPA). If None, uses default.
        seed: Random seed for reproducibility.
        event_types: If set, only predict/score these event types in output
            (e.g. {"diagnosis", "procedure"}). None means all.
        input_event_types: If set, only include these event types in history prompt
            (e.g. {"diagnosis", "drug", "lab", "vital"}). None means all.

    Returns:
        Dict with comprehensive trajectory metrics. When multi-cutoff is active,
        includes a "per_cutoff" key mapping each fraction to its own metrics.
    """
    model.eval()
    traj = config.trajectory

    # Format {n_predict} placeholder if present (GEPA seed prompts contain it)
    if instruction and "{n_predict}" in instruction:
        instruction = instruction.format(n_predict=traj.n_predict)

    has_chat_template = hasattr(tokenizer, "chat_template") and tokenizer.chat_template is not None

    patients = val_patients[:max_eval_patients]

    # Resolve use_patient_chapters: explicit param > config flag > default True
    _use_chapters = use_patient_chapters if use_patient_chapters is not None else getattr(traj, 'use_patient_chapters', True)

    # Determine cutoff fractions
    cutoff_fractions = traj.eval_cutoff_fractions or [traj.cutoff_fraction]

    # Global accumulators (across all cutoffs)
    global_acc = _make_empty_accumulators()

    # Per-cutoff accumulators
    per_cutoff_acc = {frac: _make_empty_accumulators() for frac in cutoff_fractions}

    for pidx in patients:
        pdata = dataset.get_patient_data(int(pidx))

        for frac in cutoff_fractions:
            cutoff = choose_cutoff(
                pdata,
                min_history=traj.min_history,
                min_future=traj.min_future,
                fixed_fraction=frac,
            )
            if cutoff is None:
                continue

            instr = instruction if instruction else None

            # Per-patient chapter summary
            chapter_summary = None
            if _use_chapters:
                chapter_summary = extract_patient_chapters(
                    pdata, dataset.labels, cutoff
                ) or None

            # Build ground truth — filtered if event_types specified
            guidance = clinical_guidance or None
            prompt, ground_truth = build_trajectory_prompt(
                pdata, dataset.labels, cutoff,
                n_predict=traj.n_predict,
                max_events=traj.max_events,
                instruction=instr,
                input_event_types=input_event_types,
                gt_event_types=event_types,
                clinical_guidance=guidance,
                patient_chapter_summary=chapter_summary,
            )

            if not ground_truth:
                continue

            # Format with chat template
            if has_chat_template:
                formatted = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False, add_generation_prompt=True,
                )
            else:
                formatted = prompt

            inputs = tokenizer(
                formatted, return_tensors="pt", truncation=True, max_length=4096,
            ).to(device)

            # Sample k=4 completions, keep best parse (matches GRPO mechanism)
            outputs = model.generate(
                **inputs,
                max_new_tokens=config.grpo.max_gen_tokens,
                do_sample=True,
                temperature=0.7,
                num_return_sequences=4,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )

            prompt_len = inputs["input_ids"].shape[1]
            best_parsed = []
            best_gen_text = ""
            for seq in outputs:
                gen_tokens = seq[prompt_len:]
                candidate_text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
                candidate_parsed = parse_trajectory_output(candidate_text)
                if len(candidate_parsed) > len(best_parsed):
                    best_parsed = candidate_parsed
                    best_gen_text = candidate_text

            gen_text = best_gen_text
            predicted = best_parsed

            # Filter predictions by event type if specified
            if event_types:
                predicted = [p for p in predicted if p.event_type in event_types]
                predicted = predicted[:traj.n_predict]

            # Accumulate into both global and per-cutoff
            _accumulate_patient_result(global_acc, predicted, ground_truth, gen_text, traj)
            _accumulate_patient_result(per_cutoff_acc[frac], predicted, ground_truth, gen_text, traj)

    # Finalize
    result = _finalize_accumulators(global_acc)

    # Add per-cutoff breakdown if using multiple cutoffs
    if len(cutoff_fractions) > 1:
        result["per_cutoff"] = {
            frac: _finalize_accumulators(per_cutoff_acc[frac])
            for frac in cutoff_fractions
        }

    return result


def print_eval_summary(metrics: dict, label: str = "EVAL"):
    """Print a formatted evaluation summary."""
    gm = metrics.get('graded_match', 0)
    tf1 = metrics.get('type_f1', 0)
    icf1 = metrics.get('icd_chapter_f1', 0)
    cf1 = metrics.get('code_f1', 0)
    div = metrics.get('pred_diversity', 0)
    print(f"  [{label}] "
          f"GradedMatch: {gm:.4f} | TypeF1: {tf1:.4f} | ICDChapF1: {icf1:.4f} | CodeF1: {cf1:.4f} | "
          f"Diversity: {div:.4f} | "
          f"TimingMAE: {metrics['timing_mae']:.1f}d | "
          f"Parse: {metrics['parse_rate']:.4f} | "
          f"N: {metrics['n_eval']}")

    per_cat = metrics.get("per_category", {})
    if per_cat:
        print(f"  Per-category:")
        for etype, stats in sorted(per_cat.items()):
            print(f"    {etype:12s}: exact={stats['exact_accuracy']:.3f} "
                  f"type={stats['type_accuracy']:.3f} "
                  f"timing_mae={stats['timing_mae']:.1f}d "
                  f"n={stats['total']}")

    # Per-ICD-chapter accuracy
    per_ch = metrics.get("per_icd_chapter", {})
    if per_ch:
        # Sort by total count descending, show top chapters
        sorted_chs = sorted(per_ch.items(), key=lambda x: x[1]["total"], reverse=True)
        ch_strs = [f"{ch}={v['accuracy']:.0%}({v['total']})" for ch, v in sorted_chs if v["total"] >= 3]
        if ch_strs:
            total_correct = sum(v["correct"] for v in per_ch.values())
            total_all = sum(v["total"] for v in per_ch.values())
            macro_acc = total_correct / total_all if total_all > 0 else 0
            print(f"  ICD chapter accuracy: {macro_acc:.1%} overall | {' '.join(ch_strs)}")

    # Per-cutoff breakdown
    per_cutoff = metrics.get("per_cutoff", {})
    if per_cutoff:
        print(f"  Per-cutoff breakdown:")
        for frac in sorted(per_cutoff.keys()):
            m = per_cutoff[frac]
            print(f"    cutoff={frac:.1f}: "
                  f"EventAcc={m['event_accuracy']:.4f} "
                  f"TypeAcc={m['type_accuracy']:.4f} "
                  f"TimingMAE={m['timing_mae']:.1f}d "
                  f"Parse={m['parse_rate']:.4f} "
                  f"N={m['n_eval']}")
