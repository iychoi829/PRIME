"""AUC evaluation with soft-merge TinyLoRA adapters (K=10 cohorts).

For each test patient:
  1. Compute embedding similarity to each cohort centroid
  2. Merge v_params as weighted average: v_merged = sum(w_i * v_i)
  3. Use highest-weighted cohort's instruction + clinical guidance
  4. Generate K=20 trajectory samples
  5. Compute per-disease-group AUC

Usage:
    python scripts/eval_auc_softmerge.py \\
        --max-patients 200 --k-samples 20
"""

import os
# Respect the caller's HF_HOME (set it to a disk with ~20 GB free).
_HF_HOME = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))

import sys
import json
import argparse
import time
import numpy as np
import torch
from pathlib import Path
from datetime import datetime

# Path setup
_LOCAL_DIR = str(Path(__file__).resolve().parent.parent)
_TINYLORA_ROOT = Path(
    os.environ.get("TINYLORA_ROOT",
                    str(Path(__file__).resolve().parents[1] / "third_party" / "tinylora"))
)
if _LOCAL_DIR not in sys.path:
    sys.path.insert(0, _LOCAL_DIR)
if str(_TINYLORA_ROOT) not in sys.path:
    sys.path.append(str(_TINYLORA_ROOT))

from config import TrainConfig, PRESETS
from data.prepare_trajectory import (
    MIMICTextDataset,
    build_trajectory_prompt,
    parse_trajectory_output,
    choose_cutoff,
    parse_event_label,
    extract_patient_chapters,
)

# Re-assert local dir priority (Delphi imports can shift sys.path)
if sys.path[0] != _LOCAL_DIR:
    if _LOCAL_DIR in sys.path:
        sys.path.remove(_LOCAL_DIR)
    sys.path.insert(0, _LOCAL_DIR)

from auc_eval import build_event_group_map, compute_auc_results, save_auc_records, normalize_event_groups


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ADAPTER_DIR = ""
TRAIN_CLUSTER_PATH = ""
TEST_EMB_PATH = ""
TEST_CLUSTER_PATH = ""


# ---------------------------------------------------------------------------
# Soft merge helpers
# ---------------------------------------------------------------------------

def load_adapter_vparams(adapter_path: str) -> list[torch.Tensor]:
    state = torch.load(adapter_path, map_location="cpu", weights_only=True)
    return [p.clone() for p in state["v_params"]]


def compute_merge_weights(
    patient_emb: np.ndarray,
    centroids: np.ndarray,
    temperature: float = 1.0,
) -> np.ndarray:
    """Softmax weights based on negative L2 distance to centroids."""
    dists = np.linalg.norm(centroids - patient_emb, axis=1)
    logits = -dists / temperature
    logits -= logits.max()
    exp_logits = np.exp(logits)
    return exp_logits / exp_logits.sum()


def merge_vparams(
    all_vparams: list[list[torch.Tensor]],
    weights: np.ndarray,
) -> list[torch.Tensor]:
    """Weighted average of v_params across cohorts."""
    n_params = len(all_vparams[0])
    merged = []
    for i in range(n_params):
        v = torch.zeros_like(all_vparams[0][i])
        for cid in range(len(all_vparams)):
            if all_vparams[cid] is not None:
                v += weights[cid] * all_vparams[cid][i]
        merged.append(v)
    return merged


def apply_vparams(model, vparams: list[torch.Tensor]):
    for param, new_v in zip(model.v_params, vparams):
        param.data.copy_(new_v)


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate_k_samples(
    model, tokenizer, prompt,
    k=20, batch_size=10, max_new_tokens=256,
    temperature=0.7, device="cuda",
) -> list[str]:
    """Generate K trajectory samples."""
    if hasattr(tokenizer, "chat_template") and tokenizer.chat_template is not None:
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True,
        )
    else:
        formatted = prompt

    inputs = tokenizer(
        formatted, return_tensors="pt", truncation=True, max_length=4096
    ).to(device)
    prompt_len = inputs["input_ids"].shape[1]
    all_texts = []

    for batch_start in range(0, k, batch_size):
        batch_k = min(batch_size, k - batch_start)
        batch_ids = inputs["input_ids"].expand(batch_k, -1)
        batch_mask = inputs["attention_mask"].expand(batch_k, -1)

        outputs = model.generate(
            input_ids=batch_ids,
            attention_mask=batch_mask,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )

        for i in range(batch_k):
            gen_tokens = outputs[i][prompt_len:]
            text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
            all_texts.append(text)

    return all_texts


# ---------------------------------------------------------------------------
# Ground truth extraction
# ---------------------------------------------------------------------------

def extract_ground_truth_groups(
    patient_data: np.ndarray,
    cutoff_idx: int,
    labels: list,
    n_predict: int,
) -> list[str]:
    """Extract disease group names from ground truth future events."""
    future = patient_data[cutoff_idx:]
    groups = set()
    n_events = 0
    for row in future:
        tid = int(row[2])
        if tid < 0 or tid >= len(labels):
            continue
        label = labels[tid]
        if label in ("Padding", "No event"):
            continue
        parsed = parse_event_label(label)
        if parsed["type"] == "special":
            continue
        # Only count diagnoses
        if parsed["type"] != "diagnosis":
            continue

        code = parsed.get("code", parsed.get("name", ""))
        icd_ver = parsed.get("version", "")
        event_groups = build_event_group_map(parsed["type"], code, icd_ver)
        groups.update(event_groups)

        n_events += 1
        if n_events >= n_predict:
            break
    return sorted(groups)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(description="Soft-merge TinyLoRA AUC evaluation")
    parser.add_argument("--preset", default="clinical_k10", choices=list(PRESETS.keys()))
    parser.add_argument("--adapter-dir", default=ADAPTER_DIR)
    parser.add_argument("--n-cohorts", type=int, default=10)
    parser.add_argument("--k-samples", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--n-predict", type=int, default=3)
    parser.add_argument("--cutoff-fractions", nargs="+", type=float, default=[0.3, 0.5, 0.7])
    parser.add_argument("--max-patients", type=int, default=3000)
    parser.add_argument("--max-gen-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--merge-temperature", type=float, default=1.0,
                        help="Temperature for softmax merge weights (lower = sharper)")
    parser.add_argument("--output", default="results/auc_k10_softmerge.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-adapter", action="store_true",
                        help="Skip adapter loading — evaluate base Qwen model only (diagnostic baseline)")
    parser.add_argument("--instruction-file", type=str, default=None,
                        help="Load instruction from text file (overrides cohort instructions)")
    parser.add_argument("--no-guidance", action="store_true",
                        help="Skip clinical_guidance entirely (for prompt ablation)")
    parser.add_argument("--patient-chapters", action="store_true",
                        help="Compute per-patient ICD chapter summary and inject into prompt (Variant B)")
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    config = PRESETS[args.preset]
    adapter_dir = Path(args.adapter_dir)

    print("=" * 70)
    print("  Soft-Merge TinyLoRA AUC Evaluation")
    print("=" * 70)
    print(f"  Cohorts:           0-{args.n_cohorts - 1}")
    print(f"  K samples:         {args.k_samples}")
    print(f"  n_predict:         {args.n_predict}")
    print(f"  Max patients:      {args.max_patients}")
    print(f"  Merge temperature: {args.merge_temperature}")
    print(f"  Cutoff fractions:  {args.cutoff_fractions}")
    if args.instruction_file:
        print(f"  Instruction file:  {args.instruction_file}")
    if args.no_guidance:
        print(f"  Clinical guidance: DISABLED")
    if args.patient_chapters:
        print(f"  Patient chapters:  ENABLED (per-patient ICD chapter injection)")
    print("=" * 70)

    # Load custom instruction if provided
    custom_instruction = None
    if args.instruction_file:
        custom_instruction = Path(args.instruction_file).read_text().strip()

    # ------------------------------------------------------------------
    # Load test dataset
    # ------------------------------------------------------------------
    print("\nLoading test dataset (split=val)...")
    dataset = MIMICTextDataset(
        split="val",
        data_dir=Path(config.data_dir),
        max_events=config.max_events,
        min_history=config.min_history,
    )
    labels = dataset.labels
    print(f"  {dataset.num_patients} patients")

    # ------------------------------------------------------------------
    # Load centroids and test embeddings
    # ------------------------------------------------------------------
    print("\nLoading centroids and test embeddings...")
    train_clust = np.load(TRAIN_CLUSTER_PATH)
    centroids = train_clust["centroids"]  # (10, 768)
    print(f"  Centroids: {centroids.shape}")

    test_emb_data = np.load(TEST_EMB_PATH)
    test_embeddings = test_emb_data["embeddings"]  # (N, 768)
    test_patient_indices = test_emb_data["patient_indices"]
    test_idx_to_pos = {int(pid): i for i, pid in enumerate(test_patient_indices)}
    print(f"  Test embeddings: {test_embeddings.shape}")

    # ------------------------------------------------------------------
    # Load all adapters and instructions
    # ------------------------------------------------------------------
    no_adapter = getattr(args, 'no_adapter', False)
    all_vparams = []
    all_instructions = []
    all_guidance = []

    if no_adapter:
        print("\n[--no-adapter] Skipping adapter loading — base model only")
        for cid in range(args.n_cohorts):
            all_vparams.append(None)
            # Still load instructions/guidance for prompt construction
            ip = adapter_dir / f"emb_{cid}_sequential_trajectory" / "instruction_full.txt"
            gp = adapter_dir / f"emb_{cid}_sequential_trajectory" / "clinical_guidance.txt"
            all_instructions.append(ip.read_text().strip() if ip.exists() else None)
            all_guidance.append(gp.read_text().strip() if gp.exists() else None)
    else:
        print("\nLoading adapters and instructions...")
        for cid in range(args.n_cohorts):
            ap = adapter_dir / f"emb_{cid}_trajectory" / "adapter.pt"
            ip = adapter_dir / f"emb_{cid}_sequential_trajectory" / "instruction_full.txt"
            gp = adapter_dir / f"emb_{cid}_sequential_trajectory" / "clinical_guidance.txt"

            if ap.exists():
                vp = load_adapter_vparams(str(ap))
                all_vparams.append(vp)
                print(f"  Cohort {cid}: adapter loaded ({len(vp)} v_params)")
            else:
                all_vparams.append(None)
                print(f"  Cohort {cid}: NO ADAPTER")

            all_instructions.append(ip.read_text().strip() if ip.exists() else None)
            all_guidance.append(gp.read_text().strip() if gp.exists() else None)

        n_loaded = sum(1 for v in all_vparams if v is not None)
        print(f"  {n_loaded}/{args.n_cohorts} adapters loaded")

        if n_loaded == 0:
            print("ERROR: No adapters found")
            return

    # ------------------------------------------------------------------
    # Load base model with TinyLoRA wrapper
    # ------------------------------------------------------------------
    print(f"\nLoading model: {config.model_name}...")
    from train import load_base_model
    from tinylora import TinyLoRAModel

    base_model, tokenizer = load_base_model(config)

    if no_adapter:
        # Use base model directly (wrapped in TinyLoRA with zeroed adapter for API compat)
        lora_model = TinyLoRAModel(
            base_model=base_model,
            r=config.lora.r,
            u=config.lora.u,
            n_tie=config.lora.n_tie,
            target_modules=config.lora.target_modules,
            random_seed=config.lora.random_seed,
        )
        # Zero out all v_params so adapter has no effect
        for p in lora_model.v_params:
            p.data.zero_()
        lora_model.eval()
        print(f"  Base model ready (adapter zeroed — no effect)")
    else:
        lora_model = TinyLoRAModel(
            base_model=base_model,
            r=config.lora.r,
            u=config.lora.u,
            n_tie=config.lora.n_tie,
            target_modules=config.lora.target_modules,
            random_seed=config.lora.random_seed,
        )
        # Load first available adapter to initialize structure
        for cid in range(args.n_cohorts):
            if all_vparams[cid] is not None:
                apply_vparams(lora_model, all_vparams[cid])
                break
        lora_model.eval()
        print(f"  Model ready ({lora_model.num_trainable_params()} trainable params)")

    # ------------------------------------------------------------------
    # Select test patients
    # ------------------------------------------------------------------
    print("\nSelecting test patients...")
    rng = np.random.default_rng(args.seed)

    # Use all test patients that have embeddings
    # Dataset indices are 0..num_patients-1, matching patient_indices in the embedding file
    all_test_pids = [int(pid) for pid in test_patient_indices if int(pid) < dataset.num_patients]

    if len(all_test_pids) > args.max_patients:
        all_test_pids = rng.choice(all_test_pids, args.max_patients, replace=False).tolist()

    print(f"  {len(all_test_pids)} test patients selected")

    # ------------------------------------------------------------------
    # Evaluate
    # ------------------------------------------------------------------
    all_records = []
    n_ok = 0
    n_skip = 0
    t0 = time.time()

    for p_idx_in_list, pidx in enumerate(all_test_pids):
        pidx = int(pidx)

        # Get patient embedding
        pos = test_idx_to_pos.get(pidx)
        if pos is None:
            n_skip += 1
            continue
        patient_emb = test_embeddings[pos]

        # Compute soft merge weights
        weights = compute_merge_weights(patient_emb, centroids, args.merge_temperature)

        if not no_adapter:
            # Merge adapters
            merged_v = merge_vparams(all_vparams, weights)
            apply_vparams(lora_model, merged_v)

        # Use instruction from highest-weighted cohort (or custom override)
        top_cohort = int(np.argmax(weights))
        instruction = custom_instruction if custom_instruction else all_instructions[top_cohort]
        guidance = None if args.no_guidance else all_guidance[top_cohort]

        pdata = dataset.get_patient_data(pidx)

        for frac in args.cutoff_fractions:
            cutoff = choose_cutoff(
                pdata,
                min_history=config.min_history,
                min_future=1,
                fixed_fraction=frac,
            )
            if cutoff is None:
                n_skip += 1
                continue

            # Ground truth groups (diagnosis only)
            gt_groups = extract_ground_truth_groups(
                pdata, cutoff, labels, args.n_predict,
            )
            if not gt_groups:
                n_skip += 1
                continue

            # Compute per-patient chapter summary if requested
            chapter_summary = None
            if args.patient_chapters:
                chapter_summary = extract_patient_chapters(pdata, labels, cutoff)

            # Build prompt
            prompt, _ = build_trajectory_prompt(
                pdata, labels, cutoff,
                n_predict=args.n_predict,
                max_events=config.max_events,
                instruction=instruction,
                clinical_guidance=guidance,
                patient_chapter_summary=chapter_summary,
            )

            # Generate K samples
            sample_texts = generate_k_samples(
                lora_model, tokenizer, prompt,
                k=args.k_samples,
                batch_size=args.batch_size,
                max_new_tokens=args.max_gen_tokens,
                temperature=args.temperature,
                device=device,
            )

            # Parse samples → count disease group occurrences
            group_counts = {}
            for text in sample_texts:
                parsed_events = parse_trajectory_output(text)
                sample_groups = set()
                for pe in parsed_events[:args.n_predict]:
                    if pe.event_type == "diagnosis":
                        eg = build_event_group_map(pe.event_type, pe.event_code, pe.icd_version)
                        sample_groups.update(eg)
                for g in sample_groups:
                    group_counts[g] = group_counts.get(g, 0) + 1

            group_probs = {g: cnt / args.k_samples for g, cnt in group_counts.items()}

            all_records.append({
                "patient_idx": pidx,
                "cutoff_fraction": frac,
                "group_probs": group_probs,
                "ground_truth_groups": gt_groups,
                "top_cohort": top_cohort,
                "merge_weights": {str(i): float(w) for i, w in enumerate(weights)},
            })
            n_ok += 1

        # Progress
        if (p_idx_in_list + 1) % 10 == 0:
            elapsed = time.time() - t0
            rate = (p_idx_in_list + 1) / elapsed * 60
            print(f"  [{p_idx_in_list + 1}/{len(all_test_pids)}] "
                  f"{n_ok} records, {n_skip} skipped, "
                  f"{elapsed:.0f}s elapsed ({rate:.1f} patients/min)", flush=True)

    elapsed = time.time() - t0
    print(f"\n  Done: {n_ok} records ({n_skip} skipped) in {elapsed:.1f}s")

    # ------------------------------------------------------------------
    # Compute AUC
    # ------------------------------------------------------------------
    print(f"\nComputing AUC over {len(all_records)} records...")
    results = compute_auc_results(all_records)

    # ------------------------------------------------------------------
    # Print results
    # ------------------------------------------------------------------
    print(f"\n{'=' * 70}")
    print(f"  TinyLoRA Soft-Merge AUC Results")
    print(f"  ({len(all_test_pids)} patients, K={args.k_samples} samples)")
    print(f"{'=' * 70}")

    for group in sorted(results.keys()):
        if group.startswith("_"):
            continue
        r = results[group]
        print(f"  {group:<40s}  AUC={r['auc']:.4f}  "
              f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]  n+={r['n_pos']}")

    macro = results.get("_macro_avg", {})
    weighted = results.get("_weighted_avg", {})

    print(f"\n  {'=' * 50}")
    if macro:
        print(f"  Macro avg AUC:    {macro['auc']:.4f} ({macro['n_groups']} groups)")
    if weighted:
        print(f"  Weighted avg AUC: {weighted['auc']:.4f}")
    print(f"  Delphi baseline:  0.715")
    print(f"  {'=' * 50}")

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    metadata = {
        "model": "Base Qwen (no adapter)" if no_adapter else "TinyLoRA soft-merge (K=10 cohorts)",
        "preset": args.preset,
        "n_cohorts": args.n_cohorts,
        "merge_temperature": args.merge_temperature,
        "k_samples": args.k_samples,
        "n_predict": args.n_predict,
        "temperature": args.temperature,
        "cutoff_fractions": args.cutoff_fractions,
        "max_patients": args.max_patients,
        "n_records": len(all_records),
        "n_patients_evaluated": len(all_test_pids),
        "timestamp": datetime.now().isoformat(),
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_auc_records(all_records, results, metadata, str(output_path))
    print(f"\n  Results saved to: {output_path}")


if __name__ == "__main__":
    main()
