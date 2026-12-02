"""K=1 soft-merge TinyLoRA trajectory generation for set-based evaluation.

For each test patient:
  1. Compute embedding similarity to each cohort centroid
  2. Merge v_params as weighted average
  3. Use highest-weighted cohort's instruction + clinical_guidance
  4. Generate K=1 trajectory sample
  5. Parse → StandardEvent → PatientPrediction

Uses same patient set as eval_traj_delphi_fair.py for fair comparison.

Usage:
    python scripts/eval_traj_softmerge.py \
        --max-patients 500 --output results/tinylora_traj_softmerge.json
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


def _score_code_readout(model, tokenizer, prompt, system_prompt, codes, code_tokens,
                        n_predict, device, chunk_size, exclude=None):
    """Bounded-choice readout: rank all vocabulary codes instead of generating text.

    Replaces generate() + parse() with an exact scoring pass over the code vocabulary
    (see code_scoring.py). Returns a list of StandardEvent, same shape the parse path
    produces, so everything downstream is unchanged.
    """
    from code_scoring import score_codes, topk_codes
    from run_distrib_tinylora import format_prompt_chat, _parsed_event_to_standard
    formatted = format_prompt_chat(prompt, tokenizer, system_prompt=system_prompt)
    sc = score_codes(model, tokenizer, formatted, code_tokens,
                     device=device, chunk_size=chunk_size)
    picks = topk_codes(sc, codes, n_predict, exclude=exclude)
    out = []
    for c in picks:
        pe = type("PE", (), {"age_days": 0, "event_type": "diagnosis", "event_code": c,
                             "icd_version": "10", "raw_line": "", "value": None})()
        out.append(_parsed_event_to_standard(pe))
    return out


_SCORE_CODES = None
_SCORE_CODE_TOKENS = None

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
    DEFAULT_TRAJECTORY_INSTRUCTION_DX_ONLY,
)
from data.drug_classes import get_drug_class

# Re-assert local dir priority
if sys.path[0] != _LOCAL_DIR:
    if _LOCAL_DIR in sys.path:
        sys.path.remove(_LOCAL_DIR)
    sys.path.insert(0, _LOCAL_DIR)

from distrib_schema import (
    StandardEvent, PatientPrediction, EvalRun,
    save_eval_run, get_icd_chapter,
)
from trajectory_metrics import (
    compute_trajectory_set_metrics,
    compute_per_group_metrics,
    print_trajectory_set_summary,
    print_per_group_summary,
)

# Reuse soft-merge helpers from eval_auc_softmerge
from scripts.eval_auc_softmerge import (
    load_adapter_vparams,
    compute_merge_weights,
    merge_vparams,
    apply_vparams,
    ADAPTER_DIR,
    TRAIN_CLUSTER_PATH,
    TEST_EMB_PATH,
)

# Reuse generation + conversion from run_distrib_tinylora
from run_distrib_tinylora import (
    generate_trajectory,
    _parsed_event_to_standard,
    _extract_ground_truth,
)

# v14 patient profile (optional)
from hypernetwork import build_patient_profile


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(description="Soft-merge TinyLoRA K=1 trajectory evaluation")
    parser.add_argument("--preset", default="clinical_k10", choices=list(PRESETS.keys()))
    parser.add_argument("--adapter-dir", default=ADAPTER_DIR)
    parser.add_argument("--n-cohorts", type=int, default=10)
    parser.add_argument("--n-predict", type=int, default=3)
    parser.add_argument("--cutoff-fractions", nargs="+", type=float, default=[0.3, 0.5, 0.7])
    parser.add_argument("--max-patients", type=int, default=3000)
    parser.add_argument("--max-gen-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--merge-temperature", type=float, default=1.0)
    parser.add_argument("--min-future", type=int, default=1)
    parser.add_argument("--output", default="results/tinylora_traj_softmerge.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-adapter", action="store_true",
                        help="Skip adapter loading — use base Qwen model")
    parser.add_argument("--no-guidance", action="store_true",
                        help="Use default instruction — ignore GEPA-evolved instructions and clinical guidance")
    parser.add_argument("--top1", action="store_true",
                        help="Use top-1 cohort adapter instead of soft-merge (hard assignment)")
    parser.add_argument("--dynamic-routing", action="store_true",
                        help="History-conditioned dynamic routing. At each (patient, cutoff), "
                             "compute ICD chapter distribution from history up to cutoff, cosine "
                             "similarity to per-specialty chapter-distribution centroids, softmax "
                             "with --dynamic-temperature to get per-cohort weights. Combines with "
                             "--top1 (pick max-sim specialty) or default soft-merge (weighted avg).")
    parser.add_argument("--dynamic-temperature", type=float, default=0.5,
                        help="Temperature for softmax over cosine similarities in dynamic routing. "
                             "Lower → sharper (more top-1-like), higher → flatter.")
    parser.add_argument("--chapter-centroids", type=str,
                        default="adapters_v_hybrid_refs/chapter_centroids.npz",
                        help="Path to per-specialty ICD-10 chapter-distribution centroids npz "
                             "(used only when --dynamic-routing is set).")
    parser.add_argument("--force-cohort", type=int, default=None,
                        help="Ablation: override dynamic routing and apply cohort N's adapter "
                             "(and instruction/guidance) to EVERY patient. Used with "
                             "--dynamic-routing flag (the dynamic-routing pipeline still runs, "
                             "but weights are overridden to one-hot at this cohort).")
    parser.add_argument("--routing-mode", type=str, default="dynamic",
                        choices=["dynamic", "uniform", "random", "hard"],
                        help="Routing-representation ablation (E8/E9). Overrides the merge "
                             "weights AFTER dynamic routing computes them: 'dynamic'=history-"
                             "conditioned (default), 'uniform'=equal 1/n (lesion the router), "
                             "'random'=fixed Dirichlet draw per (patient,cutoff), 'hard'=one-hot "
                             "at the dynamic argmax. Requires --dynamic-routing.")
    parser.add_argument("--ensemble-topk", type=int, default=0,
                        help="Output-level ensemble: generate with top-K adapters, vote on codes (0=disabled)")
    parser.add_argument("--use-patient-profile", action="store_true",
                        help="Add rich patient clinical profile (chapter dist, recurring codes, recent dx) to prompt")
    parser.add_argument("--best-of-n", type=int, default=1,
                        help="Generate N samples, majority vote on codes (self-consistency)")
    parser.add_argument("--no-4bit", action="store_true",
                        help="Disable bitsandbytes 4-bit quant at load (for models that ship "
                             "their own quantization, e.g. FP8/MXFP4/int4, or fit in native "
                             "precision). Sets config.load_in_4bit=False.")
    parser.add_argument("--cluster-path", type=str, default=None,
                        help="Override train cluster path (for v3 ClinicalBERT clusters)")
    parser.add_argument("--test-emb-path", type=str, default=None,
                        help="Override test embeddings path (for v3 ClinicalBERT embeddings)")
    parser.add_argument("--patient-shard", type=str, default=None,
                        help="Disjoint shard 'i/n' (e.g., '0/3' takes first third)")
    parser.add_argument("--model-name-override", type=str, default=None,
                        help="Override config.model_name (e.g., 'Qwen/Qwen3-8B' for decision test)")
    parser.add_argument("--patient-list", type=str, default=None,
                        help="Path to JSON file with [{patient_idx, cutoff_idx, cutoff_fraction}, ...]. "
                             "When set, restricts eval to exactly these (patient, cutoff) pairs, "
                             "ignoring --max-patients/--patient-shard.")
    parser.add_argument("--data-split", type=str, default="val",
                        choices=["train", "val", "test"],
                        help="Dataset split to load ('val' for our standard eval, 'train' to "
                             "match baselines/eval_deep.py patient_idx convention).")
    parser.add_argument("--compressed-history", action="store_true",
                        help="Compress history: one line per visit, deduplicate events. 40-60%% prompt reduction.")
    parser.add_argument("--input-event-types", nargs="+", default=None,
                        help="Filter input events to these types (e.g., 'diagnosis' for dx-only "
                             "input, matching deep baselines' input setup).")
    parser.add_argument("--prompt-version", type=str, default="v1",
                        choices=["v1", "v22", "v22_1shot", "v23", "v24", "v25"],
                        help="Prompt template version. v1 = original, v22 = v22 GEPA recipe "
                             "(few-shot + system prompt + chapter-consistency guidance, uses "
                             "build_trajectory_prompt), v22_1shot = v22 but with just 1 "
                             "in-context example, v23 = chain-of-thought, "
                             "v24 = minimal system prompt + few-shot examples + greedy decoding, "
                             "v25 = v22 system prompt only (NO few-shot — forces GEPA to carry the load).")
    parser.add_argument("--gen-temperature", type=float, default=None,
                        help="Override generation temperature. <=0 = greedy decoding. "
                             "Defaults to traj_config.temperature_end (~0.7 for v1, recommended "
                             "0.0 for v23).")
    parser.add_argument("--lora-adapter", type=str, default=None,
                        help="Path to a standard LoRA adapter .pt file (saved by LoRAWrapper). "
                             "When set, uses peft LoRA instead of TinyLoRA. Implies global "
                             "(single adapter for all patients, no per-cohort switching).")
    parser.add_argument("--score-codes", action="store_true",
                        help="[bounded-choice readout] rank all vocabulary codes by the "
                             "model's own log-probability instead of generating text. "
                             "No generation, no parsing.")
    parser.add_argument("--score-vocab", type=str, default="work/score_vocab.json",
                        help="JSON with {'code': [...]} giving the candidate code set")
    parser.add_argument("--score-chunk-size", type=int, default=128,
                        help="candidates scored per batched forward (memory knob)")
    parser.add_argument("--mask-history", action="store_true",
                        help="Constrain predictions to novel codes: (1) inject forbidden history "
                             "codes into prompt, (2) hard-filter any history codes from parsed "
                             "predictions post-generation.")
    # ---- Routing controls (default off => behaviour unchanged) ----
    parser.add_argument("--adapter-single", type=int, default=None,
                        help="use ONLY this cohort's adapter for every record "
                             "(one-hot adapter weights); the prompt still follows the record's "
                             "own dynamic argmax. Unlike --force-cohort, the prompt is untouched.")
    parser.add_argument("--adapter-mix", type=str, default="none",
                        choices=["none", "uniform", "shuffled"],
                        help="Override the ADAPTER mixture weights after dynamic "
                             "routing: 'uniform' = 1/n_cohorts for every record; 'shuffled' = each "
                             "record receives another record's dynamic weight vector (fixed-seed "
                             "permutation over all (patient,cutoff) records in --patient-list). "
                             "The PROMPT still follows the record's own dynamic argmax unless "
                             "--shuffle-prompt-too is given. Requires --dynamic-routing.")
    parser.add_argument("--shuffle-seed", type=int, default=0,
                        help="permutation seed for --adapter-mix shuffled")
    parser.add_argument("--shuffle-prompt-too", action="store_true",
                        help="with --adapter-mix shuffled, also take the prompt cohort "
                             "from the permuted weight vector (shuffles the whole routing decision)")
    parser.add_argument("--tag-code-status", action="store_true",
                        help="[proposal 1] Tag the patient profile's codes NEW/RECURRING/RESOLVED "
                             "relative to the pre-cutoff history (data/code_status.py) instead of the "
                             "plain recurring-count line. Requires --use-patient-profile.")
    parser.add_argument("--status-window-days", type=int, default=365,
                        help="[proposal 1] recency window separating RECURRING from RESOLVED")
    parser.add_argument("--shuffle-events", action="store_true",
                        help="randomly permute the order of the history events the "
                             "backbone sees (the last max_events before cutoff; same events, "
                             "chronology destroyed). Routing weights and prompt selection use the "
                             "original order (they are order-invariant anyway). Seed = --shuffle-seed.")
    parser.add_argument("--routing-nll-out", type=str, default=None,
                        help="Likelihood-routing stage 1: for every record, score the patient history "
                             "under each cohort adapter (same prompt as generation, which follows the "
                             "record's dynamic-argmax cohort) and write per-adapter NLLs to this JSON. "
                             "No generation. Requires --dynamic-routing.")
    parser.add_argument("--routing-nll-target", type=str, default="history", choices=["history", "gt"],
                        help="With --routing-nll-out: 'history' scores the history span; 'gt' scores the "
                             "true next-diagnosis completion (training-format GT) appended after the prompt.")
    parser.add_argument("--nll-prompt-per-adapter", action="store_true",
                        help="With --routing-nll-out: score adapter c under cohort c's own instruction "
                             "(how adapter c is trained), instead of the record's routed instruction.")
    parser.add_argument("--router-file", type=str, default=None,
                        help="Learned linear router (npz with W [n_cohorts, 27], b [n_cohorts]). Features = "
                             "[normalized 26-chapter history histogram, log1p(n dx)]. Each record is routed "
                             "top-1 to argmin(W x + b) (predicted centered NLL); adapter AND prompt follow it. "
                             "Requires --dynamic-routing.")
    parser.add_argument("--router-shuffle-seed", type=int, default=None,
                        help="Control for --router-file: permute the learned router's per-record choices "
                             "across records (fixed seed); adapter and prompt move together.")
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    config = PRESETS[args.preset]
    adapter_dir = Path(args.adapter_dir)

    # Determine model name and variant based on flags
    if args.no_adapter and args.no_guidance:
        model_display_name = "Qwen-Base"
        model_variant = "base_k1"
    elif args.no_adapter:
        model_display_name = "Qwen-GEPA"
        model_variant = "base_gepa_k1"
    elif args.no_guidance:
        model_display_name = "TinyLoRA"
        model_variant = "softmerge_k10_k1"
    else:
        model_display_name = "TinyLoRA+GEPA"
        model_variant = "softmerge_k10_gepa_k1"

    print("=" * 70)
    print("  Soft-Merge TinyLoRA K=1 Trajectory Evaluation")
    print("=" * 70)
    print(f"  Model:             {model_display_name}")
    print(f"  Cohorts:           0-{args.n_cohorts - 1}")
    print(f"  n_predict:         {args.n_predict}")
    print(f"  Max patients:      {args.max_patients}")
    print(f"  Merge temperature: {args.merge_temperature}")
    print(f"  Cutoff fractions:  {args.cutoff_fractions}")
    print(f"  --no-adapter:      {args.no_adapter}")
    print(f"  --no-guidance:     {args.no_guidance}")
    print(f"  --dynamic-routing: {args.dynamic_routing} (T={args.dynamic_temperature})")
    print("=" * 70)

    # Load chapter centroids for dynamic routing (if enabled)
    chapter_centroids = None
    if args.dynamic_routing:
        cc_path = Path(args.chapter_centroids)
        if not cc_path.exists():
            raise FileNotFoundError(
                f"Chapter centroids not found at {cc_path}. "
                f"Run `python scripts/compute_chapter_centroids.py` to build."
            )
        _cc_data = np.load(cc_path)
        chapter_centroids = _cc_data["centroids"].astype(np.float32)  # (n_cohorts, 26)
        print(f"  Loaded chapter centroids: {chapter_centroids.shape} from {cc_path}")

    def _history_chapter_dist(pdata, cutoff_idx, n_chapters=26):
        """ICD-10 chapter distribution from history BEFORE cutoff."""
        counts = np.zeros(n_chapters, dtype=np.float32)
        for row in pdata[:cutoff_idx]:
            tid = int(row[2])
            if tid < 0 or tid >= len(labels):
                continue
            parsed = parse_event_label(labels[tid])
            if parsed.get("type") != "diagnosis":
                continue
            if parsed.get("version") != "10":
                continue
            code = (parsed.get("code") or "")[:3].upper()
            if not code or not code[0].isalpha():
                continue
            idx = ord(code[0]) - ord("A")
            if 0 <= idx < n_chapters:
                counts[idx] += 1
        total = counts.sum()
        return counts / total if total > 0 else counts

    def _history_chapter_counts(pdata, cutoff_idx, n_chapters=26):
        counts = np.zeros(n_chapters, dtype=np.float32)
        for row in pdata[:cutoff_idx]:
            tid = int(row[2])
            if tid < 0 or tid >= len(labels):
                continue
            parsed = parse_event_label(labels[tid])
            if parsed.get("type") != "diagnosis" or parsed.get("version") != "10":
                continue
            code = (parsed.get("code") or "")[:3].upper()
            if not code or not code[0].isalpha():
                continue
            idx = ord(code[0]) - ord("A")
            if 0 <= idx < n_chapters:
                counts[idx] += 1
        return counts

    _router = None
    if args.router_file:
        _rz = np.load(args.router_file)
        _router = (_rz["W"].astype(np.float32), _rz["b"].astype(np.float32))
        print(f"  Learned router: W{_router[0].shape} from {args.router_file}")

    def _router_choice(pdata, cutoff_idx):
        c = _history_chapter_counts(pdata, cutoff_idx)
        n = c.sum()
        x = np.concatenate([c / n if n > 0 else c, [np.log1p(n)]]).astype(np.float32)
        return int(np.argmin(_router[0] @ x + _router[1]))

    def _dynamic_weights(pdata, cutoff_idx, temperature):
        """Dynamic per-(patient, cutoff) routing weights via cosine sim."""
        h = _history_chapter_dist(pdata, cutoff_idx)
        h_norm = np.linalg.norm(h)
        if h_norm == 0 or chapter_centroids is None:
            # Uniform over cohorts as safe fallback
            return np.ones(len(chapter_centroids), dtype=np.float32) / len(chapter_centroids)
        sims = np.array([
            np.dot(h, c) / (h_norm * np.linalg.norm(c) + 1e-9)
            for c in chapter_centroids
        ], dtype=np.float32)
        # softmax with temperature
        sims = sims / max(temperature, 1e-6)
        sims -= sims.max()
        exp = np.exp(sims)
        return (exp / exp.sum()).astype(np.float32)

    # Deterministic RNG for --routing-mode random (E9 control).
    _routing_rng = np.random.default_rng(args.seed)

    # ------------------------------------------------------------------
    # Load test dataset
    # ------------------------------------------------------------------
    print(f"\nLoading test dataset (split={args.data_split})...")
    dataset = MIMICTextDataset(
        split=args.data_split,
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
    cluster_path = args.cluster_path or TRAIN_CLUSTER_PATH
    test_emb_path = args.test_emb_path or TEST_EMB_PATH
    train_clust = np.load(cluster_path)
    # Centroids are only required for embedding-distance-based soft-merge.
    # The eICU specialty_assignments files have labels + specialty_distributions
    # but no centroids — for top-1 or distribution-based soft-merge, we don't
    # need them. Handle gracefully.
    if "centroids" in train_clust.files:
        centroids = train_clust["centroids"]
        print(f"  Centroids: {centroids.shape} (from {cluster_path})")
    else:
        centroids = None
        print(f"  No centroids in {cluster_path} — routing will use labels / "
              f"specialty_distributions (top-1 or distribution-based soft-merge)")

    # Test embeddings are only needed when routing via embedding distance.
    # With top-1 + label-based routing, we can skip them entirely.
    test_embeddings = None
    test_patient_indices = None
    test_idx_to_pos = {}
    if Path(test_emb_path).exists():
        try:
            test_emb_data = np.load(test_emb_path)
            if "embeddings" in test_emb_data.files:
                test_embeddings = test_emb_data["embeddings"]
                test_patient_indices = test_emb_data["patient_indices"]
                test_idx_to_pos = {int(pid): i for i, pid in enumerate(test_patient_indices)}
                print(f"  Test embeddings: {test_embeddings.shape}")
        except Exception as e:
            print(f"  Could not load test embeddings ({e}); routing via labels only.")
    else:
        print(f"  test_emb_path not found ({test_emb_path}); routing via labels only.")

    # When --data-split is train or test (e.g., eICU), or when no test_embeddings
    # are available, load cohort labels directly from the cluster file's
    # `labels` + `patient_indices` arrays. For soft-merge with no centroids,
    # we also load `specialty_distributions` when available.
    train_label_by_pid = None
    specialty_dist_by_pid = None
    need_label_routing = (
        args.data_split in ("train", "test")
        or test_embeddings is None
        or centroids is None
    )
    if need_label_routing:
        if "labels" in train_clust.files and "patient_indices" in train_clust.files:
            train_label_by_pid = {
                int(p): int(l)
                for p, l in zip(train_clust["patient_indices"], train_clust["labels"])
            }
            print(f"  Loaded cohort labels from cluster file: {len(train_label_by_pid)} patients")
            if "specialty_distributions" in train_clust.files:
                specialty_dist_by_pid = {
                    int(p): d for p, d in zip(train_clust["patient_indices"],
                                                train_clust["specialty_distributions"])
                }
                print(f"  Loaded specialty_distributions for soft-merge "
                      f"({train_clust['specialty_distributions'].shape[1]} cohorts)")

    # ------------------------------------------------------------------
    # Load adapters and instructions (conditioned on flags)
    # ------------------------------------------------------------------
    all_vparams = []
    all_instructions = []
    all_guidance = []

    if not args.no_adapter and not args.lora_adapter:
        print("\nLoading adapters...")
        first_saved_config = None
        for cid in range(args.n_cohorts):
            ap = adapter_dir / f"emb_{cid}_trajectory" / "adapter.pt"
            if ap.exists():
                vp = load_adapter_vparams(str(ap))
                all_vparams.append(vp)
                print(f"  Cohort {cid}: adapter loaded ({len(vp)} v_params)")
                # Read saved config from the first available adapter; all
                # adapters in a set must share the projection seed (merging v
                # across different P is meaningless).
                try:
                    import torch as _torch
                    _state = _torch.load(str(ap), map_location="cpu", weights_only=True)
                    _cfg = _state.get("config") or {}
                    if first_saved_config is None:
                        first_saved_config = _cfg
                    elif _cfg.get("random_seed") != first_saved_config.get("random_seed"):
                        raise SystemExit(f"adapter {ap} has random_seed={_cfg.get('random_seed')} but the "
                                         f"first adapter has {first_saved_config.get('random_seed')}")
                except SystemExit:
                    raise
                except Exception as _e:
                    print(f"  (could not read config from {ap}: {_e})")
            else:
                all_vparams.append(None)
                print(f"  Cohort {cid}: NO ADAPTER")

        n_loaded = sum(1 for v in all_vparams if v is not None)
        print(f"  {n_loaded}/{args.n_cohorts} adapters loaded")
        if n_loaded == 0:
            print("ERROR: No adapters found")
            return

        # Override config.lora with the saved adapter's structure so the
        # TinyLoRAModel constructor matches the saved tensors. Otherwise
        # u/target_modules mismatches crash on apply.
        if first_saved_config is not None:
            saved_r = first_saved_config.get("r")
            saved_u = first_saved_config.get("u")
            saved_n_tie = first_saved_config.get("n_tie")
            saved_targets = first_saved_config.get("target_modules")
            if saved_r is not None: config.lora.r = saved_r
            if saved_u is not None: config.lora.u = saved_u
            if saved_n_tie is not None: config.lora.n_tie = saved_n_tie
            if saved_targets is not None: config.lora.target_modules = list(saved_targets)
            # The frozen random projection P is regenerated from this seed at
            # load time (load_adapter only restores v). An adapter trained with
            # --seed S (train.py sets config.lora.random_seed = S) must be
            # evaluated with the same projection seed, or v is applied to the
            # wrong P. Found 2026-11-07 on the seed101/seed202 replicates.
            saved_seed = first_saved_config.get("random_seed")
            if saved_seed is not None and saved_seed != config.lora.random_seed:
                print(f"  [adapter config override] random_seed {config.lora.random_seed} -> {saved_seed} "
                      f"(projection seed stored in the checkpoint)")
                config.lora.random_seed = saved_seed
            print(f"  [adapter config override] r={config.lora.r} u={config.lora.u} "
                  f"n_tie={config.lora.n_tie} target_modules={config.lora.target_modules} "
                  f"random_seed={config.lora.random_seed}")
    else:
        print("\n  --no-adapter: skipping adapter loading")

    if not args.no_guidance:
        print("\nLoading instructions and clinical guidance...")
        import re as _re
        for cid in range(args.n_cohorts):
            ip = adapter_dir / f"emb_{cid}_sequential_trajectory" / "instruction_full.txt"
            gp = adapter_dir / f"emb_{cid}_sequential_trajectory" / "clinical_guidance.txt"
            instr_text = ip.read_text().strip() if ip.exists() else None
            # GEPA-evolved instructions may hardcode "next 3" instead of using
            # {n_predict}. Patch at load time so --n-predict propagates correctly.
            if instr_text and args.n_predict != 3:
                instr_text = _re.sub(
                    r"next \d+ (?:ICD-10 )?diagnos",
                    f"next {args.n_predict} diagnos",
                    instr_text,
                )
            all_instructions.append(instr_text)
            all_guidance.append(gp.read_text().strip() if gp.exists() else None)
        n_instr = sum(1 for x in all_instructions if x is not None)
        print(f"  {n_instr}/{args.n_cohorts} instructions loaded")
    else:
        print("\n  --no-guidance: using default instruction (no GEPA guidance)")

    # ------------------------------------------------------------------
    # Load model (base only when --no-adapter, TinyLoRA wrapper otherwise)
    # ------------------------------------------------------------------
    if args.model_name_override:
        config.model_name = args.model_name_override
        print(f"\n  Overriding base model to: {config.model_name}")
    if args.no_4bit:
        config.load_in_4bit = False
        print("  --no-4bit: loading in native precision (no bitsandbytes 4-bit)")
    print(f"\nLoading model: {config.model_name}...")
    from train import load_base_model

    base_model, tokenizer = load_base_model(config)

    # Bounded-choice readout: build the candidate set + token matrix once.
    global _SCORE_CODES, _SCORE_CODE_TOKENS
    _SCORE_CODES, _SCORE_CODE_TOKENS = None, None
    if args.score_codes:
        from code_scoring import build_code_token_matrix
        _SCORE_CODES = json.load(open(args.score_vocab))["code"]
        _SCORE_CODE_TOKENS = build_code_token_matrix(tokenizer, _SCORE_CODES)
        print(f"  --score-codes: {len(_SCORE_CODES)} candidates, "
              f"{_SCORE_CODE_TOKENS.shape[1]} tokens each, "
              f"chunk={args.score_chunk_size} (no generation, no parsing)")

    if args.lora_adapter:
        from lora_wrapper import LoRAWrapper
        ckpt = torch.load(args.lora_adapter, map_location="cpu", weights_only=False)
        lora_cfg = ckpt.get("config", {})
        lora_r = lora_cfg.get("r", 4)
        lora_alpha = lora_cfg.get("lora_alpha", lora_r * 4)
        lora_targets = lora_cfg.get("target_modules", None)
        lora_model = LoRAWrapper(base_model, r=lora_r, lora_alpha=lora_alpha,
                                 target_modules=lora_targets)
        lora_model.load_adapter(args.lora_adapter)
        lora_model.eval()
        model = lora_model
        print(f"  LoRA adapter loaded: r={lora_r}, {lora_model.num_trainable_params():,} params")
    elif args.no_adapter:
        model = base_model
        model.eval()
        print("  Base model ready (no adapter)")
    else:
        from tinylora import TinyLoRAModel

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
        model = lora_model
        print(f"  Model ready ({lora_model.num_trainable_params()} trainable params)")

    # ------------------------------------------------------------------
    # Select test patients (same selection as eval_traj_delphi_fair.py)
    # ------------------------------------------------------------------
    print("\nSelecting test patients...")
    rng = np.random.default_rng(args.seed)
    all_test_pids = sorted([int(pid) for pid in test_patient_indices if int(pid) < dataset.num_patients])

    # --patient-list overrides sampling: restrict to exactly the given patient set
    patient_list_filter = None  # set of (patient_idx, cutoff_idx) pairs
    patient_list_targets = []   # list of (patient_idx, cutoff_idx, cutoff_fraction)
    if args.patient_list:
        with open(args.patient_list) as fh:
            pl = json.load(fh)
        patient_list_filter = set((int(r['patient_idx']), int(r['cutoff_idx'])) for r in pl)
        patient_list_targets = [(int(r['patient_idx']), int(r['cutoff_idx']),
                                  float(r.get('cutoff_fraction', 0.5))) for r in pl]
        wanted_pids = sorted(set(int(r['patient_idx']) for r in pl))
        # Restrict to patients we have embeddings for
        all_test_pids = [p for p in wanted_pids if p in test_idx_to_pos and p < dataset.num_patients]
        print(f"  --patient-list: {len(pl)} (patient,cutoff) pairs across {len(wanted_pids)} unique patients")
        print(f"  After filtering to available test embeddings: {len(all_test_pids)} patients")
    else:
        # Apply disjoint shard if specified
        if args.patient_shard:
            shard_i, shard_n = map(int, args.patient_shard.split("/"))
            N = len(all_test_pids)
            start = (N * shard_i) // shard_n
            end = (N * (shard_i + 1)) // shard_n
            all_test_pids = all_test_pids[start:end]
            print(f"  Shard {shard_i}/{shard_n}: patients [{start}:{end}]")

        if len(all_test_pids) > args.max_patients:
            all_test_pids = rng.choice(all_test_pids, args.max_patients, replace=False).tolist()

    print(f"  {len(all_test_pids)} test patients selected")

    # Pre-compute the dynamic weight vector of every (patient, cutoff)
    # record and permute them across records with a fixed seed.
    shuffled_w_by_key = None
    if args.adapter_mix == "shuffled":
        if not args.dynamic_routing or patient_list_filter is None:
            raise ValueError("--adapter-mix shuffled requires --dynamic-routing and --patient-list")
        _keys, _W = [], []
        _pid_set = set(int(x) for x in all_test_pids)
        for (_pid, _cid, _frac) in patient_list_targets:
            if int(_pid) not in _pid_set:
                continue
            _pd = dataset.get_patient_data(int(_pid))
            if _cid <= 0 or _cid >= len(_pd):
                continue
            _keys.append((int(_pid), int(_cid)))
            _W.append(_dynamic_weights(_pd, int(_cid), args.dynamic_temperature))
        _perm = np.random.default_rng(args.shuffle_seed).permutation(len(_keys))
        shuffled_w_by_key = {_keys[i]: _W[_perm[i]] for i in range(len(_keys))}
        _n_fixed = int(sum(1 for i in range(len(_keys)) if _perm[i] == i))
        print(f"  shuffled routing: {len(_keys)} records permuted (seed={args.shuffle_seed}, "
              f"{_n_fixed} fixed points, prompt_too={args.shuffle_prompt_too})")
    _event_rng = np.random.default_rng(args.shuffle_seed) if args.shuffle_events else None
    _routing_audit = {}   # "{pidx}_{cutoff}" -> [w_0..w_7, prompt_cohort]
    _routing_nll_rows, _routing_nll_logged = [], False
    _router_shuffled = None
    if _router is not None and args.router_shuffle_seed is not None:
        if patient_list_filter is None:
            raise ValueError("--router-shuffle-seed requires --patient-list")
        _rk, _rc = [], []
        _pid_set2 = set(int(x) for x in all_test_pids)
        for (_pid, _cid, _frac) in patient_list_targets:
            if int(_pid) not in _pid_set2:
                continue
            _pd = dataset.get_patient_data(int(_pid))
            if _cid <= 0 or _cid >= len(_pd):
                continue
            _rk.append((int(_pid), int(_cid))); _rc.append(_router_choice(_pd, int(_cid)))
        _pm = np.random.default_rng(args.router_shuffle_seed).permutation(len(_rk))
        _router_shuffled = {_rk[i]: _rc[_pm[i]] for i in range(len(_rk))}
        print(f"  [router control] shuffled {len(_rk)} learned-router choices (seed={args.router_shuffle_seed})")

    # ------------------------------------------------------------------
    # Generate trajectories
    # ------------------------------------------------------------------
    all_patient_preds = []
    n_ok = 0
    n_skip = 0
    n_parse_fail = 0
    t0 = time.time()

    for p_idx_in_list, pidx in enumerate(all_test_pids):
        pidx = int(pidx)

        # Get patient embedding / cohort assignment
        if train_label_by_pid is not None:
            # Use pre-computed cluster labels (works for train or test split)
            if pidx not in train_label_by_pid:
                n_skip += 1
                continue
            top_cohort = train_label_by_pid[pidx]
            patient_emb = None
            # If we have specialty_distributions, use them as soft-merge weights.
            # Otherwise fall back to one-hot on the top cohort.
            if specialty_dist_by_pid is not None and not args.top1:
                weights = specialty_dist_by_pid[pidx].astype(np.float32)
            else:
                n_cohorts_for_weights = (
                    len(centroids) if centroids is not None else args.n_cohorts
                )
                weights = np.zeros(n_cohorts_for_weights, dtype=np.float32)
                weights[top_cohort] = 1.0
        else:
            # Look up via test embeddings (val-indexed; correct for split=val)
            pos = test_idx_to_pos.get(pidx)
            if pos is None:
                n_skip += 1
                continue
            patient_emb = test_embeddings[pos]
            weights = compute_merge_weights(patient_emb, centroids, args.merge_temperature)
            top_cohort = int(np.argmax(weights))

        # Apply adapter (unless --no-adapter or --lora-adapter which is already loaded globally)
        if not args.no_adapter and not args.lora_adapter:
            if args.top1:
                # Hard assignment: use only the nearest cohort's adapter
                if all_vparams[top_cohort] is not None:
                    apply_vparams(model, all_vparams[top_cohort])
                else:
                    # Fallback to next best cohort with an adapter
                    for cid in np.argsort(-weights):
                        if all_vparams[int(cid)] is not None:
                            top_cohort = int(cid)
                            apply_vparams(model, all_vparams[top_cohort])
                            break
            else:
                merged_v = merge_vparams(all_vparams, weights)
                apply_vparams(model, merged_v)
        elif args.no_guidance:
            top_cohort = 0  # irrelevant when both flags set

        # Select instruction and guidance (unless --no-guidance)
        if not args.no_guidance and all_instructions:
            instruction = all_instructions[top_cohort]
            guidance = all_guidance[top_cohort]
        else:
            instruction = DEFAULT_TRAJECTORY_INSTRUCTION_DX_ONLY.format(n_predict=args.n_predict)
            guidance = None

        # v23: replace the user-prompt instruction with the v23 chain-of-thought
        # template. The system prompt is added separately at generation time.
        if args.prompt_version == "v23":
            from data.prompt_v23 import USER_INSTRUCTION_V23
            instruction = USER_INSTRUCTION_V23
            guidance = None  # v23 system prompt already includes coding conventions

        # v24: minimal system prompt + few-shot examples. The user prompt is
        # built directly (bypassing build_trajectory_prompt) so few-shot
        # examples can be prepended to the patient history.
        if args.prompt_version == "v24":
            guidance = None
            instruction = None  # signal to build prompt manually below

        # v22: minimal system prompt + few-shot examples, but built via
        # build_trajectory_prompt so GEPA-evolved guidance and patient profile
        # are still injected. The system prompt is added at generation time.
        # v25: same system prompt, NO few-shot (forces GEPA to carry the load).
        v22_few_shot = None
        if args.prompt_version == "v22":
            from data.prompt_v22 import FEW_SHOT_EXAMPLES_V22
            v22_few_shot = FEW_SHOT_EXAMPLES_V22.strip()
        elif args.prompt_version == "v22_1shot":
            from data.prompt_v22_1shot import FEW_SHOT_EXAMPLES_V22_1SHOT
            v22_few_shot = FEW_SHOT_EXAMPLES_V22_1SHOT.strip()
        elif args.prompt_version == "v25":
            v22_few_shot = None  # explicitly no few-shot

        pdata = dataset.get_patient_data(pidx)
        n_events = len(pdata)

        # When --patient-list is set, iterate over the explicit (cutoff_idx, frac)
        # pairs from the patient list rather than recomputing them with choose_cutoff
        # (which can use a different min_history than the baseline used).
        if patient_list_filter is not None:
            iter_targets = [(c_idx, c_frac) for (p_id, c_idx, c_frac) in patient_list_targets
                            if p_id == pidx]
        else:
            iter_targets = [(None, frac) for frac in args.cutoff_fractions]

        for cutoff_idx_explicit, frac in iter_targets:
            if cutoff_idx_explicit is not None:
                cutoff_idx = cutoff_idx_explicit
                # Validate against pdata length
                if cutoff_idx <= 0 or cutoff_idx >= len(pdata):
                    n_skip += 1
                    continue
            else:
                cutoff_idx = choose_cutoff(
                    pdata,
                    min_history=config.min_history,
                    min_future=args.min_future,
                    fixed_fraction=frac,
                )
                if cutoff_idx is None:
                    n_skip += 1
                    continue

            # Dynamic routing: recompute weights + adapter + instruction per (patient, cutoff)
            # based on history chapter distribution up to cutoff.
            if args.dynamic_routing:
                weights = _dynamic_weights(pdata, cutoff_idx, args.dynamic_temperature)
                if _router is not None:
                    weights = np.zeros_like(weights)
                    _ch = (_router_shuffled[(int(pidx), int(cutoff_idx))] if _router_shuffled is not None
                           else _router_choice(pdata, cutoff_idx))
                    weights[_ch] = 1.0
                # Routing-representation ablations (E8 lesion / E9 sweep): override the
                # history-conditioned weights with a fixed routing scheme.
                if args.routing_mode == "uniform":
                    weights = np.ones_like(weights) / len(weights)
                elif args.routing_mode == "hard":
                    _w = np.zeros_like(weights); _w[int(np.argmax(weights))] = 1.0
                    weights = _w
                elif args.routing_mode == "random":
                    weights = _routing_rng.dirichlet(np.ones(len(weights))).astype(np.float32)
                if args.force_cohort is not None:
                    # Force every patient to a single cohort (ablation).
                    weights = np.zeros_like(weights)
                    weights[args.force_cohort] = 1.0
                top_cohort = int(np.argmax(weights))
                # adapter-mixture overrides. top_cohort (=prompt) keeps the
                # record's own dynamic argmax unless --shuffle-prompt-too.
                if args.adapter_mix == "uniform":
                    weights = np.ones_like(weights) / len(weights)
                elif args.adapter_mix == "shuffled":
                    weights = shuffled_w_by_key[(int(pidx), int(cutoff_idx))]
                    if args.shuffle_prompt_too:
                        top_cohort = int(np.argmax(weights))
                # one specialty adapter for EVERY record; the prompt
                # keeps the record's own dynamic argmax, exactly as in the mixture.
                if args.adapter_single is not None:
                    weights = np.zeros_like(weights)
                    weights[args.adapter_single] = 1.0
                if not args.no_adapter and not args.lora_adapter:
                    if args.top1:
                        if all_vparams[top_cohort] is not None:
                            apply_vparams(model, all_vparams[top_cohort])
                        else:
                            for cid in np.argsort(-weights):
                                if all_vparams[int(cid)] is not None:
                                    top_cohort = int(cid)
                                    apply_vparams(model, all_vparams[top_cohort])
                                    break
                    else:
                        merged_v = merge_vparams(all_vparams, weights)
                        apply_vparams(model, merged_v)
                if not args.no_guidance and all_instructions:
                    instruction = all_instructions[top_cohort]
                    guidance = all_guidance[top_cohort]

            # Extract history dx codes (before cutoff)
            history_dx = set()
            for row in pdata[:cutoff_idx]:
                tid = int(row[2])
                if 0 <= tid < len(labels):
                    parsed = parse_event_label(labels[tid])
                    if parsed["type"] == "diagnosis":
                        code = parsed.get("code", "")[:3].upper()
                        if code:
                            history_dx.add(code)

            # Ground truth — dx-only, ICD-10 only (ICD-9 codes have no chapter
            # metadata and waste prediction slots if included)
            # Use larger GT window for --patient-list mode so we don't miss
            # ICD-10 dx that come after the first 20 future events
            gt_window = 500 if patient_list_filter is not None else 20
            gt_all = _extract_ground_truth(pdata, cutoff_idx, labels, n_predict=gt_window)
            gt = [e for e in gt_all if e.event_type == "diagnosis" and e.icd_version == "10"][:args.n_predict]
            # In --patient-list mode, skip the min_future gate so we keep all
            # valid rows. Baseline GT will be joined in the analysis step.
            if patient_list_filter is None and len(gt) < args.min_future:
                n_skip += 1
                continue

            # chronology-destroyed input: permute the events inside the
            # window the backbone actually sees (last max_events before cutoff).
            # GT, routing and history_dx come from the original pdata.
            pdata_in = pdata
            if _event_rng is not None:
                _hist = pdata[:cutoff_idx]
                _win = min(config.max_events, len(_hist))
                _perm_rows = _hist[len(_hist) - _win:][_event_rng.permutation(_win)]
                pdata_in = np.concatenate([_hist[:len(_hist) - _win], _perm_rows, pdata[cutoff_idx:]], axis=0)

            # Build patient profile (if --use-patient-profile)
            profile = None
            if args.use_patient_profile:
                profile = build_patient_profile(
                    pdata_in, labels, cutoff_idx,
                    tag_code_status=args.tag_code_status,
                    active_window_days=args.status_window_days,
                )

            # --mask-history: build bad_words_ids for token-level decode masking
            bad_words_ids = None
            if args.mask_history and history_dx:
                bad_words_ids = []
                for code in sorted(history_dx):
                    # Each ICD-10 code tokenizes as 3 tokens. Block both forms
                    # (no leading space, with leading space — they occur at
                    # different positions in the output).
                    for prefix in ("", " "):
                        ids = tokenizer.encode(prefix + code, add_special_tokens=False)
                        if ids and len(ids) >= 1:
                            bad_words_ids.append(ids)

            instruction_this = instruction
            guidance_this = guidance

            # Build prompt with dx-only ground truth
            if args.prompt_version == "v24":
                # v24: build prompt directly with few-shot examples prepended
                from data.prompt_v24 import build_v24_user_prompt
                # Get the patient history text using the same renderer
                from data.prepare_trajectory import patient_events_to_text
                history_text = patient_events_to_text(
                    pdata[:cutoff_idx], labels,
                    max_events=config.max_events,
                    event_types=set(args.input_event_types) if args.input_event_types else None,
                )
                prompt = build_v24_user_prompt(history_text, n_predict=args.n_predict)
            else:
                prompt, _gt_dicts_for_nll = build_trajectory_prompt(
                    pdata_in, labels, cutoff_idx,
                    n_predict=args.n_predict,
                    max_events=config.max_events,
                    instruction=instruction_this,
                    clinical_guidance=guidance_this,
                    patient_chapter_summary=profile,
                    gt_event_types={"diagnosis"},
                    input_event_types=set(args.input_event_types) if args.input_event_types else None,
                    few_shot_prefix=v22_few_shot,
                    compressed_history=getattr(args, 'compressed_history', False),
                    use_nl_expansion=getattr(config.trajectory, 'use_nl_expansion', False),
                    use_age_prefix=getattr(config.trajectory, 'use_age_prefix', True),
                )

            # [router] likelihood-routing stage 1: per-adapter NLL of the history, no generation.
            if args.routing_nll_out:
                _sys = None
                if args.prompt_version in ("v22", "v25", "v22_1shot"):
                    from data.prompt_v22 import SYSTEM_PROMPT_V22 as _sys
                from run_distrib_tinylora import format_prompt_chat as _fpc
                from data.prepare_trajectory import format_ground_truth_as_text as _fgt
                import re as _re_nll
                def _span_mask(_text, _offs, _lo, _hi_list=None, _lo_hi=None):
                    _st = _offs[1:, 0]
                    if _lo_hi is not None:
                        return (_st >= _lo_hi[0]) & (_st < _lo_hi[1])
                    _m = torch.zeros(len(_st), dtype=torch.bool)
                    for (_a, _b) in _hi_list:
                        _m |= (_st >= _a) & (_st < _b)
                    return _m
                _gt_text = None
                if args.routing_nll_target == "gt":
                    if not _gt_dicts_for_nll:
                        n_skip += 1
                        continue
                    _gt_text = _fgt(_gt_dicts_for_nll,
                                    use_nl_expansion=getattr(config.trajectory, 'use_nl_expansion', False),
                                    use_age_prefix=getattr(config.trajectory, 'use_age_prefix', True))
                _row = {"patient_idx": pidx, "cutoff_idx": int(cutoff_idx), "prompt_cohort": int(top_cohort),
                        "chapter_weights": [float(x) for x in weights],
                        "hist_counts": [int(x) for x in _history_chapter_counts(pdata, cutoff_idx)],
                        "target": args.routing_nll_target, "per_adapter_prompt": bool(args.nll_prompt_per_adapter),
                        "gt_codes": [(d.get("event_code") or "")[:3].upper() for d in (_gt_dicts_for_nll or [])],
                        "nll_hist": [], "nll_all": [], "nll_gt": [], "nll_gt_codes": [],
                        "n_hist_tokens": None, "n_gt_tokens": None, "n_gt_code_tokens": None}
                for _cid in range(args.n_cohorts):
                    if all_vparams[_cid] is None:
                        for _k in ("nll_hist", "nll_all", "nll_gt", "nll_gt_codes"):
                            _row[_k].append(None)
                        continue
                    _prompt_c = prompt
                    if args.nll_prompt_per_adapter and all_instructions and all_instructions[_cid]:
                        if instruction_this not in prompt:
                            raise RuntimeError("routed instruction not found in prompt")
                        _prompt_c = prompt.replace(instruction_this, all_instructions[_cid], 1)
                    _fmt = _fpc(_prompt_c, tokenizer, system_prompt=_sys)
                    _tail = "\n\nPredicted next "
                    _hend = _fmt.rfind(_tail)
                    _hstart = _fmt.rfind("\n\n", 0, _hend)
                    if _hend < 0 or _hstart < 0:
                        raise RuntimeError("could not locate history span in prompt")
                    _hstart += 2
                    _full = _fmt + (_gt_text or "")
                    _enc = tokenizer(_full, return_tensors="pt", truncation=True, max_length=4096,
                                     return_offsets_mapping=True)
                    _offs = _enc.pop("offset_mapping")[0]
                    _ids = _enc["input_ids"].to(device)
                    _hmask = _span_mask(_full, _offs, None, _lo_hi=(_hstart, _hend)).to(device)
                    _gmask = _span_mask(_full, _offs, None, _lo_hi=(len(_fmt), len(_full) + 1)).to(device)
                    _code_spans = [(len(_fmt) + m.start(1), len(_fmt) + m.end(1))
                                   for m in _re_nll.finditer(r"ICD-10 (\S+)", _gt_text or "")]
                    _cmask = (_span_mask(_full, _offs, None, _hi_list=_code_spans) if _code_spans
                              else torch.zeros_like(_gmask.cpu())).to(device)
                    if not _routing_nll_logged:
                        print("  [routing-nll] history span starts:", repr(_full[_hstart:_hstart + 120]))
                        print("  [routing-nll] history span ends  :", repr(_full[max(_hstart, _hend - 120):_hend]))
                        if _gt_text:
                            print("  [routing-nll] gt target         :", repr(_gt_text[:200]))
                            print("  [routing-nll] code spans        :", [_full[a:b] for a, b in _code_spans])
                        _routing_nll_logged = True
                    apply_vparams(model, all_vparams[_cid])
                    with torch.no_grad():
                        _logits = model(input_ids=_ids).logits[0, :-1].float()
                    _lp = torch.log_softmax(_logits, -1).gather(1, _ids[0, 1:, None])[:, 0]
                    _row["nll_hist"].append(float(-(_lp * _hmask).sum()))
                    _row["nll_all"].append(float(-(_lp * ~_gmask).sum()))
                    _row["nll_gt"].append(float(-(_lp * _gmask).sum()))
                    _row["nll_gt_codes"].append(float(-(_lp * _cmask).sum()))
                    _row["n_hist_tokens"] = int(_hmask.sum())
                    _row["n_gt_tokens"] = int(_gmask.sum())
                    _row["n_gt_code_tokens"] = int(_cmask.sum())
                    del _logits, _lp
                _routing_nll_rows.append(_row)
                n_ok += 1
                continue

            # Generate predictions
            if args.ensemble_topk > 0 and not args.no_adapter:
                # Output-level ensemble: generate with top-K adapters, weighted vote
                from collections import Counter
                topk_ids = [int(c) for c in np.argsort(-weights) if all_vparams[int(c)] is not None][:args.ensemble_topk]
                code_scores = Counter()  # code -> weighted score
                code_ages = {}  # code -> age_days from first occurrence

                for cid in topk_ids:
                    w = float(weights[cid])
                    apply_vparams(model, all_vparams[cid])
                    # Use cohort-specific instruction if available
                    if not args.no_guidance and all_instructions and all_instructions[cid]:
                        ens_instr = all_instructions[cid]
                        ens_guid = all_guidance[cid] if all_guidance else None
                    else:
                        ens_instr = instruction
                        ens_guid = guidance
                    ens_prompt, _ = build_trajectory_prompt(
                        pdata, labels, cutoff_idx,
                        n_predict=args.n_predict,
                        max_events=config.max_events,
                        instruction=ens_instr,
                        clinical_guidance=ens_guid,
                        gt_event_types={"diagnosis"},
                    )
                    gen_text = generate_trajectory(
                        model, tokenizer, ens_prompt,
                        max_new_tokens=args.max_gen_tokens,
                        temperature=args.temperature,
                        device=device,
                    )
                    parsed_events = parse_trajectory_output(gen_text)
                    for pe in parsed_events:
                        if pe.event_type == "diagnosis":
                            code = pe.event_code[:3].upper() if pe.event_code else ""
                            if code:
                                code_scores[code] += w
                                if code not in code_ages:
                                    code_ages[code] = pe.age_days

                if not code_scores:
                    n_parse_fail += 1

                # Take top-n_predict codes by weighted score
                top_codes = [code for code, _ in code_scores.most_common(args.n_predict)]
                predicted = [_parsed_event_to_standard(
                    type("PE", (), {"age_days": code_ages.get(c, 0), "event_type": "diagnosis",
                                     "event_code": c, "icd_version": "10",
                                     "raw_line": "", "value": None})()
                ) for c in top_codes]
            elif args.best_of_n > 1:
                # Self-consistency: generate N samples, majority vote
                from collections import Counter
                code_votes = Counter()
                code_ages = {}
                for _ in range(args.best_of_n):
                    gen_text = generate_trajectory(
                        model, tokenizer, prompt,
                        max_new_tokens=args.max_gen_tokens,
                        temperature=args.temperature,
                        device=device,
                    )
                    parsed_events = parse_trajectory_output(gen_text)
                    for pe in parsed_events:
                        if pe.event_type == "diagnosis" and pe.event_code:
                            code = pe.event_code[:3].upper()
                            code_votes[code] += 1
                            if code not in code_ages:
                                code_ages[code] = pe.age_days
                if not code_votes:
                    n_parse_fail += 1
                top_codes = [code for code, _ in code_votes.most_common(args.n_predict)]
                predicted = [_parsed_event_to_standard(
                    type("PE", (), {"age_days": code_ages.get(c, 0), "event_type": "diagnosis",
                                     "event_code": c, "icd_version": "10",
                                     "raw_line": "", "value": None})()
                ) for c in top_codes]
            else:
                # Standard single-pass generation
                # v23/v24: use system prompt + greedy decoding + custom parser
                custom_system = None
                gen_temp = args.temperature
                gen_max_tokens = args.max_gen_tokens
                if args.prompt_version == "v23":
                    from data.prompt_v23 import SYSTEM_PROMPT_V23
                    custom_system = SYSTEM_PROMPT_V23
                    gen_max_tokens = max(args.max_gen_tokens, 512)
                elif args.prompt_version == "v24":
                    from data.prompt_v24 import SYSTEM_PROMPT_V24
                    custom_system = SYSTEM_PROMPT_V24
                    gen_max_tokens = max(args.max_gen_tokens, 256)
                elif args.prompt_version in ("v22", "v25", "v22_1shot"):
                    from data.prompt_v22 import SYSTEM_PROMPT_V22
                    custom_system = SYSTEM_PROMPT_V22
                    gen_max_tokens = max(args.max_gen_tokens, 256)
                if args.gen_temperature is not None:
                    gen_temp = args.gen_temperature

                if args.score_codes:
                    predicted = _score_code_readout(
                        model, tokenizer, prompt, custom_system,
                        _SCORE_CODES, _SCORE_CODE_TOKENS,
                        args.n_predict, device, args.score_chunk_size,
                        exclude=history_dx if args.mask_history else None,
                    )
                    gen_text = ""
                else:
                    gen_text = generate_trajectory(
                        model, tokenizer, prompt,
                        max_new_tokens=gen_max_tokens,
                        temperature=gen_temp,
                        device=device,
                        system_prompt=custom_system,
                        bad_words_ids=bad_words_ids,
                    )

                # Parse and filter to diagnoses only
                if args.score_codes:
                    pass  # predicted already built by the scoring readout
                elif args.prompt_version == "v23":
                    from data.prompt_v23 import parse_v23_output
                    parsed_dicts = parse_v23_output(gen_text)
                    if not parsed_dicts:
                        n_parse_fail += 1
                    predicted = [_parsed_event_to_standard(type("PE", (), {
                        "age_days": e.get("age_days", 0),
                        "event_type": "diagnosis",
                        "event_code": e.get("event_code", ""),
                        "icd_version": e.get("icd_version", "10"),
                        "raw_label": e.get("raw_label", ""),
                        "raw_line": e.get("raw_label", ""),
                        "value": None,
                    })()) for e in parsed_dicts[:args.n_predict]]
                elif args.prompt_version == "v24":
                    from data.prompt_v24 import parse_v24_output
                    parsed_dicts = parse_v24_output(gen_text)
                    if not parsed_dicts:
                        n_parse_fail += 1
                    predicted = [_parsed_event_to_standard(type("PE", (), {
                        "age_days": e.get("age_days", 0),
                        "event_type": "diagnosis",
                        "event_code": e.get("event_code", ""),
                        "icd_version": e.get("icd_version", "10"),
                        "raw_label": e.get("raw_label", ""),
                        "raw_line": e.get("raw_label", ""),
                        "value": None,
                    })()) for e in parsed_dicts[:args.n_predict]]
                else:
                    parsed_events = parse_trajectory_output(gen_text)
                    if not parsed_events:
                        n_parse_fail += 1
                    parsed_dx = [pe for pe in parsed_events if pe.event_type == "diagnosis"]
                    # --mask-history: drop any predicted code that's already in patient history
                    if args.mask_history:
                        parsed_dx = [pe for pe in parsed_dx
                                     if pe.event_code and pe.event_code[:3].upper() not in history_dx]
                    predicted = [_parsed_event_to_standard(pe) for pe in parsed_dx[:args.n_predict]]

            pp = PatientPrediction(
                patient_idx=pidx,
                cutoff_idx=cutoff_idx,
                cutoff_fraction=frac,
                n_history_events=cutoff_idx,
                n_future_events=n_events - cutoff_idx,
                predicted=predicted,
                ground_truth=gt[:args.n_predict],
                cohort=f"emb_{top_cohort}",
                history_dx_codes=sorted(history_dx),
            )
            # audit trail for the routing controls (kept in EvalRun.metadata,
            # since PatientPrediction is serialised via dataclasses.asdict)
            _routing_audit[f"{pidx}_{cutoff_idx}"] = [round(float(w), 4) for w in weights] + [int(top_cohort)]
            all_patient_preds.append(pp)
            n_ok += 1

        # Progress
        if (p_idx_in_list + 1) % 20 == 0:
            elapsed = time.time() - t0
            rate = (p_idx_in_list + 1) / elapsed * 60
            print(f"  [{p_idx_in_list + 1}/{len(all_test_pids)}] "
                  f"{n_ok} records, {n_skip} skipped, {n_parse_fail} parse fails, "
                  f"{elapsed:.0f}s elapsed ({rate:.1f} patients/min)", flush=True)

        # Periodic save every 500 patients — survives SLURM timeouts.
        # Writes partial EvalRun to <output>.partial.json so downstream analysis
        # can recover progress even if the job is killed.
        if (p_idx_in_list + 1) % 500 == 0:
            try:
                partial_run = EvalRun(
                    model_name=model_display_name,
                    model_variant=model_variant,
                    cohort_method="softmerge" if not args.no_adapter else "none",
                    n_predict=args.n_predict,
                    cutoff_fractions=args.cutoff_fractions,
                    data_dir=config.data_dir,
                    seed=args.seed,
                    timestamp=datetime.now().isoformat(),
                    patients=all_patient_preds,
                    metadata={"partial": True, "patients_so_far": p_idx_in_list + 1},
                )
                partial_path = args.output.replace('.json', '.partial.json')
                Path(partial_path).parent.mkdir(parents=True, exist_ok=True)
                save_eval_run(partial_run, partial_path)
                print(f"    [partial save → {partial_path}: {len(all_patient_preds)} records]", flush=True)
            except Exception as _exc:
                print(f"    [partial save skipped: {_exc}]", flush=True)

    elapsed = time.time() - t0
    if args.routing_nll_out:
        Path(args.routing_nll_out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.routing_nll_out, "w") as _fh:
            json.dump({"adapter_dir": str(adapter_dir), "n_cohorts": args.n_cohorts,
                       "rows": _routing_nll_rows}, _fh)
        print(f"\n  [routing-nll] wrote {len(_routing_nll_rows)} records -> {args.routing_nll_out} "
              f"in {elapsed:.0f}s")
        return
    print(f"\n  Done: {n_ok} records ({n_skip} skipped, {n_parse_fail} parse fails) "
          f"in {elapsed:.1f}s")

    # ------------------------------------------------------------------
    # Build EvalRun and save
    # ------------------------------------------------------------------
    run = EvalRun(
        model_name=model_display_name,
        model_variant=model_variant,
        data_dir=config.data_dir,
        n_predict=args.n_predict,
        cutoff_fractions=args.cutoff_fractions,
        cohort_method="softmerge" if not args.no_adapter else "none",
        seed=args.seed,
        timestamp=datetime.now().isoformat(),
        patients=all_patient_preds,
        metadata={
            "preset": args.preset,
            "n_cohorts": args.n_cohorts,
            "merge_temperature": args.merge_temperature,
            "temperature": args.temperature,
            "max_gen_tokens": args.max_gen_tokens,
            "max_patients": args.max_patients,
            "min_future": args.min_future,
            "n_patients_evaluated": len(all_test_pids),
            "no_adapter": args.no_adapter,
            "no_guidance": args.no_guidance,
            "dynamic_routing": args.dynamic_routing,
            "adapter_single": args.adapter_single,
            "dynamic_temperature": args.dynamic_temperature,
            "routing_mode": args.routing_mode,
            "adapter_mix": args.adapter_mix,
            "shuffle_seed": args.shuffle_seed,
            "shuffle_prompt_too": args.shuffle_prompt_too,
            "shuffle_events": args.shuffle_events,
            "tag_code_status": args.tag_code_status,
            "status_window_days": args.status_window_days,
            "adapter_dir": str(adapter_dir),
            "patient_list": args.patient_list,
            "routing_audit": _routing_audit,
        },
    )

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    save_eval_run(run, args.output)

    # Print metrics
    summary_label = f"{model_display_name} (K=1)"
    metrics = compute_trajectory_set_metrics(run)
    print_trajectory_set_summary(metrics, summary_label)

    # Per-disease breakdown (diagnosis ICD chapters only)
    gm = compute_per_group_metrics(run, level="icd_chapter", min_count=5)
    print_per_group_summary(gm, level="icd_chapter", label=summary_label)

    # Per-CCSR body system breakdown
    gm_ccsr = compute_per_group_metrics(run, level="ccsr_body_system", min_count=5)
    print_per_group_summary(gm_ccsr, level="ccsr_body_system", label=summary_label)

    # Focused dx-only summary (skip degenerate type/drug_class metrics)
    print_dx_summary(metrics, summary_label, args.n_predict)


def print_dx_summary(metrics, label: str, n_predict: int):
    """Print a concise diagnosis-only summary with only meaningful metrics."""
    print()
    print("=" * 60)
    print(f"  DIAGNOSIS PREDICTION SUMMARY — {label}")
    print("=" * 60)
    print(f"  Patients:            {metrics.n_patients}")
    print(f"  Predictions/patient: {n_predict}")
    print()
    print(f"  ICD Chapter F1:      {metrics.icd_chapter_f1:.4f}  (std: {metrics.icd_chapter_f1_std:.4f})")
    print(f"  Clinical Group F1:   {metrics.clinical_group_f1:.4f}  (std: {metrics.clinical_group_f1_std:.4f})")
    print(f"  CCSR Body Sys F1:    {metrics.ccsr_body_system_f1:.4f}  (std: {metrics.ccsr_body_system_f1_std:.4f})")
    print(f"  Exact Code F1:       {metrics.code_f1:.4f}  (std: {metrics.code_f1_std:.4f})")
    print(f"  Timing MAE:          {metrics.timing_mae_days:.1f} days")
    print(f"  Timing Score:        {metrics.timing_score_mean:.4f}  [exp(-|diff|/30)]")
    print()
    print(f"  Hit rate (chapter):  {metrics.hit_rate_chapter:.4f}")
    print(f"  Hit rate (code):     {metrics.hit_rate_code:.4f}")
    print(f"  Hit rate (clin grp): {metrics.hit_rate_clinical_group:.4f}")
    print(f"  Hit rate (CCSR):     {metrics.hit_rate_ccsr:.4f}")
    if metrics.novel_fraction > 0:
        print()
        print(f"  Novel dx F1:         {metrics.novel_f1:.4f}  (std: {metrics.novel_f1_std:.4f})")
        print(f"  Recurring dx F1:     {metrics.recurring_f1:.4f}  (std: {metrics.recurring_f1_std:.4f})")
        print(f"  Novel fraction:      {metrics.novel_fraction:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
