"""TinyLoRA/Qwen trajectory prediction runner for distributional evaluation.

Loads Qwen2.5-7B-Instruct (optionally with a TinyLoRA adapter), generates
future trajectory text for eval patients, parses events, converts to
StandardEvent format, computes distributional metrics, and saves EvalRun JSON.

Reuses existing infrastructure from data.prepare_trajectory (prompt building,
output parsing, choose_cutoff) and train.py (model loading).

Usage:
    python run_distrib_tinylora.py \
        --preset trajectory_224params \
        --adapter-path adapters/emb_0/adapter.pt \
        --cohorts emb_0 \
        --n-predict 5 \
        --output results/tinylora_distrib.json
"""

import os
import sys
import argparse
import importlib.util
import time
import numpy as np
import torch
from pathlib import Path
from datetime import datetime

# ---------------------------------------------------------------------------
# Path setup (same pattern as train.py)
# ---------------------------------------------------------------------------
_LOCAL_DIR = str(Path(__file__).resolve().parent)
_TINYLORA_ROOT = Path(
    os.environ.get("TINYLORA_ROOT", str(Path(__file__).resolve().parent / "third_party" / "tinylora"))
)

if _LOCAL_DIR not in sys.path:
    sys.path.insert(0, _LOCAL_DIR)
if str(_TINYLORA_ROOT) not in sys.path:
    sys.path.append(str(_TINYLORA_ROOT))

# ---------------------------------------------------------------------------
# Local imports
# ---------------------------------------------------------------------------
from config import TrainConfig, PRESETS
from data.prepare_trajectory import (
    MIMICTextDataset,
    ParsedEvent,
    build_trajectory_prompt,
    parse_trajectory_output,
    choose_cutoff,
    parse_event_label,
)
from data.drug_classes import get_drug_class
from data.clinical_groups import get_clinical_group
from data.ccsr_groups import get_ccsr_body_system
from distrib_schema import (
    StandardEvent,
    PatientPrediction,
    EvalRun,
    save_eval_run,
    get_icd_chapter,
)
from distrib_metrics import (
    compute_all_distrib_metrics,
    print_distrib_summary,
)


# ---------------------------------------------------------------------------
# Cohort imports (same importlib trick as train.py)
# ---------------------------------------------------------------------------

def _import_from_file(name, filepath):
    spec = importlib.util.spec_from_file_location(name, str(filepath))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _setup_cohorts():
    """Import cohort assignment from tinylora's data/cohorts.py."""
    if "data.prepare_mimic_text" not in sys.modules:
        pmt = _import_from_file(
            "data.prepare_mimic_text",
            _TINYLORA_ROOT / "data" / "prepare_mimic_text.py",
        )
        sys.modules["data.prepare_mimic_text"] = pmt

    cohorts_mod = _import_from_file(
        "tinylora_cohorts",
        _TINYLORA_ROOT / "data" / "cohorts.py",
    )

    # Restore local dir priority
    if sys.path[0] != _LOCAL_DIR:
        if _LOCAL_DIR in sys.path:
            sys.path.remove(_LOCAL_DIR)
        sys.path.insert(0, _LOCAL_DIR)

    return cohorts_mod


# ---------------------------------------------------------------------------
# Conversion helpers
# ---------------------------------------------------------------------------

def _parsed_event_to_standard(pe: ParsedEvent) -> StandardEvent:
    """Convert a ParsedEvent from parse_trajectory_output() to StandardEvent."""
    icd_ch = ""
    drug_cls = ""
    clin_grp = ""
    ccsr_bs = ""

    if pe.event_type == "diagnosis" and pe.icd_version == "10":
        icd_ch = get_icd_chapter(pe.event_code)
        clin_grp = get_clinical_group(pe.event_code)
        ccsr_bs = get_ccsr_body_system(pe.event_code)
    elif pe.event_type == "drug":
        drug_cls = get_drug_class(pe.event_code) or ""

    return StandardEvent(
        age_days=pe.age_days,
        event_type=pe.event_type,
        event_code=pe.event_code,
        icd_version=pe.icd_version,
        icd_chapter=icd_ch,
        drug_class=drug_cls,
        clinical_group=clin_grp,
        ccsr_body_system=ccsr_bs,
        raw_label=pe.raw_line,
        value=pe.value,
    )


def _extract_ground_truth(
    patient_data: np.ndarray,
    cutoff_idx: int,
    labels: list,
    n_predict: int,
) -> list:
    """Extract ground truth future events as StandardEvents."""
    future = patient_data[cutoff_idx:]
    events = []
    for row in future:
        tid = int(row[2])
        age_days = int(row[1])
        if tid < 0 or tid >= len(labels):
            continue
        label = labels[tid]
        if label in ("Padding", "No event"):
            continue
        parsed = parse_event_label(label)
        if parsed["type"] == "special":
            continue

        code = parsed.get("code", parsed.get("name", ""))
        icd_ver = parsed.get("version", "")
        icd_ch = ""
        drug_cls = ""

        clin_grp = ""
        ccsr_bs = ""
        if parsed["type"] == "diagnosis" and icd_ver == "10":
            icd_ch = get_icd_chapter(code)
            clin_grp = get_clinical_group(code)
            ccsr_bs = get_ccsr_body_system(code)
        elif parsed["type"] == "drug":
            drug_cls = get_drug_class(code) or ""

        events.append(StandardEvent(
            age_days=age_days,
            event_type=parsed["type"],
            event_code=code,
            icd_version=icd_ver,
            icd_chapter=icd_ch,
            drug_class=drug_cls,
            clinical_group=clin_grp,
            ccsr_body_system=ccsr_bs,
            raw_label=label,
        ))
        if len(events) >= n_predict:
            break
    return events


# ---------------------------------------------------------------------------
# Model loading + generation
# ---------------------------------------------------------------------------

def load_model(config: TrainConfig, adapter_path: str = None, device: str = "cuda"):
    """Load Qwen model with optional TinyLoRA adapter.

    Returns (model, tokenizer).
    """
    from train import load_base_model
    from tinylora import TinyLoRAModel

    model, tokenizer = load_base_model(config)

    if adapter_path:
        print(f"Loading TinyLoRA adapter: {adapter_path}")
        lora_model = TinyLoRAModel(
            base_model=model,
            r=config.lora.r,
            u=config.lora.u,
            n_tie=config.lora.n_tie,
            target_modules=config.lora.target_modules,
            random_seed=config.lora.random_seed,
        )
        lora_model.load_adapter(adapter_path)
        print(f"  Adapter loaded ({lora_model.num_trainable_params()} trainable params)")
        return lora_model, tokenizer

    return model, tokenizer


def format_prompt_chat(prompt: str, tokenizer, system_prompt: str = None) -> str:
    """Wrap prompt in chat template if tokenizer supports it.

    system_prompt: Optional system message for chat models. Prepended as a
    "system" role message before the user prompt.
    """
    if hasattr(tokenizer, "chat_template") and tokenizer.chat_template is not None:
        def _render(msgs):
            # Try disabling Qwen3 thinking mode (silently ignored by other templates).
            try:
                return tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                return tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True,
                )
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        try:
            return _render(messages)
        except Exception:
            # Some templates (Mistral/BioMistral) have no system role and enforce
            # strict user/assistant alternation, raising a jinja TemplateError on a
            # leading system message. Fold the system prompt into the first user turn.
            if system_prompt:
                return _render([{"role": "user", "content": f"{system_prompt}\n\n{prompt}"}])
            raise
    return prompt


import os as _os
import re as _re
# Reasoning-model output handling, selected via env REASONING_MODE:
#   "none"    (default) — plain decode, current behavior
#   "think"   — Qwen3.5-style: strip everything up to and including the last </think>
#   "harmony" — GPT-OSS-style: keep special tokens and extract the final channel
_REASONING_MODE = _os.environ.get("REASONING_MODE", "none")


def _strip_think(text: str) -> str:
    """Drop a leading <think>...</think> reasoning block; keep the final answer."""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[-1].strip()
    # Reasoning never closed (ran past max_new_tokens) → no usable answer.
    if "<think>" in text:
        return ""
    return text


def _extract_harmony_final(raw: str) -> str:
    """Extract the GPT-OSS harmony 'final' channel content from a raw (special-token
    preserving) decode. Format: ...<|channel|>final<|message|>ANSWER<|return|>."""
    m = list(_re.finditer(r"<\|channel\|>final<\|message\|>", raw))
    if m:
        tail = raw[m[-1].end():]
        for stop in ("<|return|>", "<|end|>", "<|start|>"):
            if stop in tail:
                tail = tail.split(stop, 1)[0]
        return tail.strip()
    # No final channel emitted (reasoning overran) → strip markers as a fallback.
    return _re.sub(r"<\|[^|]*\|>", " ", raw).strip()


@torch.no_grad()
def generate_trajectory(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    device: str = "cuda",
    system_prompt: str = None,
    bad_words_ids: list = None,
) -> str:
    """Generate trajectory text from a prompt.

    temperature: Sampling temperature. If <= 0, greedy decoding (do_sample=False).
    system_prompt: Optional system message (for chat-formatted models).
    bad_words_ids: Optional list of token-id lists forbidden anywhere in output.
        Used for hard-masking ICD-10 history codes at decode time.
    """
    formatted = format_prompt_chat(prompt, tokenizer, system_prompt=system_prompt)
    inputs = tokenizer(
        formatted, return_tensors="pt", truncation=True, max_length=4096
    ).to(device)

    prompt_len = inputs["input_ids"].shape[1]

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    if bad_words_ids:
        gen_kwargs["bad_words_ids"] = bad_words_ids

    if temperature is None or temperature <= 0:
        outputs = model.generate(
            **inputs,
            do_sample=False,  # greedy decoding
            **gen_kwargs,
        )
    else:
        outputs = model.generate(
            **inputs,
            do_sample=True,
            temperature=temperature,
            **gen_kwargs,
        )

    gen_tokens = outputs[0][prompt_len:]
    if _REASONING_MODE == "harmony":
        # keep special tokens so the channel markers survive, then pull the final channel
        return _extract_harmony_final(tokenizer.decode(gen_tokens, skip_special_tokens=False))
    text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
    if _REASONING_MODE == "think":
        text = _strip_think(text)
    return text


@torch.no_grad()
def generate_trajectory_ar(
    model,
    tokenizer,
    prompt: str,
    cutoff_age_days: int,
    horizon_days: int = 365,
    max_events: int = 50,
    max_new_tokens: int = 128,
    temperature: float = 0.7,
    device: str = "cuda",
    dx_only: bool = True,
) -> list:
    """Generate trajectory autoregressively, one event at a time.

    Appends each generated event back to the prompt and re-generates until:
    - Predicted age exceeds cutoff_age_days + horizon_days
    - No valid event can be parsed (parse failure)
    - max_events reached

    Args:
        prompt: Base prompt (history + instruction), WITHOUT the
            "Predicted next N diagnoses:" trailer — this function adds its own.
        cutoff_age_days: Age in days at the cutoff point.
        horizon_days: Generate events up to this many days past cutoff.
        max_events: Safety cap on number of events generated.
        max_new_tokens: Token budget per single-event generation step.
        temperature: Sampling temperature.
        device: Device string.
        dx_only: If True, skip non-diagnosis events (but continue generating).

    Returns:
        List of ParsedEvent objects within the horizon.
    """
    horizon_end = cutoff_age_days + horizon_days
    pred_label = "diagnoses" if dx_only else "events"
    trailer = f"Predicted next 1 {pred_label}:\n"

    # Build running prompt: base prompt + accumulated events + trailer
    accumulated_lines = []
    collected_events = []
    max_consecutive_failures = 5
    consecutive_failures = 0

    for _ in range(max_events + 20):  # extra budget for skipped non-dx events
        # Assemble full prompt
        accumulated_text = "\n".join(accumulated_lines)
        if accumulated_lines:
            current_prompt = prompt + "\n" + accumulated_text + "\n" + trailer
        else:
            current_prompt = prompt + "\n" + trailer

        # Truncate if too long: keep instruction + recent history + all predictions
        formatted = format_prompt_chat(current_prompt, tokenizer)
        input_ids = tokenizer(
            formatted, return_tensors="pt", truncation=True, max_length=4096
        ).to(device)

        prompt_len = input_ids["input_ids"].shape[1]
        outputs = model.generate(
            **input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
        gen_tokens = outputs[0][prompt_len:]
        gen_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)

        # Parse the first event from the generated text
        parsed_events = parse_trajectory_output(gen_text)
        if not parsed_events:
            consecutive_failures += 1
            if consecutive_failures >= max_consecutive_failures:
                break
            continue
        consecutive_failures = 0

        pe = parsed_events[0]

        # Check horizon
        if pe.age_days > horizon_end:
            break

        # Format the event line for appending back to prompt
        age_years = pe.age_days // 365
        age_rem_days = pe.age_days % 365
        age_str = f"{age_years}y {age_rem_days}d"

        # Reconstruct the event detail from parsed fields
        if pe.event_type == "diagnosis":
            ver = pe.icd_version or "10"
            detail = f"Diagnosis ICD-{ver} {pe.event_code}"
        elif pe.event_type == "procedure":
            ver = pe.icd_version or "9"
            detail = f"Procedure ICD-{ver} {pe.event_code}"
        elif pe.event_type == "drug":
            detail = f"Drug {pe.event_code}"
        elif pe.event_type == "lab":
            detail = f"Lab {pe.event_code}"
        elif pe.event_type == "vital":
            detail = f"Vital {pe.event_code}"
        else:
            detail = pe.raw_line.split(":", 1)[-1].strip() if ":" in pe.raw_line else pe.event_code

        event_line = f"- Age {age_str}: {detail}"
        accumulated_lines.append(event_line)

        # Filter: if dx_only and this isn't a diagnosis, skip collecting but keep in prompt
        if dx_only and pe.event_type != "diagnosis":
            continue

        collected_events.append(pe)
        if len(collected_events) >= max_events:
            break

    return collected_events


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="TinyLoRA/Qwen distributional trajectory evaluation")
    parser.add_argument("--preset", type=str, default="trajectory_224params",
                        choices=list(PRESETS.keys()),
                        help="Config preset name")
    parser.add_argument("--adapter-path", type=str, default=None,
                        help="Path to TinyLoRA adapter checkpoint")
    parser.add_argument("--instruction", type=str, default=None,
                        help="Custom trajectory instruction (inline)")
    parser.add_argument("--instruction-file", type=str, default=None,
                        help="Path to file containing custom instruction")
    parser.add_argument("--cohort-method", type=str, default=None,
                        help="Override cohort method from preset")
    parser.add_argument("--cluster-path", type=str,
                        default=os.environ.get("PRIME_SPECIALTY_PATH", ""))
    parser.add_argument("--cohorts", nargs="*", default=None,
                        help="Specific cohort names to evaluate")
    parser.add_argument("--n-predict", type=int, default=5)
    parser.add_argument("--cutoff-fractions", nargs="+", type=float, default=[0.5])
    parser.add_argument("--min-future", type=int, default=3)
    parser.add_argument("--max-eval-patients", type=int, default=200)
    parser.add_argument("--max-gen-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    config = PRESETS[args.preset]

    if args.cohort_method:
        config.cohort_method = args.cohort_method

    # Load custom instruction
    instruction = args.instruction
    if args.instruction_file:
        instruction = Path(args.instruction_file).read_text().strip()

    # Output path
    if args.output is None:
        variant = "adapted" if args.adapter_path else "base"
        args.output = f"results/tinylora_distrib_n{args.n_predict}_{variant}.json"

    # Load MIMIC dataset
    print("Loading MIMIC dataset...")
    dataset = MIMICTextDataset(
        split="train",
        data_dir=Path(config.data_dir),
        max_events=config.max_events,
        min_history=config.min_history,
    )
    labels = dataset.labels
    print(f"  {dataset.num_patients} patients, {len(labels)} labels")

    # Assign cohorts
    print(f"\nAssigning cohorts (method={config.cohort_method}) ...")
    cohorts_mod = _setup_cohorts()

    cohort_kwargs = {"method": config.cohort_method}
    if config.cohort_method == "embedding":
        cohort_kwargs["cluster_path"] = args.cluster_path
    cohorts = cohorts_mod.assign_cohorts(dataset, **cohort_kwargs)

    if args.cohorts:
        cohorts = {k: v for k, v in cohorts.items() if k in args.cohorts}
        if not cohorts:
            print(f"ERROR: No matching cohorts. Available: {sorted(cohorts_mod.assign_cohorts(dataset, **cohort_kwargs).keys())}")
            return

    print(f"  {len(cohorts)} cohorts: {sorted(cohorts.keys())}")

    # Load model
    print(f"\nLoading model: {config.model_name}...")
    model, tokenizer = load_model(config, args.adapter_path, device)
    model.eval()

    # Run evaluation
    all_patient_preds = []

    for cohort_name in sorted(cohorts.keys()):
        patients = cohorts[cohort_name]
        _, val_patients = cohorts_mod.get_cohort_split(
            patients, val_fraction=0.2, seed=args.seed,
        )

        if len(val_patients) > args.max_eval_patients:
            rng = np.random.default_rng(args.seed)
            val_patients = rng.choice(val_patients, args.max_eval_patients, replace=False).tolist()

        print(f"\n--- Cohort: {cohort_name} ({len(val_patients)} patients) ---")

        for frac in args.cutoff_fractions:
            t0 = time.time()
            n_ok = 0
            n_skip = 0
            n_parse_fail = 0

            for pidx in val_patients:
                pdata = dataset.get_patient_data(pidx)
                n_events = len(pdata)

                cutoff_idx = choose_cutoff(
                    pdata, min_history=config.min_history,
                    min_future=args.min_future, fixed_fraction=frac,
                )
                if cutoff_idx is None:
                    n_skip += 1
                    continue

                # Ground truth
                gt = _extract_ground_truth(pdata, cutoff_idx, labels, args.n_predict)
                if len(gt) < args.min_future:
                    n_skip += 1
                    continue

                # Build prompt using existing infrastructure
                prompt, _ = build_trajectory_prompt(
                    pdata, labels, cutoff_idx,
                    n_predict=args.n_predict,
                    max_events=config.max_events,
                    instruction=instruction,
                )

                # Generate
                gen_text = generate_trajectory(
                    model, tokenizer, prompt,
                    max_new_tokens=args.max_gen_tokens,
                    temperature=args.temperature,
                    device=device,
                )

                # Parse generated events (returns list[ParsedEvent])
                parsed_events = parse_trajectory_output(gen_text)
                if not parsed_events:
                    n_parse_fail += 1

                # Convert to StandardEvent
                predicted = [_parsed_event_to_standard(pe) for pe in parsed_events[:args.n_predict]]

                pp = PatientPrediction(
                    patient_idx=int(pidx),
                    cutoff_idx=cutoff_idx,
                    cutoff_fraction=frac,
                    n_history_events=cutoff_idx,
                    n_future_events=n_events - cutoff_idx,
                    predicted=predicted,
                    ground_truth=gt[:args.n_predict],
                    cohort=cohort_name,
                )
                all_patient_preds.append(pp)
                n_ok += 1

            elapsed = time.time() - t0
            print(f"  cutoff={frac:.0%}: {n_ok} patients ({n_skip} skipped, "
                  f"{n_parse_fail} parse failures) in {elapsed:.1f}s")

    # Build EvalRun
    variant = "adapted" if args.adapter_path else "base"
    run = EvalRun(
        model_name="TinyLoRA" if args.adapter_path else "Qwen",
        model_variant=f"{config.model_name}_{variant}",
        data_dir=config.data_dir,
        n_predict=args.n_predict,
        cutoff_fractions=args.cutoff_fractions,
        cohort_method=config.cohort_method,
        seed=args.seed,
        timestamp=datetime.now().isoformat(),
        patients=all_patient_preds,
        metadata={
            "preset": args.preset,
            "adapter_path": args.adapter_path,
            "temperature": args.temperature,
            "max_gen_tokens": args.max_gen_tokens,
            "instruction": instruction,
            "max_eval_patients": args.max_eval_patients,
            "min_future": args.min_future,
        },
    )

    # Save
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    save_eval_run(run, args.output)

    # Compute and print metrics
    metrics = compute_all_distrib_metrics(run)
    print_distrib_summary(metrics, f"{run.model_name} ({variant})")

    # Per-cohort metrics
    cohort_names = sorted(set(pp.cohort for pp in all_patient_preds))
    if len(cohort_names) > 1:
        for cn in cohort_names:
            m = compute_all_distrib_metrics(run, cohort=cn)
            print_distrib_summary(m, f"{run.model_name} ({variant}) — {cn}")


if __name__ == "__main__":
    main()
