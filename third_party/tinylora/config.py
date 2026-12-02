"""Hyperparameter configurations for TinyLoRA + GRPO training."""

from dataclasses import dataclass, field
import os
from pathlib import Path


@dataclass
class TinyLoRAConfig:
    """Configuration for TinyLoRA adapter."""
    r: int = 2               # Frozen SVD rank (paper finds r=2 optimal)
    u: int = 1               # Trainable projection dimension
    n_tie: int = 1           # Weight tying factor (modules per shared v)
    target_modules: list[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])
    random_seed: int = 42


@dataclass
class GRPOConfig:
    """Configuration for GRPO training."""
    k: int = 4                # Number of completions per prompt
    beta: float = 0.0         # KL penalty coefficient (0 = no KL penalty)
    eps: float = 1e-8         # Epsilon for advantage normalization
    max_gen_tokens: int = 32  # Max tokens to generate per completion
    temperature: float = 0.7  # Sampling temperature for generation


@dataclass
class GEPAConfig:
    """Configuration for GEPA prompt evolution."""
    num_iterations: int = 20       # Evolution budget
    population_size: int = 8       # Max candidates in pool
    train_batch_size: int = 16     # Patients per minibatch eval
    val_batch_size: int = 64       # Patients for Pareto scoring
    reflection_max_tokens: int = 512
    reflection_temperature: float = 0.7
    early_stop_patience: int = 3
    seed: int = 42


@dataclass
class TrainConfig:
    """Full training configuration."""
    # Model
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    load_in_4bit: bool = True

    # Task
    task: str = "next_event"                # "next_event" or "mortality"
    mortality_horizon_days: int = 365
    mortality_balanced_sampling: bool = True  # 50/50 pos/neg in each batch

    # Data
    data_dir: str = os.environ.get("PRIME_DATA_DIR", "")
    max_events: int = 200      # Max events in patient history prompt
    min_history: int = 5       # Min events before cutoff point

    # Cohort
    cohort_method: str = "icd_chapter"
    min_cohort_size: int = 500
    val_fraction: float = 0.2
    embedding_cluster_path: str = "analysis/outputs/cluster_assignments.npz"
    selected_clusters: list[int] | None = None  # None = all clusters

    # Training
    batch_size: int = 32
    learning_rate: float = 5e-4
    num_steps: int = 1000
    log_every: int = 50
    eval_every: int = 200
    seed: int = 42

    # TinyLoRA
    lora: TinyLoRAConfig = field(default_factory=TinyLoRAConfig)

    # GRPO
    grpo: GRPOConfig = field(default_factory=GRPOConfig)

    # GEPA
    gepa: GEPAConfig = field(default_factory=GEPAConfig)

    # Interleaved co-evolution
    interleaved_rounds: int = 5          # outer co-evolution rounds
    grpo_steps_per_round: int = 40       # GRPO steps per round (5x40 = 200 total)
    gepa_iters_per_round: int = 4        # GEPA iterations per round (5x4 = 20 total)
    interleaved_suffix: str = "interleaved"  # output dir suffix
    sequential_suffix: str = "sequential"     # output dir suffix for sequential mode

    # Stability
    max_grad_norm: float | None = None            # gradient clipping (None = disabled)
    v_decay_on_prompt_change: float = 1.0         # decay v vectors when instruction changes (1.0 = no decay)

    # Output
    output_dir: str = "adapters"
    save_adapters: bool = True


# Preset configs for sweeps
SWEEP_CONFIGS = {
    "tiny_1param": TrainConfig(
        lora=TinyLoRAConfig(r=2, u=1, n_tie=224),
        num_steps=2000,
        learning_rate=5e-4,
    ),
    "small_224params": TrainConfig(
        lora=TinyLoRAConfig(r=2, u=1, n_tie=1),
        grpo=GRPOConfig(k=8, temperature=2.0),
        batch_size=8,
        num_steps=50,
        learning_rate=1e-3,
        log_every=5,
        eval_every=25,
    ),
    "medium_896params": TrainConfig(
        lora=TinyLoRAConfig(r=2, u=4, n_tie=1),
        num_steps=1000,
        learning_rate=5e-5,
    ),
    "large_14336params": TrainConfig(
        lora=TinyLoRAConfig(r=2, u=64, n_tie=1),
        num_steps=500,
        learning_rate=1e-5,
    ),
    # Smoke test with small model
    "smoke_test": TrainConfig(
        model_name="Qwen/Qwen2.5-0.5B-Instruct",
        load_in_4bit=False,
        lora=TinyLoRAConfig(r=2, u=1, n_tie=1),
        grpo=GRPOConfig(k=4),
        batch_size=8,
        num_steps=10,
        learning_rate=1e-4,
        eval_every=5,
        log_every=2,
    ),
    # Mortality prediction — 224 trainable params
    "mortality_224params": TrainConfig(
        task="mortality",
        max_events=80,  # ~1600 tokens with instruction, fits in 2048
        lora=TinyLoRAConfig(r=2, u=1, n_tie=1),
        grpo=GRPOConfig(k=8, temperature=1.0, max_gen_tokens=5),
        batch_size=16,
        num_steps=200,
        learning_rate=1e-3,
        log_every=10,
        eval_every=50,
    ),
    # Mortality smoke test with small model
    "mortality_smoke": TrainConfig(
        task="mortality",
        model_name="Qwen/Qwen2.5-0.5B-Instruct",
        load_in_4bit=False,
        max_events=80,
        lora=TinyLoRAConfig(r=2, u=1, n_tie=1),
        grpo=GRPOConfig(k=4, temperature=1.0, max_gen_tokens=5),
        batch_size=8,
        num_steps=10,
        learning_rate=1e-3,
        eval_every=5,
        log_every=2,
    ),
    # GEPA-only: evolve prompt, no weight training
    "gepa_only": TrainConfig(
        task="mortality",
        max_events=80,
        lora=TinyLoRAConfig(r=2, u=1, n_tie=1),
        grpo=GRPOConfig(k=8, temperature=1.0, max_gen_tokens=5),
        batch_size=16,
        num_steps=0,  # No GRPO training
        learning_rate=1e-3,
        log_every=10,
        eval_every=50,
        gepa=GEPAConfig(num_iterations=20, population_size=8, train_batch_size=32, val_batch_size=128),
    ),
    # GEPA + TinyLoRA: evolve prompt then train adapter
    "gepa_tinylora": TrainConfig(
        task="mortality",
        max_events=80,
        lora=TinyLoRAConfig(r=2, u=1, n_tie=1),
        grpo=GRPOConfig(k=8, temperature=1.0, max_gen_tokens=5),
        batch_size=16,
        num_steps=200,  # GRPO steps after GEPA
        learning_rate=1e-3,
        log_every=10,
        eval_every=50,
        gepa=GEPAConfig(num_iterations=20, population_size=8, train_batch_size=32, val_batch_size=128),
    ),
    # GEPA improved: multi-seed, enriched reflection, calibration-aware acceptance
    "gepa_improved": TrainConfig(
        task="mortality",
        max_events=80,
        lora=TinyLoRAConfig(r=2, u=1, n_tie=1),
        grpo=GRPOConfig(k=8, temperature=1.0, max_gen_tokens=5),
        batch_size=16,
        num_steps=0,  # GEPA-only, no GRPO training
        learning_rate=1e-3,
        log_every=10,
        eval_every=50,
        gepa=GEPAConfig(num_iterations=20, population_size=8, train_batch_size=32, val_batch_size=128),
    ),
    # GEPA smoke test with small model
    "gepa_smoke": TrainConfig(
        task="mortality",
        model_name="Qwen/Qwen2.5-0.5B-Instruct",
        load_in_4bit=False,
        max_events=80,
        lora=TinyLoRAConfig(r=2, u=1, n_tie=1),
        grpo=GRPOConfig(k=4, temperature=1.0, max_gen_tokens=5),
        batch_size=8,
        num_steps=5,  # Minimal GRPO steps
        learning_rate=1e-3,
        eval_every=5,
        log_every=2,
        gepa=GEPAConfig(num_iterations=3, population_size=4, train_batch_size=8, val_batch_size=16),
    ),
    # === Improvement experiments ===
    # Fix 1: TinyLoRA-only with high temperature (force Yes/No diversity in k=8)
    "mortality_hightemp": TrainConfig(
        task="mortality",
        max_events=80,
        lora=TinyLoRAConfig(r=2, u=1, n_tie=1),
        grpo=GRPOConfig(k=8, temperature=3.0, max_gen_tokens=5),
        batch_size=16,
        num_steps=500,
        learning_rate=1e-3,
        log_every=25,
        eval_every=100,
    ),
    # Fix 2: TinyLoRA-only with larger adapter (u=4, 896 params)
    "mortality_896params": TrainConfig(
        task="mortality",
        max_events=80,
        lora=TinyLoRAConfig(r=2, u=4, n_tie=1),
        grpo=GRPOConfig(k=8, temperature=3.0, max_gen_tokens=5),
        batch_size=16,
        num_steps=500,
        learning_rate=5e-4,
        log_every=25,
        eval_every=100,
    ),
    # Fix 3: GEPA + TinyLoRA with lower lr (preserve GEPA's gains)
    "gepa_tinylora_lowlr": TrainConfig(
        task="mortality",
        max_events=80,
        lora=TinyLoRAConfig(r=2, u=1, n_tie=1),
        grpo=GRPOConfig(k=8, temperature=2.0, max_gen_tokens=5),
        batch_size=16,
        num_steps=500,
        learning_rate=1e-4,
        log_every=25,
        eval_every=100,
        gepa=GEPAConfig(num_iterations=20, population_size=8, train_batch_size=32, val_batch_size=128),
    ),
    # Fix 4: GEPA + larger TinyLoRA + lower lr (best of everything)
    "gepa_tinylora_896": TrainConfig(
        task="mortality",
        max_events=80,
        lora=TinyLoRAConfig(r=2, u=4, n_tie=1),
        grpo=GRPOConfig(k=8, temperature=2.0, max_gen_tokens=5),
        batch_size=16,
        num_steps=500,
        learning_rate=1e-4,
        log_every=25,
        eval_every=100,
        gepa=GEPAConfig(num_iterations=20, population_size=8, train_batch_size=32, val_batch_size=128),
    ),
    # === Embedding subgroup experiments ===
    # TinyLoRA-only on embedding cohorts
    "emb_mortality_224params": TrainConfig(
        task="mortality",
        cohort_method="embedding",
        max_events=80,
        lora=TinyLoRAConfig(r=2, u=1, n_tie=1),
        grpo=GRPOConfig(k=8, temperature=3.0, max_gen_tokens=5),
        batch_size=16,
        num_steps=200,
        learning_rate=1e-3,
        log_every=10,
        eval_every=50,
    ),
    # GEPA-only on embedding cohorts
    "emb_gepa_only": TrainConfig(
        task="mortality",
        cohort_method="embedding",
        max_events=80,
        lora=TinyLoRAConfig(r=2, u=1, n_tie=1),
        grpo=GRPOConfig(k=8, temperature=1.0, max_gen_tokens=5),
        batch_size=16,
        num_steps=0,
        learning_rate=1e-3,
        log_every=10,
        eval_every=50,
        gepa=GEPAConfig(num_iterations=20, population_size=8, train_batch_size=32, val_batch_size=128),
    ),
    # GEPA + TinyLoRA on embedding cohorts
    "emb_gepa_tinylora": TrainConfig(
        task="mortality",
        cohort_method="embedding",
        max_events=80,
        lora=TinyLoRAConfig(r=2, u=1, n_tie=1),
        grpo=GRPOConfig(k=8, temperature=3.0, max_gen_tokens=5),
        batch_size=16,
        num_steps=200,
        learning_rate=1e-3,
        log_every=10,
        eval_every=50,
        gepa=GEPAConfig(num_iterations=20, population_size=8, train_batch_size=32, val_batch_size=128),
    ),
    # Baseline (zero-shot) on embedding cohorts
    "emb_baseline": TrainConfig(
        task="mortality",
        cohort_method="embedding",
        max_events=80,
        lora=TinyLoRAConfig(r=2, u=1, n_tie=1),
        grpo=GRPOConfig(k=8, temperature=1.0, max_gen_tokens=5),
        batch_size=16,
        num_steps=0,
        learning_rate=1e-3,
        log_every=10,
        eval_every=50,
    ),
    # === Interleaved co-evolution ===
    # Interleaved GEPA + TinyLoRA on embedding cohorts (same total budget as sequential)
    "emb_interleaved": TrainConfig(
        task="mortality",
        cohort_method="embedding",
        max_events=80,
        lora=TinyLoRAConfig(r=2, u=1, n_tie=1),
        grpo=GRPOConfig(k=8, temperature=3.0, max_gen_tokens=5),
        batch_size=16,
        num_steps=200,  # total GRPO steps (overridden by interleaved loop)
        learning_rate=1e-3,
        log_every=10,
        eval_every=50,
        gepa=GEPAConfig(num_iterations=20, population_size=8, train_batch_size=32, val_batch_size=128),
        interleaved_rounds=5,
        grpo_steps_per_round=40,
        gepa_iters_per_round=4,
    ),
    # Interleaved GEPA + TinyLoRA on ICD chapter cohorts
    "interleaved": TrainConfig(
        task="mortality",
        max_events=80,
        lora=TinyLoRAConfig(r=2, u=1, n_tie=1),
        grpo=GRPOConfig(k=8, temperature=3.0, max_gen_tokens=5),
        batch_size=16,
        num_steps=200,
        learning_rate=1e-3,
        log_every=10,
        eval_every=50,
        gepa=GEPAConfig(num_iterations=20, population_size=8, train_batch_size=32, val_batch_size=128),
        interleaved_rounds=5,
        grpo_steps_per_round=40,
        gepa_iters_per_round=4,
    ),
    # === Interleaved v2: increased capacity + stability ===
    "emb_interleaved_v2": TrainConfig(
        task="mortality",
        cohort_method="embedding",
        max_events=80,
        lora=TinyLoRAConfig(r=2, u=4, n_tie=1),         # 896 params (4x capacity)
        grpo=GRPOConfig(k=8, temperature=3.0, max_gen_tokens=5),
        batch_size=16,
        num_steps=200,
        learning_rate=3e-4,                               # 3x lower than v1
        log_every=10,
        eval_every=50,
        gepa=GEPAConfig(num_iterations=20, population_size=8, train_batch_size=32, val_batch_size=128),
        interleaved_rounds=4,                              # 4 rounds x 50 steps = 200 total
        grpo_steps_per_round=50,
        gepa_iters_per_round=5,
        interleaved_suffix="interleaved_v2",
        max_grad_norm=1.0,                                 # clip gradients
        v_decay_on_prompt_change=0.5,                      # halve v vectors on instruction change
    ),
    # === Time-horizon ordinal prediction (5 buckets) ===
    "emb_time_horizon": TrainConfig(
        task="time_horizon",
        cohort_method="embedding",
        max_events=80,
        lora=TinyLoRAConfig(r=2, u=4, n_tie=1),           # 896 params
        grpo=GRPOConfig(k=8, temperature=3.0, max_gen_tokens=10),
        batch_size=16,
        num_steps=200,
        learning_rate=3e-4,
        log_every=10,
        eval_every=50,
        max_grad_norm=1.0,
    ),
    # === Mortality probability (continuous signal) ===
    # Baseline: zero-shot eval only, no training
    "emb_mortality_prob_baseline": TrainConfig(
        task="mortality_prob",
        cohort_method="embedding",
        max_events=80,
        lora=TinyLoRAConfig(r=2, u=4, n_tie=1),
        grpo=GRPOConfig(k=8, temperature=3.0, max_gen_tokens=5),
        batch_size=16,
        num_steps=0,
        learning_rate=3e-4,
        log_every=10,
        eval_every=50,
        max_grad_norm=1.0,
    ),
    # TinyLoRA-only: GRPO weight training, no GEPA
    "emb_mortality_prob": TrainConfig(
        task="mortality_prob",
        cohort_method="embedding",
        max_events=80,
        lora=TinyLoRAConfig(r=2, u=4, n_tie=1),           # 784 params
        grpo=GRPOConfig(k=8, temperature=3.0, max_gen_tokens=5),
        batch_size=16,
        num_steps=200,
        learning_rate=3e-4,
        log_every=10,
        eval_every=50,
        max_grad_norm=1.0,
    ),
    # GEPA-only: evolve probability prompt, no weight training
    "emb_mortality_prob_gepa": TrainConfig(
        task="mortality_prob",
        cohort_method="embedding",
        max_events=80,
        lora=TinyLoRAConfig(r=2, u=4, n_tie=1),
        grpo=GRPOConfig(k=8, temperature=3.0, max_gen_tokens=5),
        batch_size=16,
        num_steps=0,
        learning_rate=3e-4,
        log_every=10,
        eval_every=50,
        max_grad_norm=1.0,
        gepa=GEPAConfig(num_iterations=20, population_size=8, train_batch_size=32, val_batch_size=128),
    ),
    # Interleaved GEPA + TinyLoRA co-evolution with probability output
    "emb_mortality_prob_interleaved": TrainConfig(
        task="mortality_prob",
        cohort_method="embedding",
        max_events=80,
        lora=TinyLoRAConfig(r=2, u=4, n_tie=1),           # 784 params
        grpo=GRPOConfig(k=8, temperature=3.0, max_gen_tokens=5),
        batch_size=16,
        num_steps=200,
        learning_rate=3e-4,
        log_every=10,
        eval_every=50,
        max_grad_norm=1.0,
        gepa=GEPAConfig(num_iterations=20, population_size=8, train_batch_size=32, val_batch_size=128),
        interleaved_rounds=4,
        grpo_steps_per_round=50,
        gepa_iters_per_round=5,
        interleaved_suffix="interleaved_prob",
        v_decay_on_prompt_change=0.5,
    ),
    # Sequential GEPA-then-TinyLoRA (no v-decay)
    "emb_mortality_prob_sequential": TrainConfig(
        task="mortality_prob",
        cohort_method="embedding",
        max_events=80,
        lora=TinyLoRAConfig(r=2, u=4, n_tie=1),           # 784 params
        grpo=GRPOConfig(k=8, temperature=3.0, max_gen_tokens=5),
        batch_size=16,
        num_steps=200,                                      # GRPO steps in phase 2
        learning_rate=3e-4,
        log_every=10,
        eval_every=50,
        max_grad_norm=1.0,
        gepa=GEPAConfig(num_iterations=20, population_size=8, train_batch_size=32, val_batch_size=128),
        v_decay_on_prompt_change=1.0,   # NO v-decay (key difference)
        sequential_suffix="sequential_prob",
    ),
    # TinyLoRA-then-GEPA: train adapter first, then GEPA on adapted model
    "emb_mortality_prob_tl_then_gepa": TrainConfig(
        task="mortality_prob",
        cohort_method="embedding",
        max_events=80,
        lora=TinyLoRAConfig(r=2, u=4, n_tie=1),           # 784 params
        grpo=GRPOConfig(k=8, temperature=3.0, max_gen_tokens=5),
        batch_size=16,
        num_steps=400,                                      # TinyLoRA GRPO steps (2x to converge)
        learning_rate=3e-4,
        log_every=10,
        eval_every=50,
        max_grad_norm=1.0,
        gepa=GEPAConfig(num_iterations=20, population_size=8, train_batch_size=32, val_batch_size=128),
        sequential_suffix="tl_then_gepa_prob",
    ),
    # Co-evolution: TinyLoRA-first, GEPA reflects on adapted model, no v-decay
    "emb_mortality_prob_coevolve": TrainConfig(
        task="mortality_prob",
        cohort_method="embedding",
        max_events=80,
        lora=TinyLoRAConfig(r=2, u=4, n_tie=1),           # 784 params
        grpo=GRPOConfig(k=8, temperature=3.0, max_gen_tokens=5),
        batch_size=16,
        num_steps=200,
        learning_rate=3e-4,
        log_every=10,
        eval_every=50,
        max_grad_norm=1.0,
        gepa=GEPAConfig(num_iterations=20, population_size=8, train_batch_size=32, val_batch_size=128),
        interleaved_rounds=4,
        grpo_steps_per_round=50,
        gepa_iters_per_round=5,
        v_decay_on_prompt_change=1.0,   # NO v-decay
        sequential_suffix="coevolve_prob",
    ),
    # === Global (no-cluster) baselines for personalization comparison ===
    # Baseline: zero-shot eval only, no training
    "mortality_prob_global_baseline": TrainConfig(
        task="mortality_prob",
        cohort_method="global",
        max_events=80,
        lora=TinyLoRAConfig(r=2, u=4, n_tie=1),
        grpo=GRPOConfig(k=8, temperature=3.0, max_gen_tokens=5),
        batch_size=16,
        num_steps=0,
        learning_rate=3e-4,
        log_every=10,
        eval_every=50,
        max_grad_norm=1.0,
    ),
    # TinyLoRA-only: GRPO weight training, no GEPA
    "mortality_prob_global": TrainConfig(
        task="mortality_prob",
        cohort_method="global",
        max_events=80,
        lora=TinyLoRAConfig(r=2, u=4, n_tie=1),
        grpo=GRPOConfig(k=8, temperature=3.0, max_gen_tokens=5),
        batch_size=16,
        num_steps=200,
        learning_rate=3e-4,
        log_every=10,
        eval_every=50,
        max_grad_norm=1.0,
    ),
    # GEPA-only: evolve prompt, no weight training
    "mortality_prob_global_gepa": TrainConfig(
        task="mortality_prob",
        cohort_method="global",
        max_events=80,
        lora=TinyLoRAConfig(r=2, u=4, n_tie=1),
        grpo=GRPOConfig(k=8, temperature=3.0, max_gen_tokens=5),
        batch_size=16,
        num_steps=0,
        learning_rate=3e-4,
        log_every=10,
        eval_every=50,
        max_grad_norm=1.0,
        gepa=GEPAConfig(num_iterations=20, population_size=8, train_batch_size=32, val_batch_size=128),
    ),
    # Interleaved GEPA + TinyLoRA co-evolution
    "mortality_prob_global_interleaved": TrainConfig(
        task="mortality_prob",
        cohort_method="global",
        max_events=80,
        lora=TinyLoRAConfig(r=2, u=4, n_tie=1),
        grpo=GRPOConfig(k=8, temperature=3.0, max_gen_tokens=5),
        batch_size=16,
        num_steps=200,
        learning_rate=3e-4,
        log_every=10,
        eval_every=50,
        max_grad_norm=1.0,
        gepa=GEPAConfig(num_iterations=20, population_size=8, train_batch_size=32, val_batch_size=128),
        interleaved_rounds=4,
        grpo_steps_per_round=50,
        gepa_iters_per_round=5,
        interleaved_suffix="interleaved_prob",
        v_decay_on_prompt_change=0.5,
    ),
    # === Next-event prediction sanity check with v2 stability fixes ===
    "emb_nextevent_v2": TrainConfig(
        task="next_event",
        cohort_method="embedding",
        max_events=80,
        lora=TinyLoRAConfig(r=2, u=4, n_tie=1),         # 896 params
        grpo=GRPOConfig(k=8, temperature=3.0, max_gen_tokens=32),
        batch_size=16,
        num_steps=200,
        learning_rate=3e-4,
        log_every=10,
        eval_every=50,
        max_grad_norm=1.0,
    ),
}
