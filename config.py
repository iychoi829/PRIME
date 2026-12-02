"""Configuration for PRIME (GEPA-evolved cohort prompts + TinyLoRA cohort adapters).

Paths are read from environment variables so the code runs outside the
original cluster. See README.md for the expected data layout.
"""

import os
import sys
import importlib.util
from pathlib import Path
from dataclasses import dataclass, field

REPO_ROOT = Path(__file__).resolve().parent

# Base TinyLoRA / GRPO / GEPA configs live in the vendored upstream package.
_TINYLORA_ROOT = Path(
    os.environ.get("TINYLORA_ROOT", str(REPO_ROOT / "third_party" / "tinylora"))
)
if str(_TINYLORA_ROOT) not in sys.path:
    sys.path.append(str(_TINYLORA_ROOT))

_spec = importlib.util.spec_from_file_location(
    "tinylora_config", str(_TINYLORA_ROOT / "config.py")
)
_tinylora_config = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tinylora_config)

TinyLoRAConfig = _tinylora_config.TinyLoRAConfig
GRPOConfig = _tinylora_config.GRPOConfig
GEPAConfig = _tinylora_config.GEPAConfig

# Filtered MIMIC-IV event binaries (train.bin, val.bin, labels.csv, meta.json),
# produced by scripts/prepare_mimic_data.py.
DATA_DIR = os.environ.get("PRIME_DATA_DIR", str(REPO_ROOT / "work" / "data" / "clinical"))
# Deterministic CCSR specialty (cohort) assignments for training patients,
# produced by scripts/build_specialty_assignments.py.
SPECIALTY_PATH = os.environ.get(
    "PRIME_SPECIALTY_PATH", str(REPO_ROOT / "work" / "specialty_assignments_train.npz"))
OUTPUT_ROOT = Path(os.environ.get("PRIME_OUTPUT_ROOT", str(REPO_ROOT / "work" / "adapters")))

@dataclass
class TrajectoryConfig:
    """Trajectory-specific configuration."""
    n_predict: int = 5              # number of future events to predict
    cutoff_fraction: float = 0.7    # use 70% of history as context (eval)
    min_history: int = 10           # minimum events before cutoff
    min_future: int = 5             # minimum events after cutoff
    max_events: int = 150           # max history events in prompt (token budget)
    timing_tau: float = 30.0        # days normalization for timing reward
    reward_weights: dict = field(default_factory=lambda: {
        "event": 0.5,
        "timing": 0.3,
        "value": 0.1,
        "parse": 0.1,
    })
    eval_cutoff_fractions: list[float] | None = None  # multi-cutoff eval; None = [cutoff_fraction]
    temperature_start: float = 1.0    # high initial temp for exploration
    temperature_end: float = 0.5      # low final temp for exploitation
    constrain_type_bias: bool = True  # if True, GEPA cannot use type-distribution signals
    use_patient_chapters: bool = False   # ablation showed chapters hurt AUC (A > B)
    # proposal 1: tag history codes NEW/RECURRING/RESOLVED in the injected profile.
    # Applies to GEPA evolution, adapter training and eval so the three agree.
    tag_code_status: bool = False
    status_window_days: int = 365
    evolve_cohort_guidance: bool = True  # if False, skip _generate_seed_guidance() in GEPA
    cohort_distrib_weight: float = 0.0  # weight for cohort-distribution reward (0=disabled)
                                         # Combined: (1-w)*graded_match + w*cohort_distrib
    cohort_enrichment_weight: float = 0.0  # v13: weight for cohort enrichment bonus (0=disabled)
                                            # Rewards predicting codes enriched in this cohort vs global
    sft_lambda: float = 0.0             # v15: SFT auxiliary loss weight (0=disabled, pure GRPO)
    sft_max_tokens: int = 256            # v15: max GT tokens for SFT forward pass
    # NOTE: gepa_warmup_steps lives on TrainConfig, not TrajectoryConfig (see config.py)
    use_steep_reward: bool = False       # v11: steeper scoring (1.0/0.5/0.2/0.0) for more GRPO contrast
    # v22: multi-granularity Hit Rate reward (chapter+ccsr+clin_group+code, equal weights)
    use_hit_rate_reward: bool = False
    # v22: minimal system prompt + few-shot examples (prompt_v22)
    use_v22_prompt: bool = False
    # v23: multi-seed GEPA — minimal base instruction + 6 isolated principle
    # seeds in clinical_guidance population. See data/prompt_v23_multi.py.
    use_v23_multi_seeds: bool = False
    # v24: continuous multi-granularity F1 reward (replaces v22's binary
    # any-hit reward). Used for both GRPO training reward AND GEPA fitness.
    use_multigran_f1_reward: bool = False
    # v25: drop the few-shot examples from the prompt template (forces GEPA
    # to discover cohort-specific patterns instead of riding on the few-shot)
    use_v25_prompt: bool = False
    # v25: enable System Aware Merge (crossover) in GEPA's evolve_step
    use_gepa_merge: bool = False
    # v26: use 4 distinct instruction seeds (B/E/F/empty) instead of 6 redundant ones
    use_v26_seeds: bool = False
    # v26: use CCSR body system F1 as the single reward/fitness metric
    # (replaces multi-granularity F1 which included noisy code-3 component)
    use_ccsr_f1_reward: bool = False
    # v27 Phase 2a alternatives — pick exactly one of these (or use_ccsr_f1_reward).
    # Mutually exclusive with use_ccsr_f1_reward / use_multigran_f1_reward / use_hit_rate_reward.
    use_chapter_f1_reward: bool = False           # 25 ICD chapters — coarser, smoother gradient
    use_clinical_group_f1_reward: bool = False    # 12 AHRQ clinical groups — most actionable
    use_prefix2_f1_reward: bool = False           # ~200 2-char ICD prefixes — code-level precision
    # v10: Residual reward — adapter learns patient-specific signal complementary to GEPA
    use_residual_reward: bool = False
    residual_clip: float = 0.5           # clip residual to [-clip, +clip]
    specificity_weight: float = 0.3      # weight for patient specificity bonus
    cohort_top_k_chapters: int = 3       # top-K cohort chapters to exclude from specificity
    baseline_k: int = 4                  # K generations per patient for GEPA-only baseline
    baseline_max_patients: int = 2000    # max patients for baseline computation
    # v_hybrid: natural-language + code output format
    # ("Diagnosis of chronic ischemic heart disease (I25)" vs "Diagnosis ICD-10 I25")
    use_nl_expansion: bool = False
    # v_hybrid: drop "- Age Xy Zd:" prefix from history/GT lines (temporal order preserved)
    use_age_prefix: bool = True



@dataclass
class TrainConfig:
    """Full training configuration for trajectory prediction."""
    # Model
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    load_in_4bit: bool = True

    # Task
    task: str = "trajectory"

    # Data
    data_dir: str = DATA_DIR
    max_events: int = 150      # Max events in patient history prompt
    min_history: int = 10      # Min events before cutoff point

    # Cohort — default to embedding clusters (per-cluster adapter + prompt)
    cohort_method: str = "embedding"
    min_cohort_size: int = 500
    val_fraction: float = 0.2
    embedding_cluster_path: str = SPECIALTY_PATH
    selected_clusters: list[int] | None = None  # None = all clusters

    # Training
    batch_size: int = 8
    learning_rate: float = 5e-4
    num_steps: int = 200
    log_every: int = 10
    eval_every: int = 50
    seed: int = 42

    # GEPA warmup steps (sequential mode Phase 1). Set to 0 to skip warmup
    # entirely and run GEPA on the base model directly.
    gepa_warmup_steps: int = 50

    # TinyLoRA
    lora: TinyLoRAConfig = field(default_factory=TinyLoRAConfig)

    # GRPO
    grpo: GRPOConfig = field(default_factory=lambda: GRPOConfig(
        k=4, max_gen_tokens=250, temperature=0.7,
    ))

    # GEPA
    gepa: GEPAConfig = field(default_factory=GEPAConfig)

    # Trajectory
    trajectory: TrajectoryConfig = field(default_factory=TrajectoryConfig)

    # Interleaved co-evolution
    interleaved_rounds: int = 4
    grpo_steps_per_round: int = 50
    gepa_iters_per_round: int = 5

    # Stability
    max_grad_norm: float = 1.0
    v_decay_on_prompt_change: float = 0.5

    # Early stopping (0 = disabled)
    early_stop_patience: int = 0       # stop after N evals with no improvement
    early_stop_metric: str = "graded_match"  # metric to monitor

    # Output
    output_dir: str = str(OUTPUT_ROOT / "default")
    save_adapters: bool = True


# Preset configurations

# Presets used by PRIME:
#   clinical_v27_phase2_gepa     GEPA prompt evolution per cohort (n=3)
#   clinical_v27_phase2_gepa_n5  TinyLoRA cohort-adapter GRPO training (n=5)
#   clinical_v3_v26_gepa         evaluation preset (model/LoRA shape)
PRESETS = {
    # ──────────────────────────────────────────────────────────────────────
    # v26: Minimal seed + 4 distinct instructions + 50 iterations
    # ──────────────────────────────────────────────────────────────────────
    "clinical_v3_v26_gepa": TrainConfig(
        data_dir=DATA_DIR,
        embedding_cluster_path=SPECIALTY_PATH,
        lora=TinyLoRAConfig(r=2, u=50, n_tie=1),
        grpo=GRPOConfig(k=8, temperature=1.0, max_gen_tokens=128),
        batch_size=8,
        num_steps=0,
        gepa_warmup_steps=0,
        learning_rate=1e-4,
        eval_every=99999,
        log_every=10,
        gepa=GEPAConfig(
            num_iterations=50,            # 50 iters (v25 had 25 — more exploration with minimal seed)
            population_size=8,
            train_batch_size=256,
            val_batch_size=2048,
            early_stop_patience=15,       # more patience with minimal seed
            reflection_temperature=0.7,
            reflection_max_tokens=512,
        ),
        trajectory=TrajectoryConfig(
            n_predict=3, min_history=5, min_future=1, max_events=100,
            eval_cutoff_fractions=[0.3, 0.5, 0.7],
            reward_weights={"event": 0.9, "timing": 0.0, "value": 0.0, "parse": 0.1},
            temperature_start=1.0, temperature_end=0.7,
            cohort_distrib_weight=0.0, use_steep_reward=True,
            use_patient_chapters=True,
            use_hit_rate_reward=False,
            use_multigran_f1_reward=False,
            use_ccsr_f1_reward=True,         # v26: CCSR body system F1 (single clean metric)
            use_v22_prompt=False,
            use_v25_prompt=False,
            use_v23_multi_seeds=False,
            use_v26_seeds=True,              # 4 distinct seeds (B/E/F/empty)
            use_gepa_merge=True,             # System Aware Merge
        ),
        output_dir=str(OUTPUT_ROOT / "adapters_v3_v26"),
    ),

    # ──────────────────────────────────────────────────────────────────────
    # v27 — clinically-routed specialist adapters (Phase 2 cardiac smoke).
    # Same architecture as v26 but pointed at the new specialty assignment file.
    # cardiac specialty = emb_0 (since it's specialty index 0 in SPECIALTIES).
    # Phase 2 cells override num_iterations / num_steps / target_modules / lora_u
    # / fitness flags via CLI to ablate specific axes.
    # ──────────────────────────────────────────────────────────────────────
    "clinical_v27_phase2_gepa": TrainConfig(
        data_dir=DATA_DIR,
        embedding_cluster_path=SPECIALTY_PATH,
        lora=TinyLoRAConfig(r=2, u=50, n_tie=1),
        grpo=GRPOConfig(k=8, temperature=1.0, max_gen_tokens=128),
        batch_size=8,
        num_steps=0,
        gepa_warmup_steps=0,
        learning_rate=1e-4,
        eval_every=99999,
        log_every=10,
        gepa=GEPAConfig(
            num_iterations=15,            # Phase 2a smoke: 15 iters (override-able via CLI)
            population_size=8,
            train_batch_size=200,
            val_batch_size=200,           # tight val for fast feedback
            early_stop_patience=8,
            reflection_temperature=0.7,
            reflection_max_tokens=512,
        ),
        trajectory=TrajectoryConfig(
            n_predict=3, min_history=5, min_future=1, max_events=100,
            eval_cutoff_fractions=[0.5],   # one cutoff for fast ablation
            reward_weights={"event": 0.9, "timing": 0.0, "value": 0.0, "parse": 0.1},
            temperature_start=1.0, temperature_end=0.7,
            cohort_distrib_weight=0.0, use_steep_reward=True,
            use_patient_chapters=True,
            use_hit_rate_reward=False,
            use_multigran_f1_reward=False,
            use_ccsr_f1_reward=True,        # default — overridden via CLI for 2a variants
            use_v22_prompt=False,
            use_v25_prompt=False,
            use_v23_multi_seeds=False,
            use_v26_seeds=True,
            use_gepa_merge=True,
        ),
        output_dir=str(OUTPUT_ROOT / "adapters_v27_phase2"),
    ),

    # ──────────────────────────────────────────────────────────────────────
    # v_hybrid: v31 Cell C recipe with n=5 + natural-language hybrid output format
    # + no age prefix. Tests whether routing predictions through disease-concept
    # space (via NL descriptions alongside codes) improves Code F1 by activating
    # pretrained clinical knowledge. Uses adapters_v29_gepa_nl/ (format-patched
    # GEPA prompts for NL+code output).
    # Output format: "1. Heart failure (I50)\n2. Atrial fibrillation (I48)..."
    # ──────────────────────────────────────────────────────────────────────

    # ──────────────────────────────────────────────────────────────────────
    # v31-n5: identical to clinical_v27_phase2_gepa (v31 Cell C recipe) but with
    # n_predict=5. Tests whether training at n=5 end-to-end (vs training at n=3
    # and evaluating at n=5) preserves the +0.011 adapter contribution.
    # Uses adapters_v29_gepa_n5/ (regex-substituted GEPA instructions for n=5).
    # ──────────────────────────────────────────────────────────────────────
    "clinical_v27_phase2_gepa_n5": TrainConfig(
        data_dir=DATA_DIR,
        embedding_cluster_path=SPECIALTY_PATH,
        lora=TinyLoRAConfig(r=2, u=50, n_tie=1),
        grpo=GRPOConfig(k=8, temperature=1.0, max_gen_tokens=128),
        batch_size=8,
        num_steps=0,
        gepa_warmup_steps=0,
        learning_rate=1e-4,
        eval_every=99999,
        log_every=10,
        gepa=GEPAConfig(
            num_iterations=15,
            population_size=8,
            train_batch_size=200,
            val_batch_size=200,
            early_stop_patience=8,
            reflection_temperature=0.7,
            reflection_max_tokens=512,
        ),
        trajectory=TrajectoryConfig(
            n_predict=5, min_history=5, min_future=1, max_events=100,
            eval_cutoff_fractions=[0.5],
            reward_weights={"event": 0.9, "timing": 0.0, "value": 0.0, "parse": 0.1},
            temperature_start=1.0, temperature_end=0.7,
            cohort_distrib_weight=0.0, use_steep_reward=True,
            use_patient_chapters=True,
            use_hit_rate_reward=False,
            use_multigran_f1_reward=False,
            use_ccsr_f1_reward=True,
            use_v22_prompt=False,
            use_v25_prompt=False,
            use_v23_multi_seeds=False,
            use_v26_seeds=True,
            use_gepa_merge=True,
        ),
        output_dir=str(OUTPUT_ROOT / "adapters_v31_cellC_n5_full"),
    ),

    # ──────────────────────────────────────────────────────────────────────
    # eICU external-validation preset. Mirrors clinical_v27_phase2_gepa but
    # points at the eICU-CRD preprocessed binaries (kept_types=['dx','drug'],
    # 764-token vocab, 111K train patients). embedding_cluster_path is empty
    # because eICU specialty assignments have not been computed yet; baselines
    # that require real splits (not cluster-derived) use `--split-mode bin`.
    # ──────────────────────────────────────────────────────────────────────
}
