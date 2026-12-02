"""v25 — strip few-shot examples, force GEPA to do real work.

Diagnosis from v22b/v23/v24 smoke tests: the v22 system prompt + few-shot
examples already give Qwen most of what GEPA would otherwise discover. This
leaves GEPA's reflection-mutation loop with no headroom — Claude's mutations
get rejected because the few-shot already covers the cohort-specific patterns.

v25 fix: REMOVE the few-shot examples from the prompt template. The system
prompt is kept but the 4 hardcoded MIMIC examples are gone. Now Qwen only
sees the system orientation + per-patient profile + history. The cohort-
specific patterns (chapter consistency, recurrence, status codes,
complication cascades) MUST live in the GEPA-evolved clinical_guidance, or
the model fails.

This shifts the experiment from "does GEPA add something on top of strong
few-shot" to "does GEPA discover the few-shot equivalent through reflection."
The first is hard. The second is GEPA's actual job per the GEPA paper.

Reuses (does NOT replace):
- v22 system prompt (SYSTEM_PROMPT_V25 = SYSTEM_PROMPT_V22)
- v22 GEPA seed guidance (GEPA_SEED_GUIDANCE_V25 = GEPA_SEED_GUIDANCE_V22)
- Multi-granularity F1 reward (v24's contribution)
- Multi-granularity Hit Rate reward (v22b's contribution, alternative)
- TinyLoRA r=2 architecture
- System Aware Merge (v25's other contribution — see gepa_trajectory.py)
"""

# Re-export the v22 system prompt — we don't change the system orientation
from data.prompt_v22 import (
    SYSTEM_PROMPT_V22 as SYSTEM_PROMPT_V25,
    GEPA_SEED_GUIDANCE_V22 as GEPA_SEED_GUIDANCE_V25,
)


# THE KEY CHANGE: empty few-shot examples
FEW_SHOT_EXAMPLES_V25 = ""


__all__ = [
    "SYSTEM_PROMPT_V25",
    "FEW_SHOT_EXAMPLES_V25",
    "GEPA_SEED_GUIDANCE_V25",
]
