"""v22_1shot — same as v22 but with a single few-shot example.

Used to test whether a minimal (1-shot) demonstration is sufficient, or whether
few-shot effects saturate quickly. Baseline comparison to v22 (4-shot) and
v25 (0-shot).
"""

from data.prompt_v22 import SYSTEM_PROMPT_V22

SYSTEM_PROMPT_V22_1SHOT = SYSTEM_PROMPT_V22


FEW_SHOT_EXAMPLES_V22_1SHOT = ""  # few-shot examples removed from the public release (not used by PRIME)
