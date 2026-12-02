"""GEPA prompt evolution adapted for trajectory prediction.

Evolves instruction prompts that guide Qwen to generate better patient trajectory
predictions, using trajectory-specific seeds, reflection templates, and evaluation.
"""

import os
import re
import json
import time
import uuid
import numpy as np
import torch
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from config import GEPAConfig, TrajectoryConfig
from data.prepare_trajectory import (
    MIMICTextDataset,
    ParsedEvent,
    ICD10_CHAPTERS,
    build_trajectory_prompt,
    parse_trajectory_output,
    parse_event_label,
    choose_cutoff,
    format_ground_truth_as_text,
    age_days_to_str,
    extract_patient_chapters,
)
from rewards import compute_trajectory_reward_detailed
from distrib_schema import StandardEvent, PatientPrediction, get_icd_chapter
from data.drug_classes import get_drug_class
from trajectory_metrics import compute_patient_set_metrics


# Trajectory-specific seed prompts — updated based on prompt ablation results.
# Ablation showed patient-specificity framing + ICD version matching were the
# main levers (variant A: 0.665 macro AUC). Extra context (chapters, cohort
# guidance) hurt macro AUC by 3-4 points.
# All seeds share: patient-specificity framing, ICD version matching rule.
# Seed D leverages cohort-level clinical guidance (via CLINICAL GUIDANCE section).
# NOTE: Seeds contain ONLY clinical strategy. The fixed FORMAT_BLOCK is
# appended at evaluation time so the reflection model cannot corrupt it.
SEED_PROMPTS_TRAJECTORY = [
    # A: Direct patient-specific — mirrors the ablation-winning instruction_auc_a.txt
    (
        "You are a clinical trajectory predictor. "
        "Given one patient's medical history and clinical profile, predict their next {n_predict} ICD-10 diagnoses. "
        "The PATIENT DIAGNOSIS PROFILE already summarizes their condition distribution and recurring codes. "
        "Use clinical reasoning to predict what comes next — focus on disease progression "
        "and complication patterns rather than repeating what the profile shows. "
        "Output only ICD-10 codes (letter prefix + 2 digits, e.g. I25, E11, Z79)."
    ),
    # B: Disease progression — reason about what comes next clinically
    (
        "You are a clinical trajectory predictor. "
        "Given one patient's medical history and clinical profile, predict their next {n_predict} ICD-10 diagnoses "
        "by reasoning about disease progression. The profile shows the patient's dominant conditions. "
        "Focus on what FOLLOWS these conditions: acute conditions lead to monitoring "
        "and follow-up diagnoses; chronic conditions progress to complications over time."
    ),
    # C: Comorbidity patterns — conditions that co-occur or cascade
    (
        "You are a clinical trajectory predictor. "
        "Given one patient's medical history and clinical profile, predict their next {n_predict} ICD-10 diagnoses. "
        "The profile shows the patient's existing conditions. Use the CLINICAL GUIDANCE below "
        "to identify comorbidity patterns: conditions that frequently co-occur or develop "
        "as complications of this patient's existing diagnoses."
    ),
    # D: Cohort-informed — uses clinical guidance for reasoning strategies
    (
        "You are a clinical trajectory predictor. "
        "Given one patient's medical history and clinical profile, predict their next {n_predict} ICD-10 diagnoses. "
        "The profile shows what conditions the patient HAS. "
        "Use the CLINICAL GUIDANCE section for reasoning about what comes NEXT — "
        "disease progression rules, complication patterns, and cross-chapter associations."
    ),
    # E: Recurring-code strategy
    (
        "You are a clinical trajectory predictor. "
        "Given one patient's medical history and clinical profile, predict their next {n_predict} ICD-10 diagnoses. "
        "The profile shows recurring codes — these are very likely to appear again. "
        "Use the CLINICAL GUIDANCE below for additional reasoning about disease progression "
        "beyond simple recurrence."
    ),
    # F: Drug-signal strategy
    (
        "You are a clinical trajectory predictor. "
        "Given one patient's medical history and clinical profile, predict their next {n_predict} ICD-10 diagnoses. "
        "The profile shows the patient's dominant conditions. Use the CLINICAL GUIDANCE below "
        "for reasoning about drug-disease associations and complication cascades."
    ),
]

SEED_LABELS = ["Direct", "Disease progression", "Comorbidity", "Cohort-informed",
               "Recurring-code", "Drug-signal"]

# Fixed format block — appended at evaluation time, NEVER included in evolved strategy.
# This ensures the reflection model cannot corrupt the output format.
FORMAT_BLOCK = (
    "\n\nOUTPUT FORMAT (mandatory — follow exactly):\n"
    "Each event on its own line:\n"
    "- Age Xy Zd: EventType Details\n\n"
    "EventType is one of:\n"
    "  Diagnosis ICD-10 <code>, Drug <name>, Procedure <code>\n\n"
    "Example:\n"
    "- Age 65y 120d: Diagnosis ICD-10 I25\n"
    "- Age 65y 125d: Drug Metoprolol"
)

FORMAT_BLOCK_DX_ONLY = (
    "\n\nOUTPUT FORMAT (mandatory — follow exactly):\n"
    "Each diagnosis on its own line:\n"
    "- Age Xy Zd: Diagnosis ICD-10 <code>\n\n"
    "Output ONLY diagnoses. Do NOT output drugs, procedures, labs, or vitals.\n\n"
    "Example:\n"
    "- Age 65y 120d: Diagnosis ICD-10 I25\n"
    "- Age 65y 135d: Diagnosis ICD-10 E11\n"
    "- Age 66y 10d: Diagnosis ICD-10 N18"
)


_REFLECTION_TEMPLATE_BASE = """\
You are improving clinical guidance for a diagnosis prediction model.

The model sees a patient's medical history and predicts their next 3 ICD diagnosis codes.

IMPORTANT: The model ALREADY receives a per-patient clinical profile showing their dominant condition chapters, recurring diagnosis codes, and recent diagnoses. Do NOT describe patient characteristics in your guidance — the profile handles that. Instead, focus on clinical REASONING strategies: disease progression rules, complication cascades, cross-chapter associations, and temporal patterns.

## CRITICAL RULES (MUST FOLLOW)
1. Do NOT include parenthetical descriptions of ICD codes like "I25 (CAD)" or "(electrolyte disorders)". Just use the code: "I25".
2. Do NOT invent meanings for ICD codes you are uncertain about — only mention codes that appear in the failing cases below.
3. Focus on REASONING patterns (what tends to follow what), not on describing what each code means.

## Current guidance
{current_guidance}

## Failing cases
Here are patients where the model predicted wrong. Study the history, prediction, and correct answer.

{failing_traces}

## Example of good guidance output
Here is an example of the format and specificity expected:

<guidance>
When E11 appears with recurring renal codes, predict N18 progression rather than repeating E11. I-chapter patients on anticoagulants often develop I48 as a complication — predict the complication, not the known condition. If the patient's recent trajectory shifts chapters (e.g., from I to N), predict codes from the NEW chapter reflecting disease progression.
</guidance>

## Your task
Look at the failing cases above. Write clinical reasoning rules that address the specific errors. Focus on WHAT COMES NEXT, not on describing what the patient already has. Use only ICD codes that appear in the failing cases. Do NOT add parenthetical descriptions.

<guidance>
"""

_REFLECTION_TEMPLATE_IFTHEN = """\
You are writing IF-THEN rules for a diagnosis prediction model.
The model sees one patient's history and predicts the next {n_predict} ICD-10 diagnosis codes.

The patient profile tags every code in the history by its status:
  RECURRING - seen recently, likely to be carried forward
  RESOLVED  - present historically but dormant for over a year
  NEW       - a code the patient has never had

CALIBRATION PROBLEM YOU ARE FIXING: the model currently spends almost all of its
prediction slots on RECURRING codes, but the majority of true next codes are NEW.
Rules that only restate recurring codes are worthless. Prefer rules whose THEN
clause predicts a code the patient does NOT already have.

## GRAMMAR (every rule must match exactly)
IF <condition referring to the history or to code status> THEN predict <1-3 ICD-10 codes>

Hard constraints:
1. One rule per line, each starting with "IF" and containing " THEN predict ".
2. The THEN clause lists only bare 3-character ICD-10 codes, comma separated.
   Valid: "THEN predict N18, N17".  Invalid: "THEN predict kidney failure".
3. No parenthetical glosses anywhere. Write "I25", never "I25 (CAD)".
4. Only use codes that appear in the failing cases below.
5. A code the IF clause says the patient HAS must not appear in the THEN clause —
   that rule would only re-emit what is already there. Predicting a code the IF
   clause says is ABSENT is encouraged: "IF RECURRING I10 and no RECURRING I25
   THEN predict I25" is exactly the right shape.
6. Never write "a NEW <code>" as a condition. Whether a code is new is the thing
   being predicted, so such a rule cannot be applied at inference time.
7. Write {n_rules} rules. Do not write prose before or after them.

## Current rules
{current_rules}

## Failing cases
{failing_traces}

## Example of the required form
<rules>
IF the patient has RECURRING E11 and a RESOLVED N-chapter code THEN predict N18
IF the recent trajectory adds an I-chapter code to RECURRING J44 THEN predict I50, J96
IF the patient has RECURRING I10 and no RECURRING E78 THEN predict E78
</rules>

Write {n_rules} rules that would fix the failures above.
<rules>
"""

# Canonical 3-character ICD-10 form: letter, digit, digit-or-letter.
_ICD3_RE = re.compile(r"^[A-Z][0-9][0-9A-Z]$")
_IFTHEN_RE = re.compile(r"^\s*IF\s+(?P<ante>.+?)\s+THEN\s+predict\s+(?P<cons>.+?)\s*$", re.IGNORECASE)


# Negation cues that flip an antecedent clause to "the patient does NOT have this".
_NEG_CUES = ("no ", "not ", "without ", "lacks ", "lacking ", "absent ", "never ",
             "no prior", "does not", "doesn't", "missing ")


def _antecedent_positive_codes(ante: str) -> tuple[set, bool]:
    """Codes the antecedent asserts the patient HAS, and whether it leaks a label.

    The antecedent is split into clauses; a clause carrying a negation cue asserts
    absence, so its codes are NOT positive.  This distinction matters: a rule like
    "IF RECURRING I10 and no RECURRING I25 THEN predict I25" is exactly the
    new-code behaviour we want, while "IF RECURRING I10 and a RESOLVED K59 THEN
    predict I10" is circular — it re-emits a code it just asserted is present.

    Second return value flags label leakage: a clause that positively asserts a
    code is NEW is unusable at inference, because "this code is new for the
    patient" is the very thing being predicted.
    """
    positives, leaks = set(), False
    for clause in re.split(r"\s+and\s+|\s+but\s+|[,;]", ante, flags=re.IGNORECASE):
        c = clause.strip()
        if not c:
            continue
        low = " " + c.lower() + " "
        negated = any(cue in low for cue in _NEG_CUES)
        codes = {t.upper() for t in re.findall(r"\b[A-Za-z][0-9][0-9A-Za-z]\b", c)
                 if _ICD3_RE.match(t.upper())}
        if negated:
            continue
        positives |= codes
        if codes and re.search(r"\bnew\b", c, re.IGNORECASE):
            leaks = True
    return positives, leaks


def parse_ifthen_rules(text: str, max_rules: int = 8, max_codes: int = 3) -> list[str]:
    """Extract and validate IF-THEN rules from a reflection response.

    A rule survives only if it matches the grammar, its THEN clause is 1..max_codes
    bare valid ICD-10 3-char codes, and its IF clause has at least three words.
    Returns canonicalised, de-duplicated rule strings (possibly empty).
    """
    body = text
    m = re.search(r"<rules>\s*(.*?)\s*(?:</rules>|$)", text, re.DOTALL | re.IGNORECASE)
    if m:
        body = m.group(1)
    out, seen = [], set()
    for raw in body.splitlines():
        line = raw.strip().lstrip("-*0123456789. ").strip()
        if not line:
            continue
        m2 = _IFTHEN_RE.match(line)
        if not m2:
            continue
        ante = m2.group("ante").strip().rstrip(",;.")
        cons_raw = m2.group("cons").strip().rstrip(".")
        if "(" in ante or "(" in cons_raw:      # constraint 3: no glosses
            continue
        if len(ante.split()) < 3:
            continue
        codes, ok = [], True
        for tok in re.split(r"[,/]| and ", cons_raw):
            tok = tok.strip().upper()
            if not tok:
                continue
            if not _ICD3_RE.match(tok):
                ok = False
                break
            if tok not in codes:
                codes.append(tok)
        if not ok or not codes or len(codes) > max_codes:
            continue
        # constraint 5: no circular rules, no label leakage. A consequent code that
        # the antecedent already asserts is PRESENT makes the rule a no-op; an
        # antecedent that asserts a code is NEW is asking for the answer.
        pos, leaks = _antecedent_positive_codes(ante)
        if leaks or (pos & set(codes)):
            continue
        rule = f"IF {ante} THEN predict " + ", ".join(codes)
        key = (ante.lower(), tuple(codes))
        if key in seen:
            continue
        seen.add(key)
        out.append(rule)
        if len(out) >= max_rules:
            break
    return out


_REFLECTION_TEMPLATE_CONDITIONAL = """\
You are analyzing errors from a diagnosis prediction model to write one conditional rule.

NOTE: The model already has a patient profile showing dominant conditions and recurring codes. Your rule should focus on disease PROGRESSION or COMPLICATIONS, not on identifying what the patient already has.

CRITICAL RULES:
1. Do NOT include parenthetical descriptions of ICD codes like "(diabetes)" or "(electrolyte disorders)"
2. Only mention ICD codes that appear in the failing case below
3. Do NOT invent code meanings — focus on progression patterns

## Current rules
{current_rules}

## Failing case
{failing_trace}

Write ONE conditional rule about what comes NEXT for this patient.
Format: IF [pattern in history] THEN [likely next diagnosis code(s)]

Examples:
- IF patient has I25 progressing and is on anticoagulants THEN predict I48 as complication
- IF patient has E11 with declining renal function THEN predict N18 stage progression
- IF patient's recent trajectory shifts from I-chapter to N-chapter THEN predict N-chapter continuation

<rule>
IF [specific progression pattern from this patient's history] THEN [what comes next]
</rule>
"""

_REFLECTION_TEMPLATE_DATA_GROUNDED = """\
You are improving clinical guidance for a diagnosis prediction model.

IMPORTANT: The model already receives a per-patient profile with dominant conditions, recurring codes, and recent diagnoses. Do NOT describe patient characteristics. Focus on clinical reasoning: progression rules, complication patterns, cross-chapter associations.

## Current guidance
{current_guidance}

## Clinical facts from training data (TRUE statistics, not estimates)
{code_associations}

## Failing cases
{failing_traces}

## Example of good guidance
<guidance>
E11 with concurrent I-chapter codes progresses to N18 in 40% of cases within 2 years. When a patient's trajectory shifts from one chapter to another, predict continuation in the NEW chapter. Drug changes (e.g., adding insulin) signal disease progression — predict complications, not the base condition.
</guidance>

## Your task
Using the clinical facts above and the failing cases, write reasoning rules about disease PROGRESSION and COMPLICATIONS. Reference the ACTUAL statistics.

<guidance>
"""

_REFLECTION_TEMPLATE_STRATEGY = """\
You are improving the reasoning strategy for a diagnosis prediction model.

The model sees a patient's medical history and predicts their next 3 ICD diagnosis codes.

IMPORTANT: The model already receives a per-patient profile with dominant condition chapters, recurring codes, and recent diagnoses. The profile covers WHAT the patient has. Your strategy should focus on HOW to reason about what comes NEXT — progression logic, complication cascades, temporal patterns.

## CRITICAL RULES (MUST FOLLOW)
1. Do NOT include parenthetical descriptions of ICD codes like "I25 (CAD)" or "(electrolyte disorders)". Just use the code: "I25".
2. Do NOT invent meanings for ICD codes you are uncertain about — only mention codes that appear in the failing cases below.
3. Focus on REASONING patterns and progression logic, not on describing what each code means.

## Current strategy
{current_guidance}

## Failing cases
Study these errors. Focus on what the model SHOULD HAVE DONE with the history it had.

{failing_traces}

## Example of good strategy output
<guidance>
Look beyond the profile's recurring codes — predict COMPLICATIONS of those codes, not the codes themselves. When a patient's recent trajectory shows a chapter shift (e.g., I→N), predict continuation in the new chapter. Drug changes signal disease progression: adding insulin after metformin means predict diabetic complications, not the same E11 again.
</guidance>

## Your task
What reasoning strategy would help the model avoid these errors? Focus on disease PROGRESSION logic — how to predict what comes NEXT from what the patient already has. Use only ICD codes that appear in the failing cases. Do NOT add parenthetical descriptions.

<guidance>
"""

_REFLECTION_TEMPLATE_BROAD = """\
You are improving the reasoning approach for a diagnosis prediction model.

The model sees a patient's medical history and predicts their next 3 ICD diagnosis codes. The model has broad clinical knowledge across thousands of ICD codes, and the patient profile already lists the dominant chapters, recurring codes, and recent diagnoses. Your job is to give the model a high-level REASONING APPROACH that helps it use its own knowledge well.

## CRITICAL RULES (READ CAREFULLY)
1. **Do NOT list specific ICD codes in your guidance.** No "predict N18", no "watch for I48", no "consider E11.9". Naming specific codes restricts the model's prediction distribution to a tiny subset and HURTS performance — the ground truth is diverse and unpredictable at the code level.
2. **Do NOT include parenthetical descriptions** like "(diabetes)" or "(CAD)".
3. **Do NOT enumerate code lists** even by chapter (e.g., "predict from N17, N18, N19"). Refer to body systems and clinical concepts in plain language instead.
4. Focus on HOW to reason — what to attend to in the history, how to weigh recency, when to predict progression vs. recurrence vs. complications — NOT on WHICH codes to output.
5. Trust the model's medical knowledge. Your guidance is a thinking framework, not a code dictionary.

## Current approach
{current_guidance}

## Failing cases (study them to understand the model's blind spots)
{failing_traces}

## Examples of GOOD broad guidance
<guidance>
Reason about disease trajectories rather than repeating recent diagnoses. When recent events suggest organ-system decline, anticipate the natural complications of the dominant chronic conditions across affected body systems. If the patient's recent history shows a shift toward a new body system, give weight to continuing diagnoses in that new system rather than reverting to the older recurring conditions. Use the medication and procedure context to infer disease severity, and predict diagnoses that match that severity level.
</guidance>

<guidance>
Treat the patient profile as context about WHO the patient is, not WHAT to predict. Imagine this patient walking into a clinic visit — what are the most clinically plausible new findings or complications a physician would document? Balance three competing tendencies: (a) chronic conditions tend to recur in documentation, (b) acute episodes often cascade into related complications across organ systems, and (c) when a body system is newly involved, it tends to dominate the next visits. Weigh which of these three is most likely given the recency and density of the relevant history.
</guidance>

## Examples of BAD guidance (do NOT do this)
<bad>
Predict N18 when E11 is recurring. Watch for I48 in I-chapter patients on anticoagulants.
</bad>
(This is bad because it lists specific codes and narrows the prediction distribution.)

<bad>
For diabetes patients, predict from {{E11.9, E11.65, N18.3, H35.0}}.
</bad>
(This is bad because it enumerates a small candidate set instead of letting the model reason over its full knowledge.)

## Your task
Write a high-level reasoning approach (3–6 sentences) that helps the model use its own clinical knowledge across the FULL space of ICD codes. NO specific codes. NO code lists. Body systems and clinical concepts only.

<guidance>
"""

_CONSTRAINT_CONSTRAINED = """\
RULES: Do NOT mention ground truth, scoring, or output format. Focus on clinical patterns only."""

_CONSTRAINT_UNCONSTRAINED = """\
RULES: Do NOT mention ground truth, scoring, or output format."""


@dataclass
class TrajectoryPromptCandidate:
    """A single prompt candidate in the GEPA trajectory population.

    The instruction is the fixed task description (never modified by GEPA).
    The clinical_guidance is the GEPA-evolved section inserted between the
    instruction/format block and the patient history.  This separation
    prevents GEPA mutations from corrupting the output format.
    """
    instruction: str
    generation: int
    clinical_guidance: str = ""  # GEPA evolves this, not the instruction
    parent_id: Optional[str] = None
    candidate_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    val_metrics: dict = field(default_factory=dict)
    per_patient_rewards: dict = field(default_factory=dict)
    mutation_log: str = ""


class TrajectoryGEPAOptimizer:
    """GEPA prompt evolution optimizer for trajectory prediction."""

    def __init__(
        self,
        model,
        tokenizer,
        dataset: MIMICTextDataset,
        train_patients: list[int],
        val_patients: list[int],
        config: GEPAConfig,
        traj_config: TrajectoryConfig,
        cohort_name: str = "Unknown",
        device: str = "cuda",
        max_gen_tokens: int = 250,
        input_event_types: set[str] | None = None,
        event_types: set[str] | None = None,
        reflection_model=None,
        use_api_reflection: bool = False,
        use_patient_chapters: bool | None = None,
        gepa_variant: str = "focused",
        profile_builder=None,
    ):
        self.gepa_variant = gepa_variant
        # v14: custom profile builder replaces extract_patient_chapters
        # when set. Signature: (patient_data, labels, cutoff_idx) -> str
        self.profile_builder = profile_builder
        self._prompt_dumped = False
        # Resolve from traj_config if not explicitly passed
        if use_patient_chapters is not None:
            self.use_patient_chapters = use_patient_chapters
        else:
            self.use_patient_chapters = getattr(traj_config, 'use_patient_chapters', True)
        self.model = model  # for candidate evaluation (with adapter)
        self.reflection_model = reflection_model or model  # for mutation (base model preferred)
        self.use_api_reflection = use_api_reflection
        self._api_client = None
        if use_api_reflection:
            self._init_api_client()
        self.tokenizer = tokenizer
        self.dataset = dataset
        self.train_patients = train_patients
        self.val_patients = val_patients
        self.config = config
        self.traj_config = traj_config
        self.cohort_name = cohort_name
        self.device = device
        self.max_gen_tokens = max_gen_tokens
        self.input_event_types = input_event_types
        self.event_types = event_types  # filter ground truth to these types
        # Use diagnosis-only format block when only predicting diagnoses
        dx_only = event_types and event_types == {"diagnosis"}
        self._format_block = FORMAT_BLOCK_DX_ONLY if dx_only else FORMAT_BLOCK

        self.population: list[TrajectoryPromptCandidate] = []
        self.rng = np.random.default_rng(config.seed)

        self._has_chat_template = (
            hasattr(tokenizer, "chat_template") and tokenizer.chat_template is not None
        )

        # v22 / v25 / v26: system prompt + (optional) few-shot examples inlined into user prompt
        self._v22_prefix = None
        if getattr(self.traj_config, 'use_v26_seeds', False):
            from data.prompt_v26 import SYSTEM_PROMPT_V26
            self._v22_prefix = SYSTEM_PROMPT_V26.strip()  # system prompt only, no few-shot
        elif getattr(self.traj_config, 'use_v25_prompt', False):
            from data.prompt_v25 import SYSTEM_PROMPT_V25, FEW_SHOT_EXAMPLES_V25
            prefix = SYSTEM_PROMPT_V25.strip()
            if FEW_SHOT_EXAMPLES_V25.strip():
                prefix += "\n\n" + FEW_SHOT_EXAMPLES_V25.strip()
            self._v22_prefix = prefix
        elif getattr(self.traj_config, 'use_v22_prompt', False):
            from data.prompt_v22 import SYSTEM_PROMPT_V22, FEW_SHOT_EXAMPLES_V22
            self._v22_prefix = SYSTEM_PROMPT_V22.strip() + "\n\n" + FEW_SHOT_EXAMPLES_V22.strip()

        # Compute cohort vocabulary for vocabulary-enriched seeds
        self.cohort_vocab = self._compute_cohort_vocabulary(train_patients)
        self._vocab_section = self._format_vocab_section(self.cohort_vocab)
        self._cohort_profile = self._compute_cohort_profile(train_patients)

    def _init_api_client(self):
        """Initialize API client for reflection.

        Prefers Databricks-hosted Claude (OpenAI-compatible API) if
        DATABRICKS_TOKEN is set, otherwise falls back to direct Anthropic.
        """
        # Try Databricks Claude first (preferred)
        databricks_token = os.environ.get("DATABRICKS_TOKEN", "")
        if databricks_token:
            try:
                from openai import OpenAI
                base_url = os.environ.get("DATABRICKS_BASE_URL", "")
                if not base_url:
                    raise RuntimeError(
                        "DATABRICKS_BASE_URL is not set. Point it at an OpenAI-compatible "
                        "serving endpoint that your data use agreement permits."
                    )
                self._api_client = OpenAI(api_key=databricks_token, base_url=base_url)
                self._api_model = os.environ.get("DATABRICKS_MODEL", "databricks-claude-opus-4-6")
                self._api_type = "openai"
                print(f"  [GEPA] API reflection enabled (Databricks Claude: {self._api_model})")
                return
            except ImportError:
                print("  [GEPA] WARNING: openai package not installed, trying Anthropic SDK")

        # No direct-API fallback: reflection prompts contain patient histories, so
        # they may only be sent to an endpoint covered by your data use agreement
        # (the paper used a privately hosted Claude Opus 4.6 endpoint).
        print("  [GEPA] WARNING: DATABRICKS_TOKEN not set; falling back to local reflection")
        self.use_api_reflection = False

    def _api_reflect(self, reflection_prompt: str, temperature: float = 0.7) -> str:
        """Use API for reflection instead of local model."""
        try:
            if self._api_type == "openai":
                # Databricks Claude (OpenAI-compatible)
                response = self._api_client.chat.completions.create(
                    model=self._api_model,
                    max_tokens=512,
                    temperature=temperature,
                    messages=[{"role": "user", "content": reflection_prompt}],
                )
                return response.choices[0].message.content.strip()
            else:
                # Direct Anthropic
                response = self._api_client.messages.create(
                    model=self._api_model,
                    max_tokens=512,
                    temperature=temperature,
                    messages=[{"role": "user", "content": reflection_prompt}],
                )
                return response.content[0].text.strip()
        except Exception as e:
            print(f"    [GEPA] API reflection failed ({e}), falling back to local")
            return None

    def _debug_dump_prompt(self, formatted: str):
        """Print the first fully-built prompt of the run, once.

        The profile block (legacy chapter summary vs. the status-tagged block from
        --tag-code-status) is assembled deep inside build_trajectory_prompt, so the
        only way to confirm which one GEPA is actually conditioning on is to look at
        a prompt it really evaluated. One dump per optimizer instance; no cost after.
        """
        if self._prompt_dumped:
            return
        self._prompt_dumped = True
        print("\n===== GEPA prompt dump (first evaluated candidate) =====", flush=True)
        print(formatted, flush=True)
        print("===== end GEPA prompt dump =====\n", flush=True)

    def _format_prompt(self, prompt: str) -> str:
        if self._has_chat_template:
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True,
            )
        return prompt

    def _sample_patients(self, pool: list[int], n: int) -> list[int]:
        """Sample n patients from pool."""
        n = min(n, len(pool))
        return self.rng.choice(pool, size=n, replace=len(pool) < n).tolist()

    def _compute_cohort_vocabulary(self, patient_indices: list[int], top_k: int = 30) -> dict[str, list[str]]:
        """Compute the most common event codes per type from training patients."""
        from collections import Counter
        type_counters = {"diagnosis": Counter(), "procedure": Counter(), "drug": Counter()}
        for pidx in patient_indices:
            pdata = self.dataset.get_patient_data(int(pidx))
            for row in pdata:
                token_id = int(row[2])
                if token_id < 0 or token_id >= len(self.dataset.labels):
                    continue
                label = self.dataset.labels[token_id]
                parsed = parse_event_label(label)
                etype = parsed.get("type")
                if etype in type_counters:
                    code = parsed.get("code", parsed.get("name", ""))
                    if code:
                        type_counters[etype][code] += 1
        return {etype: [code for code, _ in counter.most_common(top_k)]
                for etype, counter in type_counters.items() if counter}

    def _compute_cohort_profile(self, patient_indices: list[int]) -> str:
        """Compute descriptive clinical profile from training patients only (no leakage).

        Returns a readable string with age distribution, ICD chapter distribution,
        top diagnoses, top drugs, and event type distribution.
        """
        from collections import Counter

        ages_years = []
        type_counter = Counter()
        dx_counter = Counter()
        drug_counter = Counter()
        icd_chapter_counter = Counter()
        total_events = 0

        for pidx in patient_indices:
            pdata = self.dataset.get_patient_data(int(pidx))
            for row in pdata:
                age_days = int(row[1])
                token_id = int(row[2])
                if token_id < 0 or token_id >= len(self.dataset.labels):
                    continue
                label = self.dataset.labels[token_id]
                parsed = parse_event_label(label)
                etype = parsed.get("type")
                if not etype or etype == "special":
                    continue
                total_events += 1
                type_counter[etype] += 1

                # Collect age from row data (column 1 = age_days)
                if age_days > 0:
                    ages_years.append(age_days / 365.25)

                if etype == "diagnosis":
                    code = parsed.get("code", "")
                    if code:
                        dx_counter[code] += 1
                        ch = get_icd_chapter(code)
                        if ch:
                            icd_chapter_counter[ch] += 1
                elif etype == "drug":
                    name = parsed.get("name", parsed.get("code", ""))
                    if name:
                        drug_counter[name] += 1

        lines = []

        # Age distribution
        if ages_years:
            arr = np.array(ages_years)
            lines.append(
                f"Age distribution: mean {arr.mean():.1f} years (std {arr.std():.1f}), "
                f"range {arr.min():.0f}–{arr.max():.0f} years."
            )

        # Event type distribution
        if total_events > 0:
            type_parts = []
            for etype in sorted(type_counter, key=type_counter.get, reverse=True):
                pct = type_counter[etype] / total_events * 100
                type_parts.append(f"{etype} {pct:.0f}%")
            lines.append(f"Event type distribution: {', '.join(type_parts)}.")

        # ICD chapter distribution (top chapters)
        total_dx = sum(icd_chapter_counter.values()) or 1
        if icd_chapter_counter:
            ch_parts = []
            for ch, cnt in icd_chapter_counter.most_common(5):
                desc = ICD10_CHAPTERS.get(ch, "Other")
                pct = cnt / total_dx * 100
                ch_parts.append(f"chapter {ch} ({desc}) {pct:.0f}%")
            lines.append(f"Top ICD-10 chapters: {', '.join(ch_parts)}.")

        # Top 5 diagnoses
        if dx_counter:
            top_dx = [f"{code} ({cnt})" for code, cnt in dx_counter.most_common(5)]
            lines.append(f"Top diagnoses: {', '.join(top_dx)}.")

        # Top 5 drugs
        if drug_counter:
            top_drugs = [f"{name} ({cnt})" for name, cnt in drug_counter.most_common(5)]
            lines.append(f"Top drugs: {', '.join(top_drugs)}.")

        return "\n".join(lines) if lines else "(no profile data available)"

    def _generate_seed_guidance(self) -> str:
        """Generate deterministic clinical guidance text from the cohort profile.

        Produces a concise summary at the CHAPTER/CATEGORY level (not specific codes)
        to provide informative but non-deterministic cohort context.

        Good: "This patient cohort tends toward cardiovascular and metabolic conditions"
        Bad:  "Top diagnoses: 401, 272, 305" (too specific, biases output)
        """
        # ifthen (proposal 2): empty rule set, GEPA accumulates validated rules
        if self.gepa_variant == "ifthen":
            from data.prompt_ifthen import GEPA_SEED_GUIDANCE_IFTHEN
            return GEPA_SEED_GUIDANCE_IFTHEN
        # v26: minimal one-line seed
        if getattr(self.traj_config, 'use_v26_seeds', False):
            from data.prompt_v26 import GEPA_SEED_GUIDANCE_V26
            return GEPA_SEED_GUIDANCE_V26
        # v22 / v25: chapter-consistency seed (replaces auto-generated cohort summary)
        if getattr(self.traj_config, 'use_v25_prompt', False):
            from data.prompt_v25 import GEPA_SEED_GUIDANCE_V25
            cid = getattr(self, 'cohort_name', '?')
            return GEPA_SEED_GUIDANCE_V25.format(cohort_id=cid)
        if getattr(self.traj_config, 'use_v22_prompt', False):
            from data.prompt_v22 import GEPA_SEED_GUIDANCE_V22
            cid = getattr(self, 'cohort_name', '?')
            return GEPA_SEED_GUIDANCE_V22.format(cohort_id=cid)

        from collections import Counter

        # Re-derive chapter and drug class stats from training patients
        icd_chapter_counter = Counter()
        drug_class_counter = Counter()
        total_dx = 0

        for pidx in self.train_patients:
            pdata = self.dataset.get_patient_data(int(pidx))
            for row in pdata:
                token_id = int(row[2])
                if token_id < 0 or token_id >= len(self.dataset.labels):
                    continue
                label = self.dataset.labels[token_id]
                parsed = parse_event_label(label)
                etype = parsed.get("type")
                if etype == "diagnosis":
                    code = parsed.get("code", "")
                    if code:
                        total_dx += 1
                        ch = get_icd_chapter(code)
                        if ch:
                            icd_chapter_counter[ch] += 1
                elif etype == "drug":
                    name = parsed.get("name", parsed.get("code", ""))
                    if name:
                        dc = get_drug_class(name)
                        if dc:
                            drug_class_counter[dc] += 1

        if not icd_chapter_counter:
            return ""

        # Build chapter-level guidance (no specific codes)
        parts = []

        # Top ICD chapters described by name only
        ch_descs = []
        for ch, cnt in icd_chapter_counter.most_common(3):
            desc = ICD10_CHAPTERS.get(ch, "Other")
            pct = cnt / total_dx * 100 if total_dx > 0 else 0
            ch_descs.append(f"{desc.lower()} ({pct:.0f}%)")
        if ch_descs:
            parts.append(f"This cohort has high prevalence of {', '.join(ch_descs)} conditions.")

        # Top drug classes (not specific drug names)
        if drug_class_counter:
            top_classes = [cls for cls, _ in drug_class_counter.most_common(3)]
            parts.append(f"Common medication classes: {', '.join(top_classes)}.")

        parts.append("Consider typical comorbidity patterns within these categories when predicting.")

        return " ".join(parts)

    def _compute_code_associations(self) -> str:
        """Mine training patients for dx-dx co-occurrence and drug->dx links.

        Returns formatted text with top 15 dx-dx pairs and top 10 drug->dx links.
        Cached in self._code_associations.
        """
        if hasattr(self, '_code_associations') and self._code_associations:
            return self._code_associations

        from collections import Counter, defaultdict

        # Per-patient code sets
        patient_dx_sets = []
        drug_dx_links = defaultdict(Counter)  # drug_name -> dx_code -> count

        for pidx in self.train_patients:
            pdata = self.dataset.get_patient_data(int(pidx))
            dx_codes = set()
            drug_names = set()
            for row in pdata:
                token_id = int(row[2])
                if token_id < 0 or token_id >= len(self.dataset.labels):
                    continue
                label = self.dataset.labels[token_id]
                parsed = parse_event_label(label)
                etype = parsed.get("type")
                if etype == "diagnosis":
                    code = parsed.get("code", "")
                    if code:
                        dx_codes.add(code)
                elif etype == "drug":
                    name = parsed.get("name", parsed.get("code", ""))
                    if name:
                        drug_names.add(name)
            patient_dx_sets.append(dx_codes)
            # Link each drug to each dx in same patient
            for drug in drug_names:
                for dx in dx_codes:
                    drug_dx_links[drug][dx] += 1

        # Dx-dx co-occurrence (patient-level)
        pair_counter = Counter()
        for dx_set in patient_dx_sets:
            dx_list = sorted(dx_set)
            for i in range(len(dx_list)):
                for j in range(i + 1, len(dx_list)):
                    pair_counter[(dx_list[i], dx_list[j])] += 1

        lines = []
        lines.append("Top diagnosis co-occurrence pairs (patients with both):")
        for (a, b), cnt in pair_counter.most_common(15):
            ch_a = get_icd_chapter(a) or "?"
            ch_b = get_icd_chapter(b) or "?"
            lines.append(f"  {a} (ch {ch_a}) + {b} (ch {ch_b}): {cnt} patients")

        lines.append("")
        lines.append("Top drug -> diagnosis associations:")
        # Flatten and rank
        drug_dx_flat = []
        for drug, dx_counts in drug_dx_links.items():
            for dx, cnt in dx_counts.most_common(3):
                drug_dx_flat.append((drug, dx, cnt))
        drug_dx_flat.sort(key=lambda x: x[2], reverse=True)
        for drug, dx, cnt in drug_dx_flat[:10]:
            ch = get_icd_chapter(dx) or "?"
            lines.append(f"  {drug} -> {dx} (ch {ch}): {cnt} patients")

        self._code_associations = "\n".join(lines)
        return self._code_associations

    def _parse_rule(self, text: str) -> str | None:
        """Extract a conditional rule from <rule>...</rule> tags."""
        match = re.search(r"<rule>\s*(.*?)\s*</rule>", text, re.DOTALL)
        if not match:
            match = re.search(r"<rule>\s*(.*)", text, re.DOTALL)
        if match:
            rule = match.group(1).strip()
            rule = re.sub(r"\s*</rule>\s*$", "", rule).strip()
            if rule and len(rule.split()) >= 5:
                return rule
        return None

    def _format_vocab_section(self, vocab: dict[str, list[str]]) -> str:
        """Format cohort vocabulary grouped by ICD chapter / drug class."""
        from collections import defaultdict
        lines = []

        # Diagnoses grouped by ICD-10 chapter
        if "diagnosis" in vocab:
            chapter_groups = defaultdict(list)
            for code in vocab["diagnosis"]:
                ch = get_icd_chapter(code)
                if ch:
                    chapter_groups[ch].append(code)
                else:
                    chapter_groups["?"].append(code)
            dx_parts = []
            for ch in sorted(chapter_groups):
                desc = ICD10_CHAPTERS.get(ch, "Other")
                codes = ", ".join(chapter_groups[ch])
                dx_parts.append(f"  {ch} ({desc}): {codes}")
            lines.append("Diagnoses by ICD chapter:")
            lines.extend(dx_parts)

        # Drugs grouped by therapeutic class
        if "drug" in vocab:
            class_groups = defaultdict(list)
            for name in vocab["drug"]:
                cls = get_drug_class(name)
                class_groups[cls or "Other"].append(name)
            drug_parts = []
            for cls in sorted(class_groups):
                names = ", ".join(class_groups[cls])
                drug_parts.append(f"  {cls}: {names}")
            lines.append("Drugs by class:")
            lines.extend(drug_parts)

        if "procedure" in vocab:
            lines.append(f"Procedures: {', '.join(vocab['procedure'])}")

        return "\n".join(lines)

    @staticmethod
    def _parsed_event_to_standard(pe: ParsedEvent) -> StandardEvent:
        """Convert a ParsedEvent from parse_trajectory_output() to StandardEvent."""
        from data.clinical_groups import get_clinical_group
        from data.ccsr_groups import get_ccsr_body_system
        icd_ch = ""
        drug_cls = ""
        clinical_grp = ""
        ccsr = ""
        if pe.event_type == "diagnosis" and pe.icd_version == "10":
            icd_ch = get_icd_chapter(pe.event_code)
            clinical_grp = get_clinical_group(pe.event_code)
            ccsr = get_ccsr_body_system(pe.event_code)
        elif pe.event_type == "drug":
            drug_cls = get_drug_class(pe.event_code) or ""
        return StandardEvent(
            age_days=pe.age_days, event_type=pe.event_type,
            event_code=pe.event_code, icd_version=pe.icd_version,
            icd_chapter=icd_ch, drug_class=drug_cls,
            clinical_group=clinical_grp,
            ccsr_body_system=ccsr,
            raw_label=pe.raw_line, value=pe.value,
        )

    @staticmethod
    def _gt_dict_to_standard_event(d: dict) -> StandardEvent:
        """Convert a ground truth dict from build_trajectory_prompt() to StandardEvent."""
        from data.clinical_groups import get_clinical_group
        from data.ccsr_groups import get_ccsr_body_system
        icd_ch = ""
        drug_cls = ""
        clinical_grp = ""
        ccsr = ""
        if d["event_type"] == "diagnosis" and d.get("icd_version") == "10":
            icd_ch = get_icd_chapter(d["event_code"])
            clinical_grp = get_clinical_group(d["event_code"])
            ccsr = get_ccsr_body_system(d["event_code"])
        elif d["event_type"] == "drug":
            drug_cls = get_drug_class(d["event_code"]) or ""
        return StandardEvent(
            age_days=d["age_days"], event_type=d["event_type"],
            event_code=d["event_code"], icd_version=d.get("icd_version", ""),
            icd_chapter=icd_ch, drug_class=drug_cls,
            clinical_group=clinical_grp,
            ccsr_body_system=ccsr,
            raw_label=d.get("raw_label", ""),
        )

    def _explain_event_match(self, pos: dict) -> str:
        """Convert a per_position entry into a concise one-line explanation."""
        pred_type = pos.get("pred_type")
        pred_code = pos.get("pred_code")
        actual_type = pos.get("actual_type", "?")
        actual_code = pos.get("actual_code", "?")
        score = pos.get("event_score", 0.0)

        if pred_type is None:
            return f"(missing prediction), actual {actual_type} {actual_code} -> 0.0 (no prediction)"

        prefix = f"pred {pred_type} {pred_code}, actual {actual_type} {actual_code} -> {score:.1f}"

        if pred_type != actual_type:
            return f"{prefix} (wrong type)"

        if score >= 1.0:
            return f"{prefix} (exact match)"

        if pred_type == "diagnosis":
            pred_ch = get_icd_chapter(pred_code)
            actual_ch = get_icd_chapter(actual_code)
            if pred_ch and actual_ch and pred_ch == actual_ch:
                desc = ICD10_CHAPTERS.get(pred_ch, "")
                return f"{prefix} (same chapter {pred_ch}: {desc})"
            elif pred_ch and actual_ch:
                return f"{prefix} (right type, wrong code; ch {pred_ch} vs ch {actual_ch})"
        elif pred_type == "drug":
            pred_cls = get_drug_class(pred_code)
            actual_cls = get_drug_class(actual_code)
            if pred_cls and actual_cls and pred_cls == actual_cls:
                return f"{prefix} (same class: {pred_cls})"

        if score >= 0.5:
            return f"{prefix} (partial match)"
        return f"{prefix} (right type, wrong code)"

    @torch.no_grad()
    def evaluate_candidate(
        self,
        candidate: TrajectoryPromptCandidate,
        patient_indices: list[int],
    ) -> dict:
        """Evaluate a trajectory instruction on a set of patients using set-based metrics.

        Returns dict with set-based trajectory metrics (type_f1, code_f1, graded_match, etc.)
        and composite fitness stored as 'mean_reward' for backward compat with selection/pruning.
        """
        self.model.eval()

        use_hit_rate = bool(getattr(self.traj_config, 'use_hit_rate_reward', False))
        use_f1_reward = bool(getattr(self.traj_config, 'use_multigran_f1_reward', False))
        use_ccsr_f1 = bool(getattr(self.traj_config, 'use_ccsr_f1_reward', False))
        use_chapter_f1 = bool(getattr(self.traj_config, 'use_chapter_f1_reward', False))
        use_clin_grp_f1 = bool(getattr(self.traj_config, 'use_clinical_group_f1_reward', False))

        type_f1s = []
        icd_chapter_f1s = []
        code_f1s = []
        clinical_group_f1s = []
        hier_f1s = []
        hit_rates = []  # multi-granularity hit rate (v22)
        multigran_f1s = []  # multi-granularity set F1 (v24)
        ccsr_f1s = []  # CCSR body system F1 (v26)
        clin_grp_no_admin_f1s = []  # v29: clinical_group F1 excluding Administrative
        graded_matches = []
        timing_scores = []
        parse_rates = []
        per_patient = {}
        type_counts = {}  # event_type -> {gt_count, pred_count}
        n_evaluated = 0

        for pidx in patient_indices:
            pdata = self.dataset.get_patient_data(int(pidx))
            cutoff = choose_cutoff(
                pdata,
                min_history=self.traj_config.min_history,
                min_future=self.traj_config.min_future,
                fixed_fraction=self.traj_config.cutoff_fraction,
            )
            if cutoff is None:
                continue

            # Per-patient chapter summary / profile (if enabled)
            chapter_summary = None
            if self.use_patient_chapters:
                if self.profile_builder is not None:
                    chapter_summary = self.profile_builder(
                        pdata, self.dataset.labels, cutoff
                    ) or None
                else:
                    chapter_summary = extract_patient_chapters(
                        pdata, self.dataset.labels, cutoff
                    ) or None

            # Fixed instruction + format block (never modified by GEPA)
            full_instruction = candidate.instruction.format(
                n_predict=self.traj_config.n_predict
            ) + self._format_block

            prompt, ground_truth = build_trajectory_prompt(
                pdata, self.dataset.labels, cutoff,
                n_predict=self.traj_config.n_predict,
                max_events=self.traj_config.max_events,
                instruction=full_instruction,
                input_event_types=self.input_event_types,
                gt_event_types=self.event_types,
                clinical_guidance=candidate.clinical_guidance or None,
                patient_chapter_summary=chapter_summary,
                few_shot_prefix=self._v22_prefix,
            )

            if not ground_truth:
                continue

            formatted = self._format_prompt(prompt)
            self._debug_dump_prompt(formatted)
            inputs = self.tokenizer(
                formatted, return_tensors="pt", truncation=True, max_length=4096,
            ).to(self.device)

            # Sample k=4 completions, keep the one with best parse rate
            # (same mechanism that makes GRPO work at 93%+ parse)
            best_parsed = []
            best_gen_text = ""
            n_sample = 4
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_gen_tokens,
                do_sample=True,
                temperature=0.7,
                num_return_sequences=n_sample,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )

            prompt_len = inputs["input_ids"].shape[1]
            for seq in outputs:
                gen_tokens = seq[prompt_len:]
                candidate_text = self.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
                candidate_parsed = parse_trajectory_output(candidate_text)
                if self.event_types:
                    candidate_parsed = [pe for pe in candidate_parsed if pe.event_type in self.event_types]
                if len(candidate_parsed) > len(best_parsed):
                    best_parsed = candidate_parsed
                    best_gen_text = candidate_text

            gen_text = best_gen_text
            parsed_events = best_parsed
            parse_rate = len(parsed_events) / max(self.traj_config.n_predict, 1)

            pred_std = [self._parsed_event_to_standard(pe) for pe in parsed_events]
            gt_std = [self._gt_dict_to_standard_event(d) for d in ground_truth]

            # Short-circuit: nothing parsed → fitness 0 (avoid empty-set F1 inflation)
            if not pred_std:
                tf1 = icf1 = cf1 = cgf1 = hf1 = gm = ts = fitness = 0.0
                hr = 0.0
                mgf1 = 0.0
                ccsr_f1_v = 0.0
                f1_cg_no_admin_v = 0.0
            else:
                # Compute set-based metrics
                patient_pred = PatientPrediction(
                    patient_idx=int(pidx), cutoff_idx=0, cutoff_fraction=0.0,
                    n_history_events=0, n_future_events=len(gt_std),
                    predicted=pred_std, ground_truth=gt_std,
                )
                steep = getattr(self.traj_config, 'use_steep_reward', False)
                pm = compute_patient_set_metrics(patient_pred, steep=steep)

                tf1 = pm["type"]["f1"]
                icf1 = pm["icd_chapter"]["f1"]
                cf1 = pm["code"]["f1"]
                cgf1 = pm["clinical_group"]["f1"]
                gm = pm["graded_match"]
                ts = pm["timing"]["timing_score"]

                # Hierarchical F1 with graded partial credit (primary metric)
                from scripts.hierarchical_metric import hierarchical_f1
                pred_dicts = [{
                    'event_type': e.event_type, 'event_code': e.event_code,
                    'icd_chapter': e.icd_chapter, 'clinical_group': e.clinical_group,
                    'ccsr_body_system': e.ccsr_body_system,
                } for e in pred_std]
                gt_dicts = [{
                    'event_type': e.event_type, 'event_code': e.event_code,
                    'icd_chapter': e.icd_chapter, 'clinical_group': e.clinical_group,
                    'ccsr_body_system': e.ccsr_body_system,
                } for e in gt_std]
                _pr, _rc, hf1 = hierarchical_f1(pred_dicts, gt_dicts)

                # v22: multi-granularity Hit Rate@K (chapter, prefix-2, code, ccsr_body, clin_group)
                def _extract_sets(events):
                    ch1, p2, c3, cc, cg = set(), set(), set(), set(), set()
                    for e in events:
                        code = (getattr(e, 'event_code', '') or '')[:3].upper()
                        if not code or not code[0].isalpha():
                            continue
                        ch1.add(code[0])
                        if len(code) >= 2:
                            p2.add(code[:2])
                        c3.add(code)
                        ccsr = getattr(e, 'ccsr_body_system', '') or ''
                        if ccsr and ccsr not in ('', 'XXX'):
                            cc.add(ccsr)
                        cgv = getattr(e, 'clinical_group', '') or ''
                        if cgv and cgv not in ('', 'Other'):
                            cg.add(cgv)
                    return ch1, p2, c3, cc, cg

                pc1, pp2, pc3, pcc, pcg = _extract_sets(pred_std)
                gc1, gp2, gc3, gcc, gcg = _extract_sets(gt_std)
                hr_parts = []
                if gc1: hr_parts.append(1.0 if (pc1 & gc1) else 0.0)
                if gp2: hr_parts.append(1.0 if (pp2 & gp2) else 0.0)
                if gc3: hr_parts.append(1.0 if (pc3 & gc3) else 0.0)
                if gcc: hr_parts.append(1.0 if (pcc & gcc) else 0.0)
                if gcg: hr_parts.append(1.0 if (pcg & gcg) else 0.0)
                hr = float(np.mean(hr_parts)) if hr_parts else 0.0

                # v24: multi-granularity set F1 (continuous, precision-aware)
                def _set_f1(p, g):
                    if not g or not p: return 0.0
                    inter = len(p & g)
                    if inter == 0: return 0.0
                    pr = inter / len(p); rc = inter / len(g)
                    return 2*pr*rc/(pr+rc)
                f1_chap_v = _set_f1(pc1, gc1)
                f1_code_v = _set_f1(pc3, gc3)
                f1_ccsr_v = _set_f1(pcc, gcc) if gcc else f1_code_v
                f1_cg_v   = _set_f1(pcg, gcg) if gcg else f1_code_v
                mgf1 = 0.25 * (f1_chap_v + f1_ccsr_v + f1_cg_v + f1_code_v)

                # v26: CCSR body system F1 (single clean metric)
                ccsr_f1_v = _set_f1(pcc, gcc) if gcc else 0.0

                # v29: clinical_group F1 EXCLUDING "Administrative" (Z-codes).
                # The "Administrative" group caused Goodhart in v27 — GEPA learned
                # to predict Z-codes because they're a valid clinical group, but
                # Z-codes are administrative status codes that hurt CCSR/Code F1.
                pcg_no_admin = {g for g in pcg if g != 'Administrative'}
                gcg_no_admin = {g for g in gcg if g != 'Administrative'}
                f1_cg_no_admin_v = _set_f1(pcg_no_admin, gcg_no_admin) if gcg_no_admin else 0.0

                # Fitness: chapter / clin-grp (v27 2a) > CCSR (v26) > multi-gran (v24)
                # > hit-rate (v22) > hier F1 (default)
                if use_chapter_f1:
                    fitness = f1_chap_v
                elif use_clin_grp_f1:
                    fitness = f1_cg_no_admin_v  # v29: use filtered version
                elif use_ccsr_f1:
                    fitness = ccsr_f1_v
                elif use_f1_reward:
                    fitness = mgf1
                elif use_hit_rate:
                    fitness = hr
                else:
                    fitness = hf1

            type_f1s.append(tf1)
            icd_chapter_f1s.append(icf1)
            code_f1s.append(cf1)
            clinical_group_f1s.append(cgf1)
            hier_f1s.append(hf1)
            hit_rates.append(hr)
            multigran_f1s.append(mgf1)
            ccsr_f1s.append(ccsr_f1_v)
            clin_grp_no_admin_f1s.append(f1_cg_no_admin_v)
            graded_matches.append(gm)
            timing_scores.append(ts)
            parse_rates.append(parse_rate)
            per_patient[int(pidx)] = fitness
            n_evaluated += 1

            # Per-category tracking
            for e in gt_std:
                if e.event_type not in type_counts:
                    type_counts[e.event_type] = {"gt_count": 0, "pred_count": 0, "matched": 0}
                type_counts[e.event_type]["gt_count"] += 1
            pred_types = set()
            for e in pred_std:
                if e.event_type not in type_counts:
                    type_counts[e.event_type] = {"gt_count": 0, "pred_count": 0, "matched": 0}
                type_counts[e.event_type]["pred_count"] += 1
                pred_types.add(e.event_type)
            # Count type-level matches (predicted a type that exists in ground truth)
            gt_types = {e.event_type for e in gt_std}
            for t in pred_types & gt_types:
                type_counts[t]["matched"] += 1

        if n_evaluated == 0:
            return {
                "mean_reward": 0.0, "type_f1": 0.0, "icd_chapter_f1": 0.0,
                "code_f1": 0.0, "clinical_group_f1": 0.0, "hier_f1": 0.0,
                "hit_rate": 0.0, "multigran_f1": 0.0, "ccsr_body_system_f1": 0.0,
                "graded_match": 0.0, "timing_score": 0.0,
                "parse_rate": 0.0, "n_eval": 0, "per_category": {}, "per_patient": {},
            }

        mean_type_f1 = float(np.mean(type_f1s))
        mean_icd_f1 = float(np.mean(icd_chapter_f1s))
        mean_code_f1 = float(np.mean(code_f1s))
        mean_clinical_group_f1 = float(np.mean(clinical_group_f1s))
        mean_hier_f1 = float(np.mean(hier_f1s))
        mean_hit_rate = float(np.mean(hit_rates)) if hit_rates else 0.0
        mean_multigran_f1 = float(np.mean(multigran_f1s)) if multigran_f1s else 0.0
        mean_ccsr_f1 = float(np.mean(ccsr_f1s)) if ccsr_f1s else 0.0
        mean_clin_grp_no_admin_f1 = float(np.mean(clin_grp_no_admin_f1s)) if clin_grp_no_admin_f1s else 0.0
        mean_graded = float(np.mean(graded_matches))
        mean_timing = float(np.mean(timing_scores))
        mean_parse = float(np.mean(parse_rates))

        # Fitness for GEPA acceptance: chapter / clin-grp (v27 2a) > CCSR (v26)
        # > multi-gran (v24) > hit_rate (v22) > hier_f1 (default)
        if use_chapter_f1:
            mean_reward = mean_icd_f1
        elif use_clin_grp_f1:
            mean_reward = mean_clin_grp_no_admin_f1  # v29: filtered, no Administrative
        elif use_ccsr_f1:
            mean_reward = mean_ccsr_f1
        elif use_f1_reward:
            mean_reward = mean_multigran_f1
        elif use_hit_rate:
            mean_reward = mean_hit_rate
        else:
            mean_reward = mean_hier_f1

        per_category = {}
        for etype, counts in type_counts.items():
            gt_n = counts["gt_count"]
            pred_n = counts["pred_count"]
            per_category[etype] = {
                "gt_count": gt_n,
                "pred_count": pred_n,
                "total": gt_n,
                "precision": counts["matched"] / pred_n if pred_n > 0 else 0.0,
                "recall": counts["matched"] / gt_n if gt_n > 0 else 0.0,
            }

        return {
            "mean_reward": float(mean_reward),
            "type_f1": mean_type_f1,
            "icd_chapter_f1": mean_icd_f1,
            "code_f1": mean_code_f1,
            "clinical_group_f1": mean_clinical_group_f1,
            "hier_f1": mean_hier_f1,
            "hit_rate": mean_hit_rate,
            "multigran_f1": mean_multigran_f1,
            "ccsr_body_system_f1": mean_ccsr_f1,
            "graded_match": mean_graded,
            "timing_score": mean_timing,
            "parse_rate": mean_parse,
            "n_eval": n_evaluated,
            "per_category": per_category,
            "per_patient": per_patient,
        }

    @torch.no_grad()
    def _generate_examples(
        self,
        candidate: TrajectoryPromptCandidate,
        patient_indices: list[int],
    ) -> list[dict]:
        """Generate trajectory examples for reflection (with snippets)."""
        self.model.eval()
        examples = []

        for pidx in patient_indices:
            pdata = self.dataset.get_patient_data(int(pidx))
            cutoff = choose_cutoff(
                pdata,
                min_history=self.traj_config.min_history,
                min_future=self.traj_config.min_future,
                rng=self.rng,
            )
            if cutoff is None:
                continue

            # Per-patient chapter summary / profile (if enabled)
            chapter_summary = None
            if self.use_patient_chapters:
                if self.profile_builder is not None:
                    chapter_summary = self.profile_builder(
                        pdata, self.dataset.labels, cutoff
                    ) or None
                else:
                    chapter_summary = extract_patient_chapters(
                        pdata, self.dataset.labels, cutoff
                    ) or None

            # Fixed instruction + format block (never modified by GEPA)
            full_instruction = candidate.instruction.format(
                n_predict=self.traj_config.n_predict
            ) + self._format_block

            prompt, ground_truth = build_trajectory_prompt(
                pdata, self.dataset.labels, cutoff,
                n_predict=self.traj_config.n_predict,
                max_events=self.traj_config.max_events,
                instruction=full_instruction,
                input_event_types=self.input_event_types,
                gt_event_types=self.event_types,
                clinical_guidance=candidate.clinical_guidance or None,
                patient_chapter_summary=chapter_summary,
                few_shot_prefix=self._v22_prefix,
            )

            if not ground_truth:
                continue

            # Get last 5 events as snippet
            from data.prepare_trajectory import patient_events_to_text
            snippet_data = pdata[max(0, cutoff - 5):cutoff]
            snippet = patient_events_to_text(snippet_data, self.dataset.labels, max_events=5)

            formatted = self._format_prompt(prompt)
            inputs = self.tokenizer(
                formatted, return_tensors="pt", truncation=True, max_length=4096,
            ).to(self.device)

            # Sample k=4 completions, keep best parse (same as GRPO mechanism)
            best_text = ""
            best_n_parsed = -1
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_gen_tokens,
                do_sample=True,
                temperature=0.7,
                num_return_sequences=4,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
            prompt_len = inputs["input_ids"].shape[1]
            for seq in outputs:
                gen_tokens = seq[prompt_len:]
                candidate_text = self.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
                n_parsed = len(parse_trajectory_output(candidate_text))
                if n_parsed > best_n_parsed:
                    best_n_parsed = n_parsed
                    best_text = candidate_text
            gen_text = best_text

            detailed = compute_trajectory_reward_detailed(
                gen_text, ground_truth,
                tau=self.traj_config.timing_tau,
                weights=self.traj_config.reward_weights,
            )

            gt_text = format_ground_truth_as_text(ground_truth)

            per_pos = detailed.get("per_position", [])
            for pos in per_pos:
                pos["match_explanation"] = self._explain_event_match(pos)

            examples.append({
                "patient_idx": int(pidx),
                "history_snippet": snippet[:200],
                "generated": gen_text[:300],
                "ground_truth": gt_text[:300],
                "reward": detailed["reward"],
                "per_position": per_pos,
                "category": "good" if detailed["reward"] >= 0.3 else "poor",
            })

        return examples

    def _format_examples(self, examples: list[dict], category: str, max_n: int = 3) -> str:
        selected = [e for e in examples if e["category"] == category][:max_n]
        if not selected:
            return "(none)"
        lines = []
        for e in selected:
            lines.append(f"Patient {e['patient_idx']} (reward: {e['reward']:.3f}):")
            lines.append(f"  History: ...{e['history_snippet'][-120:]}")

            per_pos = e.get("per_position", [])
            if per_pos:
                lines.append("  Event-level trace:")
                for pos in per_pos:
                    explanation = pos.get("match_explanation", "")
                    timing_note = ""
                    diff_days = pos.get("timing_diff_days")
                    if diff_days is not None and diff_days > 30:
                        timing_note = f" [timing off by {diff_days:.0f}d]"
                    lines.append(f"    pos {pos['position']+1}: {explanation}{timing_note}")

                # Type balance summary
                pred_type_counts = {}
                actual_type_counts = {}
                for pos in per_pos:
                    at = pos.get("actual_type", "?")
                    actual_type_counts[at] = actual_type_counts.get(at, 0) + 1
                    pt = pos.get("pred_type")
                    if pt:
                        pred_type_counts[pt] = pred_type_counts.get(pt, 0) + 1
                balance_parts = []
                all_types = sorted(set(list(pred_type_counts) + list(actual_type_counts)))
                for t in all_types:
                    pc = pred_type_counts.get(t, 0)
                    ac = actual_type_counts.get(t, 0)
                    balance_parts.append(f"{t}: pred {pc} vs actual {ac}")
                if balance_parts:
                    lines.append(f"  Type balance: {'; '.join(balance_parts)}")
            else:
                lines.append(f"  Generated: {e['generated'][:200]}")
                lines.append(f"  Actual: {e['ground_truth'][:200]}")

            # Per-patient textual diagnostic
            feedback = self._generate_patient_feedback(e)
            lines.append(f"  Feedback: {feedback}")

            lines.append("")
        return "\n".join(lines).rstrip()

    def _compute_error_pattern_summary(self, examples: list[dict]) -> str:
        """Aggregate per_position data across examples to surface systematic error patterns."""
        from collections import Counter

        total = 0
        exact = 0
        partial = 0
        type_only = 0
        wrong_type = 0
        missing = 0
        type_confusion = Counter()  # (pred_type, actual_type) -> count
        chapter_confusion = Counter()  # (pred_ch, actual_ch) -> count

        for e in examples:
            for pos in e.get("per_position", []):
                total += 1
                score = pos.get("event_score", 0.0)
                pred_type = pos.get("pred_type")
                actual_type = pos.get("actual_type", "?")

                if pred_type is None:
                    missing += 1
                    continue

                if pred_type != actual_type:
                    wrong_type += 1
                    type_confusion[(pred_type, actual_type)] += 1
                elif score >= 1.0:
                    exact += 1
                elif score >= 0.5:
                    partial += 1
                else:
                    type_only += 1
                    # Track chapter confusion for diagnoses
                    if pred_type == "diagnosis":
                        pred_ch = get_icd_chapter(pos.get("pred_code", ""))
                        actual_ch = get_icd_chapter(pos.get("actual_code", ""))
                        if pred_ch and actual_ch and pred_ch != actual_ch:
                            chapter_confusion[(pred_ch, actual_ch)] += 1

        if total == 0:
            return "(no event data available)"

        lines = []
        lines.append(
            f"Score distribution across {total} events: "
            f"{exact/total:.0%} exact, {partial/total:.0%} partial, "
            f"{type_only/total:.0%} type-only, {wrong_type/total:.0%} wrong-type"
            + (f", {missing/total:.0%} missing" if missing else "")
        )

        if type_confusion:
            tc_parts = []
            for (pt, at), cnt in type_confusion.most_common(5):
                tc_parts.append(f"{pt}->{at} ({cnt}x)")
            lines.append(f"Type confusion (pred->actual): {', '.join(tc_parts)}")

        if chapter_confusion:
            cc_parts = []
            for (pc, ac), cnt in chapter_confusion.most_common(5):
                p_desc = ICD10_CHAPTERS.get(pc, "?")
                a_desc = ICD10_CHAPTERS.get(ac, "?")
                cc_parts.append(f"ch {pc}({p_desc})->ch {ac}({a_desc}) ({cnt}x)")
            lines.append(f"ICD chapter confusion: {', '.join(cc_parts)}")

        # Prediction diversity: count unique predicted vs ground-truth codes
        pred_codes = set()
        gt_codes = set()
        for e in examples:
            for pos in e.get("per_position", []):
                pred_code = pos.get("pred_code")
                actual_code = pos.get("actual_code")
                if pred_code:
                    pred_codes.add(pred_code)
                if actual_code:
                    gt_codes.add(actual_code)
        if gt_codes and len(pred_codes) < 0.5 * len(gt_codes):
            lines.append(
                f"Low prediction diversity: {len(pred_codes)} unique predicted codes "
                f"vs {len(gt_codes)} ground truth — model may be predicting same codes for all patients"
            )

        return "\n".join(lines)

    def _generate_patient_feedback(self, example: dict) -> str:
        """Produce a one-line textual diagnostic summarizing the clinical reasoning error for a patient."""
        per_pos = example.get("per_position", [])
        if not per_pos:
            gen_text = example.get("generated", "")
            if not gen_text or len(gen_text.strip()) == 0:
                return "Output empty — model generated no response"
            return "Output unparseable — model generated verbose text instead of structured events"

        # Check for all-missing predictions
        n_missing = sum(1 for p in per_pos if p.get("pred_type") is None)
        if n_missing == len(per_pos):
            return "Output unparseable — no valid event predictions could be extracted"

        # Collect issues
        wrong_type_count = 0
        wrong_chapter_pairs = []
        timing_diffs = []
        exact_count = 0

        for pos in per_pos:
            pred_type = pos.get("pred_type")
            actual_type = pos.get("actual_type", "?")
            score = pos.get("event_score", 0.0)
            diff_days = pos.get("timing_diff_days")

            if pred_type is None:
                continue
            if pred_type != actual_type:
                wrong_type_count += 1
            elif score >= 1.0:
                exact_count += 1
            elif score < 0.5 and pred_type == "diagnosis":
                pred_ch = get_icd_chapter(pos.get("pred_code", ""))
                actual_ch = get_icd_chapter(pos.get("actual_code", ""))
                if pred_ch and actual_ch and pred_ch != actual_ch:
                    pred_desc = ICD10_CHAPTERS.get(pred_ch, "?")
                    actual_desc = ICD10_CHAPTERS.get(actual_ch, "?")
                    wrong_chapter_pairs.append((pred_ch, pred_desc, actual_ch, actual_desc))

            if diff_days is not None:
                timing_diffs.append(diff_days)

        n_valid = len(per_pos) - n_missing
        # Prioritize the most impactful issue
        if wrong_type_count > n_valid / 2:
            return f"Wrong event types in {wrong_type_count}/{n_valid} predictions — model confuses event categories"
        if wrong_chapter_pairs:
            p_ch, p_desc, a_ch, a_desc = wrong_chapter_pairs[0]
            return (f"Predicted correct type (diagnosis) but wrong ICD chapter: "
                    f"predicted chapter {p_ch} ({p_desc}) vs actual chapter {a_ch} ({a_desc}) "
                    f"— check patient's clinical history for relevant conditions")
        if timing_diffs and max(timing_diffs) > 180:
            worst = max(timing_diffs)
            return f"Prediction parsed but timing off by {worst:.0f} days — model predicts events too far in the future"
        if exact_count == n_valid:
            return "All predictions correct — excellent clinical reasoning"
        if exact_count > 0:
            return f"Partially correct ({exact_count}/{n_valid} exact) — some codes need refinement"
        return f"Right event types but wrong codes in {n_valid} predictions — needs better code specificity"

    def _aggregate_feedback_summary(self, examples: list[dict]) -> str:
        """Summarize the most common failure patterns across all examples into 2-3 sentences."""
        from collections import Counter

        issue_counter = Counter()
        total_positions = 0
        unparseable = 0
        wrong_type = 0
        wrong_chapter = 0
        wrong_code = 0
        timing_issues = 0

        for e in examples:
            per_pos = e.get("per_position", [])
            if not per_pos:
                unparseable += 1
                continue
            for pos in per_pos:
                total_positions += 1
                pred_type = pos.get("pred_type")
                actual_type = pos.get("actual_type", "?")
                score = pos.get("event_score", 0.0)
                diff_days = pos.get("timing_diff_days")

                if pred_type is None:
                    unparseable += 1
                elif pred_type != actual_type:
                    wrong_type += 1
                elif score < 0.5:
                    if pred_type == "diagnosis":
                        pred_ch = get_icd_chapter(pos.get("pred_code", ""))
                        actual_ch = get_icd_chapter(pos.get("actual_code", ""))
                        if pred_ch and actual_ch and pred_ch != actual_ch:
                            wrong_chapter += 1
                        else:
                            wrong_code += 1
                    else:
                        wrong_code += 1
                if diff_days is not None and diff_days > 90:
                    timing_issues += 1

        if total_positions == 0 and unparseable == 0:
            return "(no feedback data available)"

        parts = []
        if unparseable > 0:
            parts.append(f"{unparseable} predictions were unparseable — the model generates verbose text instead of structured events")
        if wrong_type > 0:
            parts.append(f"{wrong_type}/{total_positions} predictions had wrong event type — the model confuses diagnoses, drugs, and procedures")
        if wrong_chapter > 0:
            parts.append(f"{wrong_chapter}/{total_positions} diagnosis predictions had wrong ICD chapter — the model picks codes from unrelated organ systems")
        if wrong_code > 0 and wrong_chapter == 0:
            parts.append(f"{wrong_code}/{total_positions} predictions had right type but wrong code — needs better code specificity")
        if timing_issues > 0:
            parts.append(f"{timing_issues}/{total_positions} predictions had timing errors >90 days")

        if not parts:
            return "Overall predictions are reasonable with no dominant failure pattern."
        return ". ".join(parts[:3]) + "."

    @torch.no_grad()
    def _llm_generate_text(self, prompt: str, temperature: float = 0.7,
                           max_tokens: int = 256) -> str:
        """Generate text from the reflection model given a prompt string."""
        # Try API first
        if self.use_api_reflection and self._api_client is not None:
            result = self._api_reflect(prompt, temperature=temperature)
            if result is not None:
                return result

        # Local model
        formatted = self._format_prompt(prompt)
        inputs = self.tokenizer(
            formatted, return_tensors="pt", truncation=True, max_length=4096,
        ).to(self.device)
        outputs = self.reflection_model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=temperature,
            pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        )
        prompt_len = inputs["input_ids"].shape[1]
        gen_tokens = outputs[0][prompt_len:]
        return self.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

    @torch.no_grad()
    def _reflect_decomposed(self, examples: list[dict], parent_guidance: str,
                            temperature: float = 0.7) -> str | None:
        """3-step decomposed reflection for better guidance from weak models.

        Step 1: Per-patient error diagnosis (simple clinical reasoning)
        Step 2: Pattern extraction (summarization)
        Step 3: Guidance assembly (formatting)

        Each step is simple enough for a 7B model to handle well.
        Returns complete rewritten guidance, or None if pipeline fails.
        """
        # Select up to 8 poor examples with detailed traces
        poor = [e for e in examples if e["category"] == "poor" and e.get("per_position")]
        if len(poor) < 3:
            return None  # not enough error data for decomposed reflection

        poor = poor[:8]

        # --- Step 1: Per-patient error diagnosis ---
        # Ask the model to identify what history clue should have led to the correct code
        step1_cases = []
        for e in poor:
            history = e.get("history_snippet", "")[-150:]
            per_pos = e.get("per_position", [])
            misses = []
            for pos in per_pos:
                pred_code = pos.get("pred_code", "?")
                actual_code = pos.get("actual_code", "?")
                score = pos.get("event_score", 0.0)
                if score < 1.0 and pred_code and actual_code:
                    misses.append(f"predicted {pred_code}, correct was {actual_code}")
            if misses:
                step1_cases.append({
                    "history": history,
                    "misses": misses[:3],
                })

        if not step1_cases:
            return None

        # Format Step 1 prompt
        cases_text = ""
        for i, case in enumerate(step1_cases[:6]):
            miss_text = "; ".join(case["misses"])
            cases_text += f"\nCase {i+1}:\n  History: ...{case['history']}\n  Errors: {miss_text}\n"

        step1_prompt = f"""You are a clinical expert. For each case below, a prediction model saw the patient history and predicted wrong ICD codes. For each error, write what specific clue in the history should have led to the correct code.

{cases_text}
For each case, write one line: "Case N: [history clue] → [correct code] because [reason]"
Keep answers short and specific. Focus on drug-diagnosis links, disease progressions, and comorbidity patterns."""

        step1_output = self._llm_generate_text(step1_prompt, temperature=temperature, max_tokens=300)
        if not step1_output or len(step1_output.strip()) < 20:
            return None
        print(f"    Step 1 (error diagnosis): {step1_output[:200]}")

        # --- Step 2: Pattern extraction ---
        step2_prompt = f"""Here are clinical error analyses from a diagnosis prediction model:

{step1_output}

Extract the top 5 recurring patterns as rules. Format each as:
RULE: [condition/drug in history] → [likely ICD code] ([explanation])

Only list rules that appear in multiple cases or represent important clinical knowledge. Be specific with ICD codes."""

        step2_output = self._llm_generate_text(step2_prompt, temperature=0.5, max_tokens=250)
        if not step2_output or len(step2_output.strip()) < 20:
            return None
        print(f"    Step 2 (patterns): {step2_output[:200]}")

        # --- Step 3: Guidance assembly ---
        step3_prompt = f"""Write clinical guidance for a medical trajectory prediction model. The guidance will be inserted into the model's prompt to help it predict the next 3 ICD diagnosis codes for a patient.

Here are the key clinical rules to incorporate:
{step2_output}

Write 3-8 sentences of clinical guidance. Include specific ICD codes. Focus on:
- Drug-to-diagnosis links (e.g., "patients on metformin likely have E11")
- Disease progressions (e.g., "I25 often leads to I50")
- Comorbidity clusters (e.g., "E11 + E78 + I10 commonly co-occur")

Do NOT include output format instructions. Do NOT mention scoring or evaluation.

<guidance>
[Write your clinical guidance here]
</guidance>"""

        step3_output = self._llm_generate_text(step3_prompt, temperature=0.5, max_tokens=300)
        if not step3_output:
            return None
        print(f"    Step 3 (guidance): {step3_output[:200]}")

        # Parse <guidance> tags from step 3
        guidance = self._parse_guidance(step3_output)
        if guidance:
            return guidance

        # Fallback: try to use step3 output directly if it looks reasonable
        clean = self._strip_format_lines(step3_output.strip())
        if clean and len(clean.split()) >= 15:
            return clean

        return None

    @torch.no_grad()
    def _build_failing_traces(self, examples: list[dict], max_cases: int = 3) -> tuple[list[dict], str]:
        """Build formatted failing traces from examples. Returns (poor_examples, traces_text).

        v23: when use_v23_multi_seeds is enabled, max_cases bumps to 8 and the
        history snippet grows to 400 chars to give reflection more signal.
        """
        if getattr(self.traj_config, 'use_v23_multi_seeds', False):
            max_cases = 8
            history_chars = 400
        else:
            history_chars = 180

        poor = sorted(
            [e for e in examples if e.get("per_position")],
            key=lambda e: e["reward"],
        )[:max_cases]

        traces = []
        for e in poor:
            trace_lines = [f"Patient {e['patient_idx']} (score: {e['reward']:.3f}):"]
            trace_lines.append(f"  History (last events): ...{e['history_snippet'][-history_chars:]}")

            for pos in e.get("per_position", []):
                pred_code = pos.get("pred_code", "—")
                pred_type = pos.get("pred_type", "—")
                actual_code = pos.get("actual_code", "?")
                actual_type = pos.get("actual_type", "?")
                score = pos.get("event_score", 0.0)
                if pred_type is None:
                    trace_lines.append(f"  Pos {pos['position']+1}: MISSING -> correct was {actual_type} {actual_code}")
                elif score >= 1.0:
                    trace_lines.append(f"  Pos {pos['position']+1}: {pred_type} {pred_code} -> CORRECT")
                else:
                    trace_lines.append(f"  Pos {pos['position']+1}: predicted {pred_type} {pred_code}, correct was {actual_type} {actual_code}")

            traces.append("\n".join(trace_lines))

        return poor, "\n\n".join(traces)

    def reflect_and_mutate(
        self,
        parent: TrajectoryPromptCandidate,
        examples: list[dict],
        temperature: float = None,
    ) -> str:
        """Reflection-based mutation. Branches on self.gepa_variant:
        - "focused" (default): full guidance rewrite from failing traces
        - "strategy": asks for reasoning strategies, not clinical facts
        - "conditional": accumulate IF/THEN rules, one per iteration
        - "data_grounded": include mined code associations as factual reference
        """
        if temperature is None:
            temperature = self.config.reflection_temperature

        poor, failing_traces = self._build_failing_traces(examples, max_cases=3)

        if not poor:
            print("    WARNING: No failing examples available")
            return parent.clinical_guidance or ""

        # --- Variant: broad (no specific codes; high-level reasoning) ---
        if self.gepa_variant == "broad":
            reflection_prompt = _REFLECTION_TEMPLATE_BROAD.format(
                current_guidance=parent.clinical_guidance or "(no approach yet)",
                failing_traces=failing_traces,
            )
            gen_text = self._llm_generate_text(
                reflection_prompt, temperature=temperature,
                max_tokens=self.config.reflection_max_tokens,
            )
            guidance = self._parse_guidance(gen_text)
            if not guidance:
                clean = self._strip_format_lines(gen_text.strip())
                if clean and len(clean.split()) >= 10:
                    guidance = clean
            if guidance:
                guidance = self._strip_format_lines(guidance)
                # Strip any specific ICD codes the model emitted despite instructions
                guidance = self._strip_specific_codes(guidance)
                tokens = self.tokenizer.encode(guidance)
                if len(tokens) > 300:
                    guidance = self.tokenizer.decode(tokens[:300], skip_special_tokens=True).strip()
                if guidance and len(guidance.split()) >= 10:
                    print(f"    Guidance (broad rewrite): {guidance[:200]}")
                    return guidance
            print("    WARNING: No guidance extracted (broad), keeping parent")
            return parent.clinical_guidance or ""

        # --- Variant: strategy ---
        if self.gepa_variant == "strategy":
            reflection_prompt = _REFLECTION_TEMPLATE_STRATEGY.format(
                current_guidance=parent.clinical_guidance or "(no strategy yet)",
                failing_traces=failing_traces,
            )
            gen_text = self._llm_generate_text(
                reflection_prompt, temperature=temperature,
                max_tokens=self.config.reflection_max_tokens,
            )
            # Try <guidance> tags first, then treat raw output as guidance
            guidance = self._parse_guidance(gen_text)
            if not guidance:
                # Model likely continued directly after the prompt's <guidance> tag
                clean = self._strip_format_lines(gen_text.strip())
                if clean and len(clean.split()) >= 10:
                    guidance = clean
            if guidance:
                guidance = self._strip_format_lines(guidance)
                tokens = self.tokenizer.encode(guidance)
                if len(tokens) > 300:
                    guidance = self.tokenizer.decode(tokens[:300], skip_special_tokens=True).strip()
                if guidance and len(guidance.split()) >= 10:
                    print(f"    Guidance (strategy rewrite): {guidance[:200]}")
                    return guidance
            print("    WARNING: No guidance extracted (strategy), keeping parent")
            return parent.clinical_guidance or ""

        # --- Variant: conditional rules ---
        # --- Variant: ifthen (proposal 2) ---
        # Strict IF..THEN predict <codes> grammar, validated by parse_ifthen_rules.
        # Rules accumulate across generations under a fixed budget; malformed
        # output is dropped rather than silently accepted as prose.
        if self.gepa_variant == "ifthen":
            rule_budget = int(getattr(self.config, "ifthen_rule_budget", 12))
            n_new = int(getattr(self.config, "ifthen_rules_per_mutation", 3))
            # Re-validate the parent's rules so a prose seed (or a legacy guidance
            # string) cannot leak non-rule text into the accumulated rule set.
            parent_rules = parse_ifthen_rules(parent.clinical_guidance or "", max_rules=rule_budget)
            reflection_prompt = _REFLECTION_TEMPLATE_IFTHEN.format(
                n_predict=getattr(self.traj_config, "n_predict", 3),
                n_rules=n_new,
                current_rules="\n".join(parent_rules) if parent_rules else "(no rules yet)",
                failing_traces=failing_traces,
            )
            gen_text = self._llm_generate_text(
                reflection_prompt, temperature=temperature,
                max_tokens=self.config.reflection_max_tokens,
            )
            new_rules = parse_ifthen_rules(gen_text, max_rules=n_new)
            if not new_rules:
                print("    WARNING: no VALID if-then rule parsed (grammar reject), keeping parent")
                return parent.clinical_guidance or ""
            merged, seen = [], set()
            for r in parent_rules + new_rules:
                k = r.strip().lower()
                if k not in seen:
                    seen.add(k)
                    merged.append(r.strip())
            if len(merged) > rule_budget:            # keep the newest rules
                merged = merged[-rule_budget:]
            print(f"    if-then: +{len(new_rules)} valid rule(s) "
                  f"(parsed from {len(gen_text.splitlines())} lines), rule set now {len(merged)}")
            for r in new_rules:
                print(f"      {r}")
            return "\n".join(merged)

        if self.gepa_variant == "conditional":
            # Show only 1 failing case, ask for 1 rule
            single_poor, single_trace = self._build_failing_traces(examples, max_cases=1)
            current_rules = parent.clinical_guidance or "(no rules yet)"

            reflection_prompt = _REFLECTION_TEMPLATE_CONDITIONAL.format(
                current_rules=current_rules,
                failing_trace=single_trace,
            )
            gen_text = self._llm_generate_text(
                reflection_prompt, temperature=temperature,
                max_tokens=self.config.reflection_max_tokens,
            )
            rule = self._parse_rule(gen_text)
            if rule:
                # Accumulate: append new rule to parent guidance
                parent_guidance = parent.clinical_guidance or ""
                child = (parent_guidance.rstrip() + "\n" + rule).strip() if parent_guidance else rule
                # Cap at 400 tokens
                tokens = self.tokenizer.encode(child)
                if len(tokens) > 400:
                    child = self.tokenizer.decode(tokens[:400], skip_special_tokens=True).strip()
                print(f"    Rule (append): {rule[:200]}")
                return child
            print("    WARNING: No rule extracted, keeping parent")
            return parent.clinical_guidance or ""

        # --- Variant: data_grounded ---
        if self.gepa_variant == "data_grounded":
            code_assoc = self._compute_code_associations()
            reflection_prompt = _REFLECTION_TEMPLATE_DATA_GROUNDED.format(
                current_guidance=parent.clinical_guidance or "(none yet)",
                code_associations=code_assoc,
                failing_traces=failing_traces,
            )
            gen_text = self._llm_generate_text(
                reflection_prompt, temperature=temperature,
                max_tokens=self.config.reflection_max_tokens,
            )
            guidance = self._parse_guidance(gen_text)
            if guidance:
                guidance = self._strip_format_lines(guidance)
                tokens = self.tokenizer.encode(guidance)
                if len(tokens) > 300:
                    guidance = self.tokenizer.decode(tokens[:300], skip_special_tokens=True).strip()
                if guidance and len(guidance.split()) >= 10:
                    print(f"    Guidance (data-grounded rewrite): {guidance[:200]}")
                    return guidance
            print("    WARNING: No guidance extracted (data_grounded), keeping parent")
            return parent.clinical_guidance or ""

        # --- Variant: focused (default) ---
        reflection_prompt = _REFLECTION_TEMPLATE_BASE.format(
            current_guidance=parent.clinical_guidance or "(none yet)",
            failing_traces=failing_traces,
        )

        gen_text = self._llm_generate_text(
            reflection_prompt, temperature=temperature,
            max_tokens=self.config.reflection_max_tokens,
        )

        # Extract <guidance> rewrite
        guidance = self._parse_guidance(gen_text)
        if guidance:
            guidance = self._strip_format_lines(guidance)
            tokens = self.tokenizer.encode(guidance)
            if len(tokens) > 300:
                guidance = self.tokenizer.decode(tokens[:300], skip_special_tokens=True).strip()
            if guidance and len(guidance.split()) >= 10:
                print(f"    Guidance (rewrite): {guidance[:200]}")
                return guidance

        # Fallback: try <hint> tags
        hint = self._parse_hint(gen_text)
        if hint:
            hint = self._strip_format_lines(hint)
            tokens = self.tokenizer.encode(hint)
            if len(tokens) > 80:
                hint = self.tokenizer.decode(tokens[:80], skip_special_tokens=True).strip()
            if hint:
                parent_guidance = parent.clinical_guidance or ""
                child = (parent_guidance.rstrip() + " " + hint).strip() if parent_guidance else hint
                tokens = self.tokenizer.encode(child)
                if len(tokens) > 300:
                    child = self.tokenizer.decode(tokens[:300], skip_special_tokens=True).strip()
                print(f"    Hint (append): {hint[:120]}")
                return child

        print("    WARNING: No guidance extracted, keeping parent")
        return parent.clinical_guidance or ""

    _FORMAT_PATTERNS = re.compile(
        r"^\s*("
        r"- Age\s+\d*[XY]*y\s+\d*[Z]*d\s*:|"
        r"EventType\s+Details|"
        r"OUTPUT FORMAT\b|"
        r"EventType is one of\b|"
        r"Diagnosis ICD-\d+ <code>|"
        r"Procedure ICD-\d+ <code>|"
        r"Drug <name>|"
        r"Lab <name>|"
        r"Vital <name>|"
        r"Example:\s*$"
        r").*$",
        re.MULTILINE | re.IGNORECASE,
    )

    def _strip_format_lines(self, text: str) -> str:
        """Remove format-related lines that the reflection model may have inserted."""
        cleaned = self._FORMAT_PATTERNS.sub("", text)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
        return cleaned if cleaned else text.strip()

    # Patterns that indicate garbage/corrupted hint output
    _GARBAGE_HINT_PATTERNS = re.compile(
        r"(?:"
        r"instruction\)\s*$|"           # "instruction)" prefix
        r"^\s*[\"\']|"                  # starts with quotes
        r"</?(?:observation|hint|instruction)>|"  # leftover XML tags
        r"^\s*(?:Score|Scoring|Metric|AUC|F1)\b|"  # metric references
        r"- Age \d+y \d+d:|"            # format template echo
        r"^(?:ICD-10|ICD-9|Diagnosis)\s+[A-Z]\d"  # specific code prescription
        r")",
        re.IGNORECASE | re.MULTILINE,
    )

    def _parse_guidance(self, text: str) -> str | None:
        """Extract full clinical guidance rewrite from reflection output.

        Looks for <guidance>...</guidance> tags. If no closing tag, takes
        all text after <guidance> (common with local models that continue
        after the opening tag from the prompt).
        """
        obs_match = re.search(r"<observation>\s*(.*?)\s*</observation>", text, re.DOTALL)
        if obs_match:
            print(f"    Observation: {obs_match.group(1).strip()[:200]}")

        # Try closed tags first
        match = re.search(r"<guidance>\s*(.*?)\s*</guidance>", text, re.DOTALL)
        if not match:
            # Fallback: take everything after <guidance> tag
            match = re.search(r"<guidance>\s*(.*)", text, re.DOTALL)
        if match:
            guidance = match.group(1).strip()
            # Remove trailing </guidance> if present
            guidance = re.sub(r"\s*</guidance>\s*$", "", guidance).strip()
            # Anti-hallucination: strip parenthetical descriptions of ICD codes
            # e.g., "ICD-9 615 (electrolyte disorders)" → "ICD-9 615"
            #       "I25 (cardiac)" → "I25"
            guidance = self._strip_icd_descriptions(guidance)
            if guidance:
                if self._GARBAGE_HINT_PATTERNS.search(guidance):
                    print(f"    WARNING: Guidance rejected (garbage pattern): {guidance[:100]}")
                    return None
                if len(guidance.split()) < 10:
                    print(f"    WARNING: Guidance rejected (too short): {guidance}")
                    return None
                return guidance
        return None

    @staticmethod
    def _strip_icd_descriptions(text: str) -> str:
        """Strip parenthetical descriptions following ICD codes.

        Removes patterns like:
          "ICD-9 615 (electrolyte disorders)" → "ICD-9 615"
          "I25 (cardiac)" → "I25"
          "E11 (diabetes)" → "E11"
        Preserves parentheticals that don't follow ICD codes.
        """
        # Match: ICD code (with or without "ICD-X" prefix) followed by ( ... )
        # ICD code patterns: I25, E11, K70, ICD-9 615, ICD-10 N18, etc.
        pattern = re.compile(
            r"((?:ICD[-\s]?\d+\s+)?[A-Z]\d{1,4}(?:\.\d+)?|(?:ICD[-\s]?\d+\s+)?\d{3,4}(?:\.\d+)?)"
            r"\s*\([^)]*\)",
        )
        result = pattern.sub(r"\1", text)
        return result.strip()

    @staticmethod
    def _strip_specific_codes(text: str) -> str:
        """Remove specific ICD code mentions from broad-variant guidance.

        The "broad" variant explicitly forbids listing specific codes. This
        post-processor strips them in case the reflection model emits any
        despite the instructions.

        Removes patterns like:
          "predict N18" → "predict"
          "watch for I48" → "watch for"
          "from N17, N18, N19" → "from"
          "code E11.9" → "code"
          "ICD-10 K70" → ""
        Preserves chapter-letter mentions like "I-chapter" or "N-chapter".
        """
        # First strip ICD-X prefix forms
        text = re.sub(r"\bICD[-\s]?\d{1,2}\s+[A-Z]?\d{1,4}(?:\.\d+)?\b", "", text)
        # Then strip bare ICD codes (single uppercase letter + 2-4 digits, optional decimal)
        # Avoid matching things like "I-chapter" by requiring digits right after the letter
        text = re.sub(r"\b[A-Z]\d{1,4}(?:\.\d+)?\b", "", text)
        # Strip purely numeric ICD-9-style codes (3-4 digits, optional decimal)
        text = re.sub(r"\b\d{3,4}\.\d+\b", "", text)
        # Clean up resulting punctuation: orphan commas, "from , ,", double spaces
        text = re.sub(r"\s*,(\s*,)+", ",", text)
        text = re.sub(r"[,]\s*([.;:)])", r"\1", text)
        text = re.sub(r"\(\s*[,\s]*\)", "", text)
        text = re.sub(r"\s{2,}", " ", text)
        text = re.sub(r"\s+([.,;:])", r"\1", text)
        return text.strip()

    def _parse_hint(self, text: str) -> str | None:
        """Extract a short clinical hint from reflection output.

        Returns None if no valid hint found or hint contains garbage patterns.
        """
        obs_match = re.search(r"<observation>\s*(.*?)\s*</observation>", text, re.DOTALL)
        if obs_match:
            print(f"    Observation: {obs_match.group(1).strip()[:200]}")

        # Try <hint> tags first
        match = re.search(r"<hint>\s*(.*?)\s*</hint>", text, re.DOTALL)
        if match:
            hint = match.group(1).strip()
            if hint:
                # Validate: reject garbage hints
                if self._GARBAGE_HINT_PATTERNS.search(hint):
                    print(f"    WARNING: Hint rejected (garbage pattern detected): {hint[:100]}")
                    return None
                # Reject empty or trivially short hints
                if len(hint.split()) < 5:
                    print(f"    WARNING: Hint rejected (too short): {hint}")
                    return None
                return hint

        # Fallback: try <instruction> tags (in case model uses old format)
        match = re.search(r"<instruction>\s*(.*?)\s*</instruction>", text, re.DOTALL)
        if match:
            hint = match.group(1).strip()
            if hint and not self._GARBAGE_HINT_PATTERNS.search(hint) and len(hint.split()) >= 5:
                return hint

        return None

    def _parse_instruction(self, text: str) -> str:
        """Extract instruction from between tags, strip any format text, truncate.

        The evolved instruction should contain ONLY clinical strategy — the fixed
        FORMAT_BLOCK is appended at evaluation time.  If the reflection model
        regenerated format lines we strip them here so they cannot conflict.
        """
        # Extract and log observation (for interpretability)
        obs_match = re.search(r"<observation>\s*(.*?)\s*</observation>", text, re.DOTALL)
        if obs_match:
            print(f"    Observation: {obs_match.group(1).strip()[:200]}")

        # Try <hint> first (new format), then <instruction> (old format)
        match = (
            re.search(r"<hint>\s*(.*?)\s*</hint>", text, re.DOTALL)
            or re.search(r"<instruction>\s*(.*?)\s*</instruction>", text, re.DOTALL)
        )
        if match:
            instruction = match.group(1).strip()
        else:
            match = re.search(r"<(?:hint|instruction)>\s*(.*)", text, re.DOTALL)
            if match:
                instruction = match.group(1).strip()
            else:
                # No tags found — strip observation block if present, take remainder
                cleaned = re.sub(
                    r"<observation>.*?</observation>\s*", "", text, flags=re.DOTALL
                ).strip()
                # Also strip bare "I notice that..." preamble (observation without tags)
                cleaned = re.sub(
                    r"^I notice that\b.*?(?:\.|$)\s*", "", cleaned, flags=re.DOTALL
                ).strip()
                instruction = cleaned if cleaned else text.strip()

        # Strip leading non-alphabetic junk (e.g. '"). -' from template echo)
        instruction = re.sub(r'^[^a-zA-Z]+', '', instruction).strip()

        # Keep original for safeguard comparison
        original_instruction = instruction

        # Strip format lines the reflection model may have regenerated
        instruction = self._strip_format_lines(instruction)

        # Safeguard: if stripping results in empty string, keep original
        if not instruction and original_instruction:
            print("    WARNING: format stripping emptied instruction, keeping original")
            instruction = original_instruction

        # Truncate strategy to 250 tokens
        tokens = self.tokenizer.encode(instruction)
        if len(tokens) > 250:
            instruction = self.tokenizer.decode(tokens[:250], skip_special_tokens=True).strip()

        return instruction

    def _edit_distance_ratio(self, a: str, b: str) -> float:
        if not a and not b:
            return 0.0
        max_len = max(len(a), len(b))
        if max_len == 0:
            return 0.0
        min_len = min(len(a), len(b))
        diffs = sum(1 for i in range(min_len) if a[i] != b[i])
        diffs += abs(len(a) - len(b))
        return diffs / max_len

    def compute_pareto_frontier(self) -> list[TrajectoryPromptCandidate]:
        """Compute per-instance Pareto frontier (GEPA Algorithm 2 — proper version).

        Spec (Agrawal et al. 2026, Algorithm 2):
            1. For each task instance i: s*[i] = max_k S[k][i]
            2. P*[i] = {candidates achieving s*[i] on instance i}
            3. C = unique candidates in union of P*[i]
            4. Remove dominated candidates from C → ̂C
            5. f[σ] = number of i where σ ∈ P*[i] (for sampling)

        Uses RAW per-instance scores (not binarized at any threshold). Each
        candidate stays in the frontier as long as it is the best (or tied)
        on at least one instance — even if its average is mediocre.
        """
        if len(self.population) <= 1:
            return list(self.population)

        all_patients = set()
        for c in self.population:
            all_patients.update(c.per_patient_rewards.keys())
        all_patients = sorted(all_patients)

        if not all_patients:
            return list(self.population)

        EPS = 1e-9

        # Step 1: per-instance max score across population
        s_star = {}
        for p in all_patients:
            s_star[p] = max(c.per_patient_rewards.get(p, 0.0) for c in self.population)

        # Step 2-3: candidates that achieve max on ≥1 instance
        candidates_on_frontier = []
        for c in self.population:
            for p in all_patients:
                if c.per_patient_rewards.get(p, 0.0) >= s_star[p] - EPS:
                    candidates_on_frontier.append(c)
                    break

        if len(candidates_on_frontier) <= 1:
            return candidates_on_frontier or list(self.population)

        # Step 4: remove dominated. A candidate σ is dominated if there exists
        # another candidate σ' such that σ'.scores >= σ.scores on all instances
        # AND strictly greater on at least one instance.
        not_dominated = []
        for i, c in enumerate(candidates_on_frontier):
            is_dominated = False
            for j, other in enumerate(candidates_on_frontier):
                if i == j:
                    continue
                ge_all = True
                gt_some = False
                for p in all_patients:
                    cs = c.per_patient_rewards.get(p, 0.0)
                    os = other.per_patient_rewards.get(p, 0.0)
                    if os < cs - EPS:
                        ge_all = False
                        break
                    if os > cs + EPS:
                        gt_some = True
                if ge_all and gt_some:
                    is_dominated = True
                    break
            if not is_dominated:
                not_dominated.append(c)

        return not_dominated if not_dominated else candidates_on_frontier

    def select_parent(self) -> TrajectoryPromptCandidate:
        """Select parent via Pareto-based stochastic sampling (GEPA Algorithm 2).

        Sampling weight f[σ] = number of task instances where σ achieves the
        per-instance maximum score across the WHOLE population (not just the
        frontier — this is what the spec says). Ties are split among all
        achievers, so a candidate that ties on many instances gets a higher
        sampling weight.
        """
        frontier = self.compute_pareto_frontier()
        if len(frontier) == 1:
            return frontier[0]

        # Use the WHOLE population to compute per-instance max (s*[i]),
        # then count for each frontier candidate how many instances it
        # achieves that max on. This is f[σ] in Algorithm 2.
        all_patients = set()
        for c in self.population:
            all_patients.update(c.per_patient_rewards.keys())
        if not all_patients:
            return frontier[self.rng.integers(0, len(frontier))]

        EPS = 1e-9
        s_star = {}
        for p in all_patients:
            s_star[p] = max(c.per_patient_rewards.get(p, 0.0) for c in self.population)

        lead_counts = [0] * len(frontier)
        for p in all_patients:
            for i, c in enumerate(frontier):
                if c.per_patient_rewards.get(p, 0.0) >= s_star[p] - EPS:
                    lead_counts[i] += 1  # tied achievers each get a lead count

        total = sum(lead_counts)
        if total == 0:
            return frontier[self.rng.integers(0, len(frontier))]
        probs = [c / total for c in lead_counts]
        idx = self.rng.choice(len(frontier), p=probs)
        return frontier[idx]

    def _prune_population(self):
        while len(self.population) > self.config.population_size:
            frontier = self.compute_pareto_frontier()
            frontier_ids = {c.candidate_id for c in frontier}
            non_frontier = [c for c in self.population if c.candidate_id not in frontier_ids]
            if not non_frontier:
                self.population.sort(key=lambda c: c.val_metrics.get("mean_reward", 0), reverse=True)
                self.population.pop()
            else:
                worst = min(non_frontier, key=lambda c: c.val_metrics.get("mean_reward", 0))
                self.population.remove(worst)

    def initialize_seeds(self, val_sample=None):
        """Evaluate seed prompts and populate initial population.

        If fewer than 20 valid val records are available, GEPA evolution
        is unreliable — the caller should use the best seed and skip mutations.
        """
        if val_sample is None:
            val_sample = self._sample_patients(self.val_patients, self.config.val_batch_size)
        self._val_sample = val_sample

        # Check minimum val sample size for reliable evaluation
        if len(val_sample) < 20:
            print(f"  [GEPA] WARNING: Only {len(val_sample)} val patients available "
                  f"(minimum 20 recommended). GEPA mutations may be unreliable.")
            self._too_few_val = True
        else:
            self._too_few_val = False

        # ── ifthen (proposal 2): 4 rule-oriented seeds + EMPTY rule set ──
        if self.gepa_variant == "ifthen":
            from data.prompt_ifthen import IFTHEN_SEED_INSTRUCTIONS, GEPA_SEED_GUIDANCE_IFTHEN
            print(f"  [GEPA] ifthen mode: {len(IFTHEN_SEED_INSTRUCTIONS)} seeds, empty rule set, "
                  f"grammar-validated mutations")
            for i, (seed_label, seed_instr) in enumerate(IFTHEN_SEED_INSTRUCTIONS):
                seed = TrajectoryPromptCandidate(
                    instruction=seed_instr,
                    generation=0,
                    clinical_guidance=GEPA_SEED_GUIDANCE_IFTHEN,
                    mutation_log=f"Seed (ifthen): {seed_label}",
                )
                seed_metrics = self.evaluate_candidate(seed, val_sample)
                seed.val_metrics = {k: v for k, v in seed_metrics.items() if k != "per_patient"}
                seed.per_patient_rewards = seed_metrics["per_patient"]
                self.population.append(seed)
                print(f"\n  [SEED {i+1}/{len(IFTHEN_SEED_INSTRUCTIONS)} {seed_label}] "
                      f"fitness={seed_metrics['mean_reward']:.3f} "
                      f"hit_rate={seed_metrics.get('hit_rate', 0):.3f}")
            return

        # ── v26: 4 distinct instruction seeds (B/E/F/empty) + minimal guidance ──
        if getattr(self.traj_config, 'use_v26_seeds', False):
            from data.prompt_v26 import V26_SEED_INSTRUCTIONS, GEPA_SEED_GUIDANCE_V26
            print(f"  [GEPA] v26 mode: {len(V26_SEED_INSTRUCTIONS)} distinct seeds, minimal guidance")
            for i, (seed_label, seed_instr) in enumerate(V26_SEED_INSTRUCTIONS):
                seed = TrajectoryPromptCandidate(
                    instruction=seed_instr,
                    generation=0,
                    clinical_guidance=GEPA_SEED_GUIDANCE_V26,
                    mutation_log=f"Seed (v26): {seed_label}",
                )
                seed_metrics = self.evaluate_candidate(seed, val_sample)
                seed.val_metrics = {k: v for k, v in seed_metrics.items() if k != "per_patient"}
                seed.per_patient_rewards = seed_metrics["per_patient"]
                self.population.append(seed)
                print(f"\n  [SEED {i+1}/{len(V26_SEED_INSTRUCTIONS)} {seed_label}] "
                      f"fitness={seed_metrics['mean_reward']:.3f} "
                      f"hit_rate={seed_metrics.get('hit_rate', 0):.3f} "
                      f"hier_f1={seed_metrics.get('hier_f1', 0):.3f} "
                      f"code_f1={seed_metrics['code_f1']:.3f} "
                      f"parse={seed_metrics['parse_rate']:.3f}")
            return

        # ── v23: minimal instruction + multi-seed guidance population ──
        # Bypasses the v22 path entirely. Each seed is one isolated principle.
        if getattr(self.traj_config, 'use_v23_multi_seeds', False):
            from data.prompt_v23_multi import (
                MINIMAL_INSTRUCTION_V23, GEPA_SEEDS_V23,
            )
            print(f"  [GEPA] v23 multi-seed mode: {len(GEPA_SEEDS_V23)} guidance seeds, "
                  f"single minimal instruction")
            for i, (seed_label, seed_guid) in enumerate(GEPA_SEEDS_V23):
                seed = TrajectoryPromptCandidate(
                    instruction=MINIMAL_INSTRUCTION_V23,
                    generation=0,
                    clinical_guidance=seed_guid,
                    mutation_log=f"Seed (v23): {seed_label}",
                )
                seed_metrics = self.evaluate_candidate(seed, val_sample)
                seed.val_metrics = {k: v for k, v in seed_metrics.items() if k != "per_patient"}
                seed.per_patient_rewards = seed_metrics["per_patient"]
                self.population.append(seed)
                print(f"\n  [SEED {i+1}/{len(GEPA_SEEDS_V23)} {seed_label}] "
                      f"fitness={seed_metrics['mean_reward']:.3f} "
                      f"hit_rate={seed_metrics.get('hit_rate', 0):.3f} "
                      f"hier_f1={seed_metrics.get('hier_f1', 0):.3f} "
                      f"code_f1={seed_metrics['code_f1']:.3f} "
                      f"parse={seed_metrics['parse_rate']:.3f}")
            return

        # Generate deterministic cohort-specific clinical guidance for seeds
        # (skipped when evolve_cohort_guidance is False — per-patient chapters replace it)
        if getattr(self.traj_config, 'evolve_cohort_guidance', True):
            seed_guidance = self._generate_seed_guidance()
            if seed_guidance:
                print(f"  [GEPA] Seed guidance: {seed_guidance[:150]}...")
        else:
            seed_guidance = ""
            print("  [GEPA] Cohort guidance disabled (evolve_cohort_guidance=False)")

        seeds = list(SEED_PROMPTS_TRAJECTORY)

        for i, (seed_text, seed_label) in enumerate(zip(seeds, SEED_LABELS)):
            seed = TrajectoryPromptCandidate(
                instruction=seed_text,
                generation=0,
                clinical_guidance=seed_guidance,
                mutation_log=f"Seed: {seed_label}",
            )
            seed_metrics = self.evaluate_candidate(seed, val_sample)
            seed.val_metrics = {k: v for k, v in seed_metrics.items() if k != "per_patient"}
            seed.per_patient_rewards = seed_metrics["per_patient"]
            self.population.append(seed)

            print(f"\n  [SEED {i+1}/{len(SEED_PROMPTS_TRAJECTORY)} {seed_label}] "
                  f"fitness={seed_metrics['mean_reward']:.3f} "
                  f"type_f1={seed_metrics['type_f1']:.3f} "
                  f"code_f1={seed_metrics['code_f1']:.3f} "
                  f"graded={seed_metrics['graded_match']:.3f} "
                  f"parse={seed_metrics['parse_rate']:.3f}")

    def _preflight_parse_check(
        self, candidate: TrajectoryPromptCandidate, n_patients: int = 12,
    ) -> float:
        """Quick parse-rate check on a random sample before full evaluation.

        Evaluates the candidate on `n_patients` randomly sampled from the val set.
        Returns parse rate (0.0–1.0).  Costs ~30s instead of ~230s for full batch.
        """
        preflight_patients = self._sample_patients(self._val_sample, n_patients)
        result = self.evaluate_candidate(candidate, preflight_patients)
        return result["parse_rate"]

    def _system_aware_merge(
        self,
        parent_a: TrajectoryPromptCandidate,
        parent_b: TrajectoryPromptCandidate,
        temperature: float = 0.7,
    ) -> str:
        """GEPA paper Appendix D.1: System Aware Merge.

        Combines two parents from the Pareto frontier into a single child by
        asking Claude to synthesize their clinical_guidances. Each parent has
        evolved its module along a different trajectory; the merge picks the
        strengths of both.

        Returns the merged clinical_guidance text. If merging fails, returns
        parent_a's guidance.
        """
        a_text = (parent_a.clinical_guidance or "").strip()
        b_text = (parent_b.clinical_guidance or "").strip()
        if not a_text or not b_text:
            return a_text or b_text

        merge_prompt = f"""You are merging two clinical reasoning strategies into a single coherent strategy.

Both strategies were evolved by reflection on a diagnosis-prediction model that predicts the next 3 ICD-10 diagnoses for a MIMIC-IV inpatient. Each strategy is the output of a different evolution trajectory. Your job is to combine their distinct strengths into one strategy that is no longer than ~250 words.

## Strategy A (val fitness {parent_a.val_metrics.get('mean_reward', 0):.3f})
{a_text}

## Strategy B (val fitness {parent_b.val_metrics.get('mean_reward', 0):.3f})
{b_text}

## Your task
Write a single combined strategy that:
1. Preserves the most actionable guidance from EACH parent
2. Resolves any direct contradictions in favor of clinical specificity
3. Stays under ~250 words
4. Does NOT include parenthetical descriptions of ICD codes
5. Does NOT mention specific codes that don't appear in either parent
6. Reads as a single coherent clinical reasoning strategy, not a list of two voices

<guidance>
"""

        gen_text = self._llm_generate_text(
            merge_prompt, temperature=temperature,
            max_tokens=self.config.reflection_max_tokens,
        )
        merged = self._parse_guidance(gen_text)
        if merged and len(merged.split()) >= 10:
            merged = self._strip_format_lines(merged)
            tokens = self.tokenizer.encode(merged)
            if len(tokens) > 350:
                merged = self.tokenizer.decode(tokens[:350], skip_special_tokens=True).strip()
            return merged
        # Fallback: keep parent_a
        return a_text

    def _select_two_parents(self) -> tuple[TrajectoryPromptCandidate, TrajectoryPromptCandidate]:
        """Select two distinct parents from the Pareto frontier (for merge)."""
        frontier = self.compute_pareto_frontier()
        if len(frontier) < 2:
            # Fallback: top-2 from population by val fitness
            sorted_pop = sorted(
                self.population,
                key=lambda c: c.val_metrics.get('mean_reward', 0),
                reverse=True,
            )
            return sorted_pop[0], sorted_pop[1] if len(sorted_pop) > 1 else sorted_pop[0]
        # Two distinct samples
        a = self.select_parent()
        # Resample until we get a distinct one (or give up after 5 tries)
        for _ in range(5):
            b = self.select_parent()
            if b.candidate_id != a.candidate_id:
                return a, b
        # Fallback: just pick the top-fitness one in the frontier other than a
        others = [c for c in frontier if c.candidate_id != a.candidate_id]
        if others:
            return a, max(others, key=lambda c: c.val_metrics.get('mean_reward', 0))
        return a, a

    def evolve_step(self, iteration: int) -> dict:
        """Run one evolution iteration. Alternates mutation and merge if
        use_gepa_merge is enabled (merge on even iterations starting at 4)."""
        t0 = time.time()

        # Skip evolution if too few val patients for reliable fitness evaluation
        if getattr(self, '_too_few_val', False):
            print(f"  [{iteration:2d}/{self.config.num_iterations}] SKIPPED (too few val patients for reliable GEPA)")
            return {"iteration": iteration, "accepted": False, "skipped": True, "elapsed": 0.0}

        # Merge scheduling (matches official GEPA): only attempt merge after a
        # successful mutation in the previous iteration. This ensures fresh
        # diversity exists to combine, rather than merging the same candidates.
        last_accepted = getattr(self, '_last_iter_accepted', False)
        use_merge = (
            getattr(self.traj_config, 'use_gepa_merge', False)
            and last_accepted
            and len({c.candidate_id for c in self.population}) >= 2
        )

        if use_merge:
            parent_a, parent_b = self._select_two_parents()
            print(f"  [{iteration:2d}/{self.config.num_iterations}] MERGE: parents={parent_a.candidate_id}+{parent_b.candidate_id}")
            new_guidance = self._system_aware_merge(parent_a, parent_b)
            parent = parent_a  # treat parent_a as the lineage parent for ancestry / minibatch comparison
            train_batch = self._sample_patients(self.train_patients, self.config.train_batch_size)
            mutation_tag = f"merge({parent_a.candidate_id}+{parent_b.candidate_id})"
        else:
            parent = self.select_parent()
            train_batch = self._sample_patients(self.train_patients, self.config.train_batch_size)
            examples = self._generate_examples(parent, train_batch)

            # GEPA evolves clinical_guidance, not the instruction itself.
            new_guidance = None
            parent_guidance = parent.clinical_guidance or ""
            for retry in range(3):
                temp = self.config.reflection_temperature if retry == 0 else 0.9
                candidate_guidance = self.reflect_and_mutate(parent, examples, temperature=temp)
                if candidate_guidance != parent_guidance or retry == 2:
                    new_guidance = candidate_guidance
                    break
                print(f"    Retry {retry+1}: guidance unchanged, retrying")
            mutation_tag = f"evolved from {parent.candidate_id}"

        child = TrajectoryPromptCandidate(
            instruction=parent.instruction,  # instruction stays fixed
            clinical_guidance=new_guidance,
            generation=iteration,
            parent_id=parent.candidate_id,
            mutation_log=f"{parent.mutation_log} -> Gen{iteration}: {mutation_tag}",
        )

        # GEPA Algorithm 1, line 13-14: σ, σ' = avg score on M (BEFORE, AFTER)
        # Cheap minibatch comparison FIRST. Only candidates that improve on
        # the same minibatch get expensive Dpareto evaluation.
        child_train = self.evaluate_candidate(child, train_batch)
        child_reward = child_train["mean_reward"]
        child_parse = child_train["parse_rate"]

        # Evaluate parent on the same minibatch — paired comparison
        parent_train = self.evaluate_candidate(parent, train_batch)
        parent_train_reward = parent_train["mean_reward"]

        # Cheap minibatch acceptance check
        # Lateral move tolerance: accept ties (within 0.005) so we keep
        # exploring and don't get stuck on the same parent every iteration.
        LATERAL_MOVE_TOLERANCE = 0.005
        minibatch_passed = (
            child_reward >= parent_train_reward - LATERAL_MOVE_TOLERANCE
            and child_parse >= 0.5
        )

        if not minibatch_passed:
            # Reject without spending budget on val eval
            child_val_reward = float('nan')
            parent_val_reward = parent.val_metrics.get("mean_reward", 0)
            val_metrics = None
            accepted = False
        else:
            # Promoted: now do the expensive full Dpareto evaluation
            val_metrics = self.evaluate_candidate(child, self._val_sample)
            child_val_reward = val_metrics["mean_reward"]
            parent_val_reward = parent.val_metrics.get("mean_reward", 0)
            # Final acceptance: also require non-regression on val
            accepted = child_val_reward >= parent_val_reward - LATERAL_MOVE_TOLERANCE

        elapsed = time.time() - t0

        if accepted:
            child.val_metrics = {k: v for k, v in val_metrics.items() if k != "per_patient"}
            child.per_patient_rewards = val_metrics["per_patient"]
            self.population.append(child)
            self._prune_population()

        if accepted:
            status = "ACCEPTED"
        elif not minibatch_passed:
            status = "rejected (minibatch)"
        else:
            status = "rejected (val)"
        val_str = f"{child_val_reward:.3f}" if not minibatch_passed else f"{child_val_reward:.3f}"
        if not minibatch_passed:
            val_str = "skipped"
        print(
            f"  [{iteration:2d}/{self.config.num_iterations}] "
            f"parent={parent.candidate_id} "
            f"child_train={child_reward:.3f} (vs parent_train={parent_train_reward:.3f}) "
            f"child_val={val_str} parse={child_parse:.3f} "
            f"-> {status} ({elapsed:.1f}s)"
        )
        if accepted:
            print(
                f"    Val: fitness(hier_f1)={child.val_metrics['mean_reward']:.3f} "
                f"clin_grp_f1={child.val_metrics.get('clinical_group_f1', 0):.3f} "
                f"icd_ch_f1={child.val_metrics['icd_chapter_f1']:.3f} "
                f"code_f1={child.val_metrics['code_f1']:.3f} "
                f"parse={child.val_metrics['parse_rate']:.3f}"
            )
            print(f"    Instruction: {child.instruction[:100]}...")

        return {
            "iteration": iteration,
            "accepted": accepted,
            "child_reward": child_reward,
            "child_val_reward": child_val_reward,
            "child_parse": child_parse,
            "parent_val_reward": parent_val_reward,
            "child": child if accepted else None,
            "elapsed": elapsed,
        }

    def get_best(self) -> TrajectoryPromptCandidate:
        return max(self.population, key=lambda c: c.val_metrics.get("mean_reward", 0))

    def run(self) -> TrajectoryPromptCandidate:
        """Main GEPA evolution loop."""
        print(f"\n{'='*60}")
        print(f"GEPA Trajectory Prompt Evolution: {self.cohort_name}")
        print(f"  Iterations: {self.config.num_iterations}")
        print(f"  Population size: {self.config.population_size}")
        print(f"  Train patients: {len(self.train_patients)}")
        print(f"  Val patients: {len(self.val_patients)}")
        print(f"  n_predict: {self.traj_config.n_predict}")
        if getattr(self, 'checkpoint_dir', None):
            print(f"  Checkpoint dir: {self.checkpoint_dir}")
        print(f"{'='*60}")

        self.initialize_seeds()

        # Checkpoint after seed evaluation so even a 0-iter kill leaves artifacts
        self._maybe_checkpoint()

        best_val = max(c.val_metrics.get("mean_reward", 0) for c in self.population)
        stale = 0
        patience = getattr(self.config, 'early_stop_patience', 3)

        self._last_iter_accepted = False  # for merge scheduling (official GEPA pattern)

        for iteration in range(1, self.config.num_iterations + 1):
            result = self.evolve_step(iteration)
            self._last_iter_accepted = result["accepted"]
            if result["accepted"]:
                current_best = max(c.val_metrics.get("mean_reward", 0) for c in self.population)
                if current_best > best_val + 0.005:
                    best_val = current_best
                    stale = 0
                else:
                    stale += 1
                # Checkpoint after every accepted mutation (cheap, defensive)
                self._maybe_checkpoint()
            else:
                stale += 1
            if stale >= patience:
                print(f"  [GEPA] Early stop at iter {iteration} (no improvement for {stale} iters)")
                break

        best = self.get_best()
        print(f"\n  [BEST] id={best.candidate_id} gen={best.generation} "
              f"reward={best.val_metrics.get('mean_reward', 0):.3f}")
        print(f"  Instruction: {best.instruction}")
        if best.clinical_guidance:
            print(f"  Clinical guidance: {best.clinical_guidance[:200]}")

        return best

    def set_checkpoint_dir(self, path):
        """Set the directory where _maybe_checkpoint() will write intermediate
        artifacts after every accepted mutation. If unset, checkpointing is a
        no-op (preserves prior behaviour for callers that don't opt in)."""
        self.checkpoint_dir = Path(path) if path is not None else None

    def _maybe_checkpoint(self):
        """If a checkpoint dir is set, write the current best instruction +
        guidance + full gepa_results.json. Cheap (~ms) and defensive against
        SLURM walltime kills."""
        cdir = getattr(self, 'checkpoint_dir', None)
        if cdir is None or not self.population:
            return
        try:
            cdir.mkdir(parents=True, exist_ok=True)
            best = self.get_best()
            # Write the format-block-appended instruction so eval can load it directly
            dx_only = self.event_types and set(self.event_types) == {"diagnosis"}
            fmt_block = FORMAT_BLOCK_DX_ONLY if dx_only else FORMAT_BLOCK
            full_instruction = best.instruction.format(
                n_predict=self.traj_config.n_predict
            ) + fmt_block
            (cdir / "instruction_full.txt").write_text(full_instruction)
            (cdir / "instruction.txt").write_text(best.instruction)
            (cdir / "clinical_guidance.txt").write_text(best.clinical_guidance or "")
            self.save_results(best, cdir / "gepa_results.json")
        except Exception as e:
            print(f"  [GEPA] WARNING: checkpoint failed ({e}), continuing")

    def save_results(self, best: TrajectoryPromptCandidate, output_path: Path):
        """Save all candidates and metrics."""
        output_path.parent.mkdir(parents=True, exist_ok=True)

        results = {
            "best_candidate_id": best.candidate_id,
            "best_instruction": best.instruction,
            "best_clinical_guidance": best.clinical_guidance,
            "best_metrics": best.val_metrics,
            "cohort": self.cohort_name,
            "num_iterations": self.config.num_iterations,
            "population_size": len(self.population),
            "candidates": [],
        }

        for c in self.population:
            results["candidates"].append({
                "candidate_id": c.candidate_id,
                "generation": c.generation,
                "parent_id": c.parent_id,
                "instruction": c.instruction,
                "clinical_guidance": c.clinical_guidance,
                "val_metrics": c.val_metrics,
                "mutation_log": c.mutation_log,
            })

        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"  GEPA results saved to {output_path}")
