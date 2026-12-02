"""Standardized event format + serialization for distributional trajectory evaluation.

Defines the common representation both Delphi and TinyLoRA/Qwen produce,
so the metrics module can compare them without model-specific code.
"""

import json
from dataclasses import dataclass, field, asdict
from typing import Optional


def get_icd_chapter(code: str) -> str:
    """Get ICD-10 chapter letter from code. Returns '' for non-ICD-10 or empty codes."""
    if code and code[0].isalpha():
        return code[0].upper()
    return ""


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class StandardEvent:
    """A single clinical event in standardized format."""
    age_days: int
    event_type: str       # "diagnosis", "procedure", "drug", "lab", "vital", "special"
    event_code: str       # ICD code, drug name, lab name, etc.
    icd_version: str = ""  # "9" or "10" for diagnoses/procedures
    icd_chapter: str = ""  # First letter of ICD-10 code (populated at conversion)
    drug_class: str = ""   # Therapeutic class (populated at conversion)
    clinical_group: str = ""  # Clinical action group (e.g., "Acute Cardiac")
    ccsr_body_system: str = ""  # AHRQ CCSR body system (e.g., "CIR", "END")
    raw_label: str = ""    # Original label string
    value: Optional[float] = None  # Continuous value for labs/vitals


@dataclass
class PatientPrediction:
    """Predicted vs ground-truth future trajectory for one patient."""
    patient_idx: int
    cutoff_idx: int
    cutoff_fraction: float
    n_history_events: int
    n_future_events: int
    predicted: list        # list[StandardEvent]
    ground_truth: list     # list[StandardEvent]
    cohort: str = ""
    history_dx_codes: list = field(default_factory=list)  # 3-char ICD-10 dx codes before cutoff


@dataclass
class EvalRun:
    """Full evaluation run: model + data + all patient predictions."""
    model_name: str
    model_variant: str
    data_dir: str
    n_predict: int
    cutoff_fractions: list
    cohort_method: str
    seed: int
    timestamp: str
    patients: list         # list[PatientPrediction]
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------

def save_eval_run(run: EvalRun, path: str):
    """Serialize EvalRun to JSON via dataclasses.asdict."""
    d = asdict(run)
    with open(path, "w") as f:
        json.dump(d, f, indent=2)
    print(f"Saved EvalRun ({len(run.patients)} patients) to {path}")


def load_eval_run(path: str) -> EvalRun:
    """Deserialize EvalRun from JSON back to dataclasses."""
    with open(path) as f:
        d = json.load(f)
    patients = []
    for p in d.pop("patients"):
        p["predicted"] = [StandardEvent(**e) for e in p["predicted"]]
        p["ground_truth"] = [StandardEvent(**e) for e in p["ground_truth"]]
        patients.append(PatientPrediction(**p))
    return EvalRun(patients=patients, **d)
