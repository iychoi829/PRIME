"""Convert MIMIC binary data (Delphi format) to structured text prompts for LLM input."""

import sys
import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional

# Add Delphi to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "delphi"))
from utils import get_p2i

DELPHI_DATA_DIR = Path(os.environ.get("PRIME_RAW_DELPHI_DIR", "work/data/mimic_delphi"))

# ICD-10 chapter descriptions (first letter -> chapter name)
ICD10_CHAPTERS = {
    "A": "Infectious diseases",
    "B": "Infectious diseases",
    "C": "Neoplasms",
    "D": "Blood diseases / Neoplasms",
    "E": "Endocrine/metabolic",
    "F": "Mental/behavioral",
    "G": "Nervous system",
    "H": "Eye/Ear",
    "I": "Circulatory system",
    "J": "Respiratory system",
    "K": "Digestive system",
    "L": "Skin",
    "M": "Musculoskeletal",
    "N": "Genitourinary",
    "O": "Pregnancy",
    "P": "Perinatal",
    "Q": "Congenital",
    "R": "Abnormal findings",
    "S": "Injury",
    "T": "Injury/poisoning",
    "U": "Special codes",
    "V": "External causes",
    "W": "External causes",
    "X": "External causes",
    "Y": "External causes",
    "Z": "Health services",
}


def load_labels(data_dir: Path = DELPHI_DATA_DIR) -> list[str]:
    """Load labels.csv and return list of event names indexed by token_id."""
    labels_path = data_dir / "labels.csv"
    df = pd.read_csv(labels_path)
    return df["event_name"].tolist()


def load_meta(data_dir: Path = DELPHI_DATA_DIR) -> dict:
    """Load meta.json."""
    with open(data_dir / "meta.json") as f:
        return json.load(f)


def load_binary_data(split: str = "train", data_dir: Path = DELPHI_DATA_DIR) -> np.ndarray:
    """Load train.bin or val.bin as memmap array of shape (N, 3) with dtype uint32.
    Columns: [patient_id, age_days, token_id].
    """
    path = data_dir / f"{split}.bin"
    data = np.memmap(str(path), dtype=np.uint32, mode="r").reshape(-1, 3)
    return data


def _strip_delphi_prefix(label: str) -> str:
    """Strip Delphi category prefix (obs_, tx_, demo_) from a label."""
    for prefix in ("obs_", "tx_", "demo_"):
        if label.startswith(prefix):
            return label[len(prefix):]
    return label


def parse_event_label(label: str) -> dict:
    """Parse a Delphi event label into structured components.

    Handles the Delphi two-level prefix convention (obs_dx_10_I25, tx_drug_Furosemide, etc.).

    Examples:
        'obs_dx_10_I25' -> {'type': 'diagnosis', 'version': '10', 'code': 'I25', 'raw': ...}
        'tx_proc_9_549' -> {'type': 'procedure', 'version': '9', 'code': '549', 'raw': ...}
        'tx_drug_Furosemide' -> {'type': 'drug', 'name': 'Furosemide', 'raw': ...}
        'obs_lab_albumin' -> {'type': 'lab', 'name': 'albumin', 'raw': ...}
        'obs_vital_hr' -> {'type': 'vital', 'name': 'hr', 'raw': ...}
    """
    if label in ("Padding", "No event"):
        return {"type": "special", "raw": label}

    inner = _strip_delphi_prefix(label)

    if inner.startswith("dx_"):
        parts = inner.split("_", 2)
        return {"type": "diagnosis", "version": parts[1], "code": parts[2], "raw": label}
    elif inner.startswith("proc_"):
        parts = inner.split("_", 2)
        return {"type": "procedure", "version": parts[1], "code": parts[2], "raw": label}
    elif inner.startswith("drug_"):
        name = inner[5:]  # everything after 'drug_'
        return {"type": "drug", "name": name, "raw": label}
    elif inner.startswith("lab_"):
        name = inner[4:]  # everything after 'lab_'
        return {"type": "lab", "name": name, "raw": label}
    elif inner.startswith("vital_"):
        name = inner[6:]  # everything after 'vital_'
        return {"type": "vital", "name": name, "raw": label}
    else:
        return {"type": "unknown", "raw": label}


def format_event(label: str) -> str:
    """Convert a Delphi label to human-readable text for LLM prompts."""
    parsed = parse_event_label(label)
    etype = parsed["type"]

    if etype == "diagnosis":
        code = parsed["code"]
        version = parsed["version"]
        chapter_letter = code[0] if code and code[0].isalpha() else ""
        chapter_desc = ICD10_CHAPTERS.get(chapter_letter, "")
        if version == "10":
            desc = f" ({chapter_desc})" if chapter_desc else ""
            return f"Diagnosis ICD-10 {code}{desc}"
        else:
            return f"Diagnosis ICD-9 {code}"
    elif etype == "procedure":
        return f"Procedure ICD-{parsed['version']} {parsed['code']}"
    elif etype == "drug":
        return f"Drug {parsed['name']}"
    elif etype == "lab":
        return f"Lab {parsed['name']}"
    elif etype == "vital":
        return f"Vital {parsed['name']}"
    elif etype == "special":
        return parsed["raw"]
    else:
        return parsed["raw"]


def format_event_short(label: str) -> str:
    """Short format for event codes (used as generation target)."""
    parsed = parse_event_label(label)
    etype = parsed["type"]
    if etype == "diagnosis":
        return f"Diagnosis ICD-{parsed['version']} {parsed['code']}"
    elif etype == "procedure":
        return f"Procedure ICD-{parsed['version']} {parsed['code']}"
    elif etype == "drug":
        return f"Drug {parsed['name']}"
    elif etype == "lab":
        return f"Lab {parsed['name']}"
    elif etype == "vital":
        return f"Vital {parsed['name']}"
    return parsed["raw"]


def age_days_to_str(age_days: int) -> str:
    """Convert age in days to a readable string like '45y 120d'."""
    years = age_days // 365
    days = age_days % 365
    return f"{years}y {days}d"


def patient_events_to_text(
    patient_data: np.ndarray,
    labels: list[str],
    max_events: int = 200,
    event_types: set[str] | None = None,
) -> str:
    """Convert a patient's event array to a structured text prompt.

    Args:
        patient_data: Array of shape (n_events, 3) with columns [patient_id, age_days, token_id].
        labels: List of event names indexed by token_id.
        max_events: Maximum number of events to include (keeps most recent if exceeded).
        event_types: If set, only include events of these types (e.g. {"diagnosis", "drug", "lab", "vital"}).
                     None means include all event types.

    Returns:
        Formatted text prompt string.
    """
    # Truncate to most recent events if too long
    if len(patient_data) > max_events:
        patient_data = patient_data[-max_events:]

    lines = []
    prev_age = None
    day_events = []

    for row in patient_data:
        age_days = int(row[1])
        token_id = int(row[2])

        if token_id < 0 or token_id >= len(labels):
            continue
        label = labels[token_id]
        if label in ("Padding", "No event"):
            continue

        # Filter by event type if specified
        if event_types is not None:
            parsed = parse_event_label(label)
            if parsed["type"] not in event_types:
                continue

        event_text = format_event(label)
        age_str = age_days_to_str(age_days)

        # Group co-occurring events (same day)
        if prev_age is not None and age_days == prev_age:
            day_events.append(event_text)
        else:
            # Flush previous day's events
            if day_events:
                for evt in day_events:
                    lines.append(f"- Age {prev_age_str}: {evt}")
            day_events = [event_text]
            prev_age = age_days
            prev_age_str = age_str

    # Flush last day
    if day_events:
        for evt in day_events:
            lines.append(f"- Age {prev_age_str}: {evt}")

    return "Patient history:\n" + "\n".join(lines)


def build_prompt_completion_pair(
    patient_data: np.ndarray,
    labels: list[str],
    cutoff_idx: int,
    max_events: int = 200,
) -> tuple[str, str, str]:
    """Build a (prompt, target_short, target_label) tuple for GRPO training.

    Args:
        patient_data: Full patient event array, shape (n_events, 3).
        labels: Event name list.
        cutoff_idx: Index into patient_data; events[:cutoff_idx] form the prompt,
                     event[cutoff_idx] is the target next event.
        max_events: Max events in the prompt history.

    Returns:
        (prompt_text, target_short, target_label) where target_label is the raw label string.
    """
    if cutoff_idx < 1 or cutoff_idx >= len(patient_data):
        raise ValueError(f"cutoff_idx {cutoff_idx} out of range for patient with {len(patient_data)} events")

    history = patient_data[:cutoff_idx]
    next_event = patient_data[cutoff_idx]

    prompt = patient_events_to_text(history, labels, max_events=max_events)
    prompt += (
        "\n\nWhat is the patient's next medical event? "
        "Answer with ONLY one line in one of these formats:\n"
        "Diagnosis ICD-10 <code>\n"
        "Diagnosis ICD-9 <code>\n"
        "Procedure ICD-10 <code>\n"
        "Procedure ICD-9 <code>\n"
        "Drug <name>"
    )

    target_token_id = int(next_event[2])
    target_label = labels[target_token_id]
    target_short = format_event_short(target_label)

    return prompt, target_short, target_label


DEFAULT_MORTALITY_INSTRUCTION = (
    "You will be shown a patient's medical history. "
    "Based on this history, predict whether the patient will die "
    "within 1 year of their last recorded event. "
    "Answer with only Yes or No."
)

DEFAULT_MORTALITY_PROB_INSTRUCTION = (
    "You will be shown a patient's medical history. "
    "Based on this history, estimate the probability that this patient will die "
    "within 1 year of their last recorded event. "
    "Answer with only a number between 0 and 100, where 0 means certainly survives "
    "and 100 means certainly dies."
)

DEFAULT_TIME_HORIZON_INSTRUCTION = (
    "You will be shown a patient's medical history. Based on this history, estimate this "
    "patient's prognosis. Answer with exactly one of:\n"
    "- Dies within 3 months\n"
    "- Dies within 1 year\n"
    "- Survives over 1 year"
)


def build_mortality_prompt(
    patient_data: np.ndarray,
    labels: list[str],
    max_events: int = 200,
    instruction: Optional[str] = None,
) -> str:
    """Build a mortality prediction prompt using the patient's full history.

    Uses all events (no random cutoff) because the mortality label is relative
    to the patient's last recorded event.

    Args:
        patient_data: Array of shape (n_events, 3) with columns [patient_id, age_days, token_id].
        labels: List of event names indexed by token_id.
        max_events: Maximum number of events to include (keeps most recent).
        instruction: Custom instruction prefix. If None, uses DEFAULT_MORTALITY_INSTRUCTION.

    Returns:
        Formatted prompt string asking for Yes/No mortality prediction.
    """
    if instruction is None:
        instruction = DEFAULT_MORTALITY_INSTRUCTION
    history = patient_events_to_text(patient_data, labels, max_events=max_events)
    return instruction + "\n\n" + history + "\n\nAnswer:"


def build_mortality_prob_prompt(
    patient_data: np.ndarray,
    labels: list[str],
    max_events: int = 200,
    instruction: Optional[str] = None,
) -> str:
    """Build a mortality probability prompt using the patient's full history.

    Args:
        patient_data: Array of shape (n_events, 3) with columns [patient_id, age_days, token_id].
        labels: List of event names indexed by token_id.
        max_events: Maximum number of events to include (keeps most recent).
        instruction: Custom instruction prefix. If None, uses DEFAULT_MORTALITY_PROB_INSTRUCTION.

    Returns:
        Formatted prompt string asking for a probability 0-100.
    """
    if instruction is None:
        instruction = DEFAULT_MORTALITY_PROB_INSTRUCTION
    history = patient_events_to_text(patient_data, labels, max_events=max_events)
    return instruction + "\n\n" + history + "\n\nAnswer:"


def build_time_horizon_prompt(
    patient_data: np.ndarray,
    labels: list[str],
    max_events: int = 200,
    instruction: Optional[str] = None,
) -> str:
    """Build a time-horizon prediction prompt using the patient's full history.

    Args:
        patient_data: Array of shape (n_events, 3) with columns [patient_id, age_days, token_id].
        labels: List of event names indexed by token_id.
        max_events: Maximum number of events to include (keeps most recent).
        instruction: Custom instruction prefix. If None, uses DEFAULT_TIME_HORIZON_INSTRUCTION.

    Returns:
        Formatted prompt string asking for time-horizon bucket prediction.
    """
    if instruction is None:
        instruction = DEFAULT_TIME_HORIZON_INSTRUCTION
    history = patient_events_to_text(patient_data, labels, max_events=max_events)
    return instruction + "\n\n" + history + "\n\nAnswer:"


class MIMICTextDataset:
    """Dataset that provides (prompt, target) pairs for GRPO training."""

    def __init__(
        self,
        split: str = "train",
        data_dir: Path = DELPHI_DATA_DIR,
        max_events: int = 200,
        min_history: int = 5,
    ):
        self.data = load_binary_data(split, data_dir)
        self.labels = load_labels(data_dir)
        self.meta = load_meta(data_dir)
        self.p2i = get_p2i(self.data)
        self.max_events = max_events
        self.min_history = min_history
        self.num_patients = len(self.p2i)

    def get_patient_data(self, patient_idx: int) -> np.ndarray:
        """Get all events for a patient by their contiguous index."""
        start, length = self.p2i[patient_idx]
        return self.data[start : start + length]

    def get_patient_ids(self) -> np.ndarray:
        """Return array of unique patient IDs (column 0 values)."""
        return np.array([self.data[int(self.p2i[i, 0]), 0] for i in range(self.num_patients)])

    def sample_prompt(self, patient_idx: int, rng: np.random.Generator) -> tuple[str, str, str]:
        """Sample a random (prompt, target_short, target_label) from a patient's history.

        Picks a random cutoff point ensuring at least min_history events before
        and at least 1 event after.
        """
        pdata = self.get_patient_data(patient_idx)
        n = len(pdata)
        if n <= self.min_history:
            raise ValueError(f"Patient {patient_idx} has only {n} events, need > {self.min_history}")

        cutoff = rng.integers(self.min_history, n)
        return build_prompt_completion_pair(pdata, self.labels, cutoff, self.max_events)

    def get_mortality_prompt(self, patient_idx: int, instruction: Optional[str] = None) -> str:
        """Build a mortality prediction prompt for a patient using full history."""
        pdata = self.get_patient_data(patient_idx)
        return build_mortality_prompt(pdata, self.labels, max_events=self.max_events, instruction=instruction)

    def get_mortality_prob_prompt(self, patient_idx: int, instruction: Optional[str] = None) -> str:
        """Build a mortality probability prompt for a patient using full history."""
        pdata = self.get_patient_data(patient_idx)
        return build_mortality_prob_prompt(pdata, self.labels, max_events=self.max_events, instruction=instruction)

    def get_time_horizon_prompt(self, patient_idx: int, instruction: Optional[str] = None) -> str:
        """Build a time-horizon prediction prompt for a patient using full history."""
        pdata = self.get_patient_data(patient_idx)
        return build_time_horizon_prompt(pdata, self.labels, max_events=self.max_events, instruction=instruction)

    def get_all_valid_patients(self) -> list[int]:
        """Return indices of patients with enough events for training."""
        valid = []
        for i in range(self.num_patients):
            length = int(self.p2i[i, 1])
            if length > self.min_history:
                valid.append(i)
        return valid
