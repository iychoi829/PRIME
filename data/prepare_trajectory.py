"""Trajectory prompt building and output parsing for patient trajectory prediction.

Builds on the existing MIMICTextDataset from tinylora, adding:
- build_trajectory_prompt(): history up to cutoff + instruction asking for N future events
- parse_trajectory_output(): parse generated trajectory lines into structured events
- choose_cutoff(): pick a valid cutoff point for a patient
"""

import os
import re
import sys
import importlib.util
import numpy as np
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# Import tinylora's data module using importlib to avoid name conflict
# (our local `data/` package shadows tinylora's `data/` package in sys.path)
_TINYLORA_ROOT = Path(
    os.environ.get("TINYLORA_ROOT", str(Path(__file__).resolve().parents[1] / "third_party" / "tinylora"))
)

# Append tinylora root to path (at end, not front) for Delphi utils dependency.
# Must be at end so local modules (config, evaluate, etc.) take priority.
if str(_TINYLORA_ROOT) not in sys.path:
    sys.path.append(str(_TINYLORA_ROOT))


def _import_from_file(module_name: str, filepath: Path):
    """Import a module from an explicit file path."""
    spec = importlib.util.spec_from_file_location(module_name, str(filepath))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# prepare_mimic_text.py does `sys.path.insert(0, parents[2] / "Delphi")` to
# import `utils.get_p2i`.  Since tinylora may not be a sibling of Delphi,
# pre-add the Delphi path so the import succeeds regardless of layout.
_DELPHI_ROOT = os.environ.get("DELPHI_ROOT", str(Path(__file__).resolve().parents[1] / "third_party" / "delphi"))
if _DELPHI_ROOT not in sys.path:
    sys.path.insert(0, _DELPHI_ROOT)

# Save sys.path state before loading prepare_mimic_text.py, which inserts
# Delphi's dir at position 0 as a side effect
_saved_path = list(sys.path)

_mimic_text = _import_from_file(
    "tinylora_prepare_mimic_text",
    _TINYLORA_ROOT / "data" / "prepare_mimic_text.py",
)

# Restore sys.path order: keep any newly added paths, but ensure original
# paths maintain their priority (especially local dir before Delphi)
_new_paths = [p for p in sys.path if p not in _saved_path]
sys.path[:] = _saved_path + _new_paths
del _saved_path, _new_paths

MIMICTextDataset = _mimic_text.MIMICTextDataset
_upstream_patient_events_to_text = _mimic_text.patient_events_to_text
_upstream_format_event = _mimic_text.format_event
parse_event_label = _mimic_text.parse_event_label
age_days_to_str = _mimic_text.age_days_to_str

# ---------------------------------------------------------------------------
# ICD-9 → ICD-10 conversion layer (applied to ALL diagnosis events shown to
# the model and used as ground truth). ICD-9 codes are silently mapped to
# their AHRQ-derived ICD-10 representative; codes without a mapping (~2.2%
# of unique training codes) are dropped.
# Procedure codes are left as-is (ICD-9 PCS — different code system, no map).
# ---------------------------------------------------------------------------
from data.icd_conversion import icd9_to_icd10
_ICD10_CHAPTERS = _mimic_text.ICD10_CHAPTERS


def _format_event_icd10(label: str) -> Optional[str]:
    """Like upstream format_event, but converts ICD-9 dx codes to ICD-10.

    Returns None when an ICD-9 dx code has no ICD-10 mapping (caller should
    drop the event). Procedure ICD-9 codes are left as-is.
    """
    parsed = parse_event_label(label)
    etype = parsed["type"]
    if etype == "diagnosis":
        version = parsed["version"]
        code = parsed["code"]
        if version == "9":
            mapped = icd9_to_icd10(code)
            if mapped is None:
                return None  # drop this event
            code = mapped
            version = "10"
        chapter_letter = code[0] if code and code[0].isalpha() else ""
        chapter_desc = _ICD10_CHAPTERS.get(chapter_letter, "")
        desc = f" ({chapter_desc})" if chapter_desc else ""
        return f"Diagnosis ICD-10 {code}{desc}"
    # Non-diagnosis events: defer to upstream formatter
    return _upstream_format_event(label)


# v_hybrid: natural-language + code format support
_ICD10_DESCRIPTIONS_CACHE = None


def _load_icd10_descriptions() -> dict:
    """Lazy-load ICD-10 3-char code -> description map for hybrid NL+code format."""
    global _ICD10_DESCRIPTIONS_CACHE
    if _ICD10_DESCRIPTIONS_CACHE is None:
        import json
        from pathlib import Path
        p = Path(__file__).resolve().parent.parent / "data" / "icd10_descriptions.json"
        if not p.exists():
            raise FileNotFoundError(
                f"ICD-10 descriptions not found at {p}. "
                f"Run `python scripts/build_icd10_descriptions.py` to build."
            )
        with open(p) as f:
            _ICD10_DESCRIPTIONS_CACHE = json.load(f)
    return _ICD10_DESCRIPTIONS_CACHE


def _format_event_nl_hybrid(label: str) -> Optional[str]:
    """Hybrid NL+code format: 'Diagnosis of <description> (<3-char code>)'.

    Drops "ICD-10" prefix (redundant). Diagnoses use NL expansion; non-diagnosis
    events (drugs, procedures) keep the upstream format.
    """
    parsed = parse_event_label(label)
    etype = parsed["type"]
    if etype == "diagnosis":
        version = parsed["version"]
        code = parsed["code"]
        if version == "9":
            mapped = icd9_to_icd10(code)
            if mapped is None:
                return None
            code = mapped
            version = "10"
        code3 = code[:3].upper()
        descs = _load_icd10_descriptions()
        desc = descs.get(code3, f"diagnosis of code {code3}")
        return f"Diagnosis of {desc} ({code3})"
    # Non-diagnosis events: use upstream format
    return _upstream_format_event(label)


def format_event(label: str) -> str:
    """Public wrapper. Returns formatted event or empty string if dropped."""
    out = _format_event_icd10(label)
    return out if out is not None else ""


def patient_events_to_text(
    patient_data: np.ndarray,
    labels: list[str],
    max_events: int = 200,
    event_types: set[str] | None = None,
    use_nl_expansion: bool = False,
    use_age_prefix: bool = True,
) -> str:
    """ICD-10-only re-implementation of upstream patient_events_to_text.

    Drops dx events whose ICD-9 code has no ICD-10 mapping.

    Args:
        use_nl_expansion: If True, diagnoses formatted as
            "Diagnosis of <description> (<code>)" instead of "Diagnosis ICD-10 <code>".
        use_age_prefix: If True, lines begin with "- Age Xy Zd: ...". If False,
            lines are just "- ..." (temporal order preserved via sequence).
    """
    format_fn = _format_event_nl_hybrid if use_nl_expansion else _format_event_icd10
    lines = []
    for row in patient_data:
        if len(lines) >= max_events:
            break
        age_days = int(row[1])
        token_id = int(row[2])
        if token_id < 0 or token_id >= len(labels):
            continue
        label = labels[token_id]
        if label in ("Padding", "No event"):
            continue
        parsed = parse_event_label(label)
        if parsed["type"] == "special":
            continue
        if event_types and parsed["type"] not in event_types:
            continue
        formatted = format_fn(label)
        if formatted is None:
            continue  # unmappable ICD-9 dx, drop
        if use_age_prefix:
            lines.append(f"- Age {age_days_to_str(age_days)}: {formatted}")
        else:
            lines.append(f"- {formatted}")
    return "\n".join(lines)


def patient_events_to_text_compressed(
    patient_data: np.ndarray,
    labels: list[str],
    max_events: int = 200,
    event_types: set[str] | None = None,
) -> str:
    """Compressed history: one line per visit, deduplicated events.

    Instead of:
        - Age 65y 120d: Diagnosis ICD-10 I50
        - Age 65y 120d: Drug Furosemide
        - Age 65y 120d: Drug Metoprolol
        - Age 65y 120d: Drug Furosemide   <- duplicate

    Produces:
        - Age 65y 120d: Dx I50 | Drugs: Furosemide, Metoprolol

    Cuts prompt length by 40-60% while preserving all unique clinical signal.
    """
    if len(patient_data) > max_events:
        patient_data = patient_data[-max_events:]

    # Group events by timestamp
    from collections import OrderedDict
    visits = OrderedDict()  # age_days -> {type -> set of codes/names}

    for row in patient_data:
        age_days = int(row[1])
        token_id = int(row[2])
        if token_id < 0 or token_id >= len(labels):
            continue
        label = labels[token_id]
        if label in ("Padding", "No event"):
            continue

        parsed = parse_event_label(label)
        etype = parsed["type"]
        if etype == "special":
            continue
        if event_types is not None and etype not in event_types:
            continue

        if age_days not in visits:
            visits[age_days] = {"diagnosis": set(), "drug": set(), "procedure": set()}

        if etype == "diagnosis":
            code = parsed.get("code", "")
            version = parsed.get("version", "")
            if code:
                visits[age_days]["diagnosis"].add(f"ICD-{version} {code}" if version else code)
        elif etype == "drug":
            name = parsed.get("name", parsed.get("code", ""))
            if name:
                visits[age_days]["drug"].add(name)
        elif etype == "procedure":
            code = parsed.get("code", "")
            version = parsed.get("version", "")
            if code:
                visits[age_days]["procedure"].add(code)

    lines = []
    for age_days, events in visits.items():
        age_str = age_days_to_str(age_days)
        parts = []
        if events["diagnosis"]:
            dx_list = ", ".join(sorted(events["diagnosis"]))
            parts.append(f"Dx: {dx_list}")
        if events["drug"]:
            drug_list = ", ".join(sorted(events["drug"]))
            parts.append(f"Drugs: {drug_list}")
        if events["procedure"]:
            proc_list = ", ".join(sorted(events["procedure"]))
            parts.append(f"Proc: {proc_list}")
        if parts:
            lines.append(f"- Age {age_str}: {' | '.join(parts)}")

    return "Patient history:\n" + "\n".join(lines)
ICD10_CHAPTERS = _mimic_text.ICD10_CHAPTERS


@dataclass
class ParsedEvent:
    """A single parsed event from generated trajectory output."""
    age_days: int           # age in days (converted from Xy Zd format)
    event_type: str         # "diagnosis", "procedure", "drug", "lab", "vital", "unknown"
    event_code: str         # ICD code, drug name, lab name, etc.
    icd_version: str = ""   # "9" or "10" for diagnoses/procedures
    value: Optional[float] = None  # for labs/vitals with numeric values
    raw_line: str = ""      # original parsed line


DEFAULT_TRAJECTORY_INSTRUCTION = (
    "You will be shown a patient's medical history. "
    "Predict the next {n_predict} medical events in chronological order. "
    "For each event, use exactly this format:\n"
    "- Age Xy Zd: EventType Details\n\n"
    "Event types: Diagnosis ICD-10 <code>, "
    "Procedure ICD-9 <code>, Drug <name>, Lab <name>, Vital <name>\n"
    "Maintain realistic clinical timing between events."
)

DEFAULT_TRAJECTORY_INSTRUCTION_DX_ONLY = (
    "You will be shown a patient's medical history. "
    "Predict the next {n_predict} diagnoses in chronological order. "
    "Output ONLY diagnoses — no drugs, procedures, labs, or vitals.\n"
    "Use ICD-10 codes (alphanumeric, e.g. I25, E11).\n"
    "For each diagnosis, use exactly this format:\n"
    "- Age Xy Zd: Diagnosis ICD-10 <code>\n\n"
    "Example:\n"
    "- Age 65y 120d: Diagnosis ICD-10 I25\n"
    "- Age 65y 135d: Diagnosis ICD-10 E11\n"
    "Maintain realistic clinical timing between events."
)


def extract_patient_chapters(
    patient_data: np.ndarray,
    labels: list[str],
    cutoff_idx: int,
) -> str:
    """Extract ICD chapter summary from a patient's history (before cutoff).

    Scans diagnosis events, groups codes by ICD-10 chapter letter, and returns
    a formatted string for prompt injection (Variant B).

    Returns:
        Formatted string like:
        "- I (Circulatory system): I50, I13, 401
         - E (Endocrine/metabolic): E11, 250"
        Returns empty string if no diagnoses found.
    """
    from auc_eval import _get_diagnosis_chapter

    chapter_codes: dict[str, list[str]] = defaultdict(list)
    history = patient_data[:cutoff_idx]

    for row in history:
        tid = int(row[2])
        if tid < 0 or tid >= len(labels):
            continue
        label = labels[tid]
        if label in ("Padding", "No event"):
            continue
        parsed = parse_event_label(label)
        if parsed["type"] != "diagnosis":
            continue

        code = parsed.get("code", "")
        icd_ver = parsed.get("version", "")
        chapter = _get_diagnosis_chapter(code, icd_ver)
        if chapter and code not in chapter_codes[chapter]:
            chapter_codes[chapter].append(code)

    if not chapter_codes:
        return ""

    lines = []
    for ch in sorted(chapter_codes.keys()):
        desc = ICD10_CHAPTERS.get(ch, "")
        codes_str = ", ".join(chapter_codes[ch][:8])  # cap at 8 codes per chapter
        if desc:
            lines.append(f"- {ch} ({desc}): {codes_str}")
        else:
            lines.append(f"- {ch}: {codes_str}")

    return "\n".join(lines)


def choose_cutoff(
    patient_data: np.ndarray,
    min_history: int = 10,
    min_future: int = 5,
    rng: Optional[np.random.Generator] = None,
    fixed_fraction: Optional[float] = None,
    gt_event_types: set[str] | None = None,
    labels: list[str] | None = None,
    n_predict: int = 1,
) -> Optional[int]:
    """Pick a cutoff index for splitting patient history into context + future.

    Args:
        patient_data: Array of shape (n_events, 3) with [patient_id, age_days, token_id].
        min_history: Minimum events before cutoff.
        min_future: Minimum events after cutoff.
        rng: Random generator for training (random cutoff). If None, uses fixed_fraction.
        fixed_fraction: Fixed fraction of events as context (e.g. 0.7 for eval).
        gt_event_types: If set, ensure at least n_predict events of these types exist
            after cutoff. Requires labels to be provided. This prevents choosing a
            cutoff that passes the generic min_future check but has zero ground-truth
            events of the target type.
        labels: Event name list (needed when gt_event_types is set).
        n_predict: Minimum number of gt_event_types events required after cutoff.

    Returns:
        Cutoff index, or None if patient doesn't have enough events.
    """
    n = len(patient_data)
    if n < min_history + min_future:
        return None

    low = min_history
    high = n - min_future

    if low > high:
        return None

    if fixed_fraction is not None:
        return min(max(int(n * fixed_fraction), low), high)

    # If gt_event_types specified, find valid cutoff range where enough target
    # events exist after cutoff, then sample within that range.
    if gt_event_types and labels is not None:
        valid_cutoffs = _valid_cutoffs_for_gt(
            patient_data, labels, gt_event_types, n_predict, low, high,
        )
        if not valid_cutoffs:
            return None
        if rng is not None:
            return int(rng.choice(valid_cutoffs))
        # deterministic fallback: pick ~70th percentile of valid range
        return valid_cutoffs[int(len(valid_cutoffs) * 0.7)]

    if rng is not None:
        return int(rng.integers(low, high + 1))

    # Default to 70% if neither rng nor fixed_fraction provided
    return min(max(int(n * 0.7), low), high)


def _valid_cutoffs_for_gt(
    patient_data: np.ndarray,
    labels: list[str],
    gt_event_types: set[str],
    n_predict: int,
    low: int,
    high: int,
) -> list[int]:
    """Return cutoff indices in [low, high] that have >= n_predict target events after them."""
    # Count target events from end, building a suffix count array
    n = len(patient_data)
    # suffix_count[i] = number of target-type events in patient_data[i:]
    suffix_count = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        tid = int(patient_data[i][2])
        is_target = False
        if 0 <= tid < len(labels):
            label = labels[tid]
            if label not in ("Padding", "No event"):
                parsed = parse_event_label(label)
                is_target = parsed["type"] in gt_event_types
        suffix_count[i] = suffix_count[i + 1] + (1 if is_target else 0)

    return [c for c in range(low, high + 1) if suffix_count[c] >= n_predict]


def build_trajectory_prompt(
    patient_data: np.ndarray,
    labels: list[str],
    cutoff_idx: int,
    n_predict: int = 5,
    max_events: int = 150,
    instruction: Optional[str] = None,
    input_event_types: set[str] | None = None,
    gt_event_types: set[str] | None = None,
    clinical_guidance: Optional[str] = None,
    patient_chapter_summary: Optional[str] = None,
    few_shot_prefix: Optional[str] = None,
    compressed_history: bool = False,
    use_nl_expansion: bool = False,
    use_age_prefix: bool = True,
) -> tuple[str, list[dict]]:
    """Build a trajectory prediction prompt from patient history up to cutoff.

    Args:
        patient_data: Full patient event array, shape (n_events, 3).
        labels: Event name list indexed by token_id.
        cutoff_idx: Index into patient_data; events[:cutoff_idx] form the context.
        n_predict: Number of future events to predict.
        max_events: Maximum history events in prompt (token budget).
        instruction: Custom instruction. If None, uses DEFAULT_TRAJECTORY_INSTRUCTION.
            May contain {n_predict} and {patient_chapters} placeholders.
        input_event_types: If set, only include these event types in history
            (e.g. {"diagnosis", "drug", "lab", "vital"}). None means all.
        gt_event_types: If set, only include these event types in ground truth.
            Scans past non-matching events to find n_predict matching events.
            E.g. {"diagnosis"} collects the next n_predict diagnoses, skipping
            drugs/labs/procedures. None means all event types.
        clinical_guidance: Optional GEPA-evolved clinical guidance text. Inserted
            as a separate section between instruction and history so it cannot
            interfere with format instructions.
        patient_chapter_summary: Optional per-patient ICD chapter summary string
            (from extract_patient_chapters). Substituted into {patient_chapters}
            placeholder in instruction, or inserted as a section if instruction
            lacks the placeholder.

    Returns:
        (prompt_text, ground_truth_events) where ground_truth_events is a list of dicts
        with keys: age_days, event_type, event_code, icd_version, raw_label, formatted.
    """
    if instruction is None:
        instruction = DEFAULT_TRAJECTORY_INSTRUCTION.format(n_predict=n_predict)

    # Substitute placeholders in instruction
    if "{n_predict}" in instruction:
        instruction = instruction.replace("{n_predict}", str(n_predict))
    if patient_chapter_summary and "{patient_chapters}" in instruction:
        instruction = instruction.replace("{patient_chapters}", patient_chapter_summary)
        patient_chapter_summary = None  # already inserted, don't add again
    if clinical_guidance and "{cohort_clinical_guidance}" in instruction:
        instruction = instruction.replace("{cohort_clinical_guidance}", clinical_guidance)
        clinical_guidance = None  # already inserted, don't add again

    history = patient_data[:cutoff_idx]
    if compressed_history:
        history_text = patient_events_to_text_compressed(
            history, labels, max_events=max_events, event_types=input_event_types,
        )
    else:
        history_text = patient_events_to_text(
            history, labels, max_events=max_events, event_types=input_event_types,
            use_nl_expansion=use_nl_expansion, use_age_prefix=use_age_prefix,
        )

    parts = []
    if few_shot_prefix:
        parts.append(few_shot_prefix.rstrip() + "\n\n---\n")
    parts.append(instruction)
    has_extra_sections = bool(few_shot_prefix)
    if patient_chapter_summary:
        parts.append(f"\nPATIENT DIAGNOSIS PROFILE:\n{patient_chapter_summary}")
        has_extra_sections = True
    if clinical_guidance:
        parts.append(f"\nCLINICAL GUIDANCE:\n{clinical_guidance}")
        has_extra_sections = True
    dx_only = gt_event_types and gt_event_types == {"diagnosis"}
    pred_label = "diagnoses" if dx_only else "events"
    parts.append("\n\n" + history_text + "\n\n" + f"Predicted next {n_predict} {pred_label}:\n")
    prompt = "\n".join(parts) if has_extra_sections else (
        instruction + "\n\n"
        + history_text + "\n\n"
        + f"Predicted next {n_predict} {pred_label}:\n"
    )

    # Build ground truth from events after cutoff
    # When gt_event_types is set, scan past non-matching events to find
    # n_predict events of the desired type(s).
    future = patient_data[cutoff_idx:]
    ground_truth = []
    count = 0
    for row in future:
        if count >= n_predict:
            break
        age_days = int(row[1])
        token_id = int(row[2])
        if token_id < 0 or token_id >= len(labels):
            continue
        label = labels[token_id]
        if label in ("Padding", "No event"):
            continue
        parsed = parse_event_label(label)
        event_type = parsed["type"]
        if gt_event_types and event_type not in gt_event_types:
            continue
        # ICD-9 → ICD-10 conversion for diagnosis GT events; drop unmappable
        gt_code = parsed.get("code", parsed.get("name", ""))
        gt_version = parsed.get("version", "")
        if event_type == "diagnosis" and gt_version == "9":
            mapped = icd9_to_icd10(gt_code)
            if mapped is None:
                continue  # drop unmappable ICD-9 GT event
            gt_code = mapped
            gt_version = "10"
        formatted = _format_event_icd10(label)
        if formatted is None:
            continue
        ground_truth.append({
            "age_days": age_days,
            "event_type": event_type,
            "event_code": gt_code,
            "icd_version": gt_version,
            "raw_label": label,
            "formatted": formatted,
        })
        count += 1

    return prompt, ground_truth


# Regex to parse lines like "- Age 48y 10d: Diagnosis ICD-10 I25 (Circulatory system)"
_AGE_PATTERN = re.compile(
    r"-\s*Age\s+(\d+)y\s+(\d+)d\s*:\s*(.+)",
    re.IGNORECASE,
)

# Relaxed pattern: finds "Age Xy Zd: ..." anywhere in text (no leading dash required)
_AGE_PATTERN_RELAXED = re.compile(
    r"Age\s+(\d+)y\s+(\d+)d\s*:\s*(.+)",
    re.IGNORECASE,
)

# Patterns for event type parsing from the detail portion
# Code pattern allows ICD-10 (letter + 2 digits + optional letter/digit + optional .XX)
# or ICD-9 (3-4 digits + optional .XX). Stops at punctuation/whitespace, ignoring
# any trailing description text the model may emit (e.g., "F17: Mental disorder").
_DX_PATTERN = re.compile(r"Diagnosis\s+ICD-(\d+)\s+([A-Za-z][A-Za-z0-9]{2}(?:\.[A-Za-z0-9]{1,2})?|\d{3,4}(?:\.\d{1,2})?)", re.IGNORECASE)
_PROC_PATTERN = re.compile(r"Procedure\s+ICD-(\d+)\s+([A-Za-z0-9]+(?:\.\d{1,2})?)", re.IGNORECASE)
_DRUG_PATTERN = re.compile(r"Drug\s+(.+)", re.IGNORECASE)
_LAB_PATTERN = re.compile(r"Lab\s+(.+)", re.IGNORECASE)
_VITAL_PATTERN = re.compile(r"Vital\s+(.+)", re.IGNORECASE)


def _parse_event_detail(detail: str) -> tuple[str, str, str, Optional[float]]:
    """Parse the event detail portion of a trajectory line.

    Returns: (event_type, event_code, icd_version, value)
    """
    detail = detail.strip()
    # Remove parenthetical descriptions like "(Circulatory system)"
    detail_clean = re.sub(r"\s*\([^)]*\)\s*", " ", detail).strip()

    m = _DX_PATTERN.match(detail_clean)
    if m:
        return "diagnosis", m.group(2).strip(), m.group(1), None

    m = _PROC_PATTERN.match(detail_clean)
    if m:
        return "procedure", m.group(2).strip(), m.group(1), None

    m = _DRUG_PATTERN.match(detail_clean)
    if m:
        return "drug", m.group(1).strip(), "", None

    m = _LAB_PATTERN.match(detail_clean)
    if m:
        lab_text = m.group(1).strip()
        # Check for numeric value (e.g., "Lab Glucose 120.5" or "Lab albumin abnormal")
        value = None
        parts = lab_text.rsplit(None, 1)
        if len(parts) == 2:
            try:
                value = float(parts[1])
                lab_text = parts[0]
            except ValueError:
                pass
        return "lab", lab_text, "", value

    m = _VITAL_PATTERN.match(detail_clean)
    if m:
        vital_text = m.group(1).strip()
        value = None
        parts = vital_text.rsplit(None, 1)
        if len(parts) == 2:
            try:
                value = float(parts[1])
                vital_text = parts[0]
            except ValueError:
                pass
        return "vital", vital_text, "", value

    return "unknown", detail, "", None


def parse_trajectory_output(text: str) -> list[ParsedEvent]:
    """Parse generated trajectory text into a list of ParsedEvent objects.

    Handles partial parses — lines that match the age pattern but have unknown
    event types still get parsed with event_type="unknown".

    Three-pass strategy:
      1. Strict: lines starting with "- Age Xy Zd: ..."
      2. Relaxed: find "Age Xy Zd: ..." anywhere in text (handles verbose
         LLM output that embeds predictions in natural language).
      3. Hybrid fallback: extract ICD-10 codes from parentheses (v_hybrid NL+code
         format: "Heart failure (I50)").

    Args:
        text: Generated text from the model.

    Returns:
        List of ParsedEvent objects (may be empty if entirely unparseable).
    """
    events = _parse_with_pattern(text, _AGE_PATTERN)
    if not events:
        events = _parse_with_pattern_search(text, _AGE_PATTERN_RELAXED)
    if not events:
        # v_hybrid fallback: extract ICD codes from parentheses anywhere in text
        events = parse_nl_hybrid_output(text)
    return events


_RANKED_LINE_PATTERN = re.compile(r'^\s*(\d+)[\.\)]\s*([A-Z]\d{2}[A-Z0-9]?)\b', re.MULTILINE)
_HYBRID_CODE_PATTERN = re.compile(r'\(([A-Z]\d{2}[A-Z0-9]?)\)')


def parse_nl_hybrid_output(text: str, default_age_days: int = 0) -> list[ParsedEvent]:
    """Parse hybrid NL+code output format: 'Description (<3-char code>)'.

    Extracts any 3-char ICD-10 code that appears in parentheses. Order-preserving,
    deduplicating. Format-agnostic — works whether lines are '1. Foo (I25)' or
    '- Diagnosis of foo (I25)' or comma-separated.
    """
    events = []
    seen = set()
    for m in _HYBRID_CODE_PATTERN.finditer(text):
        code = m.group(1)[:3].upper()
        if code in seen:
            continue
        seen.add(code)
        events.append(ParsedEvent(
            age_days=default_age_days,
            event_type="diagnosis",
            event_code=code,
            icd_version="10",
            value=None,
            raw_line=m.group(0),
        ))
    return events


def parse_ranked_output(text: str, default_age_days: int = 0) -> list[ParsedEvent]:
    """Parse ranked-retrieval output into ParsedEvent objects.

    Expects format:
        1. I25
        2. E11
        3. N18
        ...

    Ranked output does not include ages — we use ``default_age_days`` for all
    events (typically the patient's age at cutoff). Returns events in rank
    order (rank 1 first).

    Only 3-character ICD-10 diagnoses are parsed; other event types are
    ignored since ranked generation is diagnosis-specific.
    """
    events = []
    seen = set()
    for m in _RANKED_LINE_PATTERN.finditer(text):
        code = m.group(2)[:3].upper()
        if code in seen:
            continue
        seen.add(code)
        events.append(ParsedEvent(
            age_days=default_age_days,
            event_type="diagnosis",
            event_code=code,
            icd_version="10",
            value=None,
            raw_line=m.group(0).strip(),
        ))
    return events


def _parse_with_pattern(text: str, pattern: re.Pattern) -> list[ParsedEvent]:
    """Parse trajectory lines matching pattern at line start."""
    events = []
    for line in text.strip().split("\n"):
        line = line.strip()
        if not line:
            continue

        m = pattern.match(line)
        if not m:
            continue

        events.append(_match_to_event(m, line))

    return events


def _parse_with_pattern_search(text: str, pattern: re.Pattern) -> list[ParsedEvent]:
    """Search for pattern anywhere in text (relaxed parsing for verbose output)."""
    events = []
    for m in pattern.finditer(text):
        raw = m.group(0)
        events.append(_match_to_event(m, raw))
    return events


def _match_to_event(m: re.Match, raw_line: str) -> ParsedEvent:
    """Convert a regex match to a ParsedEvent."""
    years = int(m.group(1))
    days = int(m.group(2))
    age_days = years * 365 + days
    detail = m.group(3).strip()
    # Truncate detail at newline (finditer may capture across lines)
    detail = detail.split("\n")[0].strip()

    event_type, event_code, icd_version, value = _parse_event_detail(detail)

    return ParsedEvent(
        age_days=age_days,
        event_type=event_type,
        event_code=event_code,
        icd_version=icd_version,
        value=value,
        raw_line=raw_line,
    )


def format_ground_truth_as_text(
    ground_truth: list[dict],
    use_nl_expansion: bool = False,
    use_age_prefix: bool = True,
) -> str:
    """Format ground truth events in the same format as expected output.

    Args:
        use_nl_expansion: If True, diagnoses formatted as numbered list
            "1. <description> (<code>)".
        use_age_prefix: If True, lines begin with "- Age Xy Zd: ...".

    If both flags are False, reverts to the canonical bulleted format used by
    v31 and predecessors.
    """
    if use_nl_expansion:
        descs = _load_icd10_descriptions()
        lines = []
        dx_counter = 0
        for evt in ground_truth:
            etype = evt.get("event_type") or ""
            code = (evt.get("event_code") or "")[:3].upper()
            if etype == "diagnosis" and code:
                desc = descs.get(code, f"diagnosis of code {code}")
                # Sentence-case the first letter
                desc = desc[0].upper() + desc[1:] if desc else desc
                dx_counter += 1
                lines.append(f"{dx_counter}. {desc} ({code})")
            else:
                # Non-diagnosis GT events are rare with event_types={"diagnosis"}
                if use_age_prefix and "age_days" in evt:
                    lines.append(
                        f"- Age {age_days_to_str(evt['age_days'])}: {evt.get('formatted', '')}"
                    )
                else:
                    lines.append(f"- {evt.get('formatted', '')}")
        return "\n".join(lines)

    lines = []
    for evt in ground_truth:
        if use_age_prefix:
            age_str = age_days_to_str(evt["age_days"])
            lines.append(f"- Age {age_str}: {evt['formatted']}")
        else:
            lines.append(f"- {evt['formatted']}")
    return "\n".join(lines)
