"""v14: Hypernetwork for per-patient TinyLoRA adapter generation.

Maps a patient's 768-dim clinical embedding to a 784-dim adapter v-vector,
enabling true per-patient personalization without discrete cohort assignment.

Usage:
    hypernet = PatientHyperNetwork(emb_dim=768, hidden_dim=64, v_dim=784)
    emb_index = PatientEmbeddingIndex(train_path, test_path)

    # Training:
    embedding = emb_index.get(patient_idx, device)   # (768,)
    v_vector = hypernet(embedding)                     # (784,)
    lora_model.set_v_overrides(v_vector)               # apply to TinyLoRA layers
    # ... forward pass, GRPO loss, backward ...
    # Gradient flows: loss → v_vector → hypernet weights

    # Inference:
    v = hypernet(emb_index.get(test_patient_idx, device))
    lora_model.set_v_overrides(v)
    output = lora_model.generate(...)
"""

import numpy as np
import torch
import torch.nn as nn
import os
from pathlib import Path
from typing import Optional


class PatientHyperNetwork(nn.Module):
    """Maps patient embedding to TinyLoRA adapter v-vector.

    Architecture: Linear(emb_dim, hidden_dim) → GELU → Linear(hidden_dim, v_dim)

    Output layer is zero-initialized so the model starts equivalent to the
    base model (v=0 means no adapter effect). As training progresses, the
    hypernetwork learns to produce patient-specific adapter weights.
    """

    def __init__(
        self,
        emb_dim: int = 768,
        hidden_dim: int = 64,
        v_dim: int = 784,
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.v_dim = v_dim

        self.net = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, v_dim),
        )

        # Very small init on output layer so v_delta starts tiny but non-zero.
        # std=1e-5 → initial delta norm ≈ 0.012 (1.2% of warmup adapter norm ~1.0).
        # Small enough to preserve parse rate, large enough for gradient signal.
        nn.init.normal_(self.net[-1].weight, std=1e-5)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        """Map patient embedding to adapter v-vector.

        Args:
            embedding: (emb_dim,) or (batch, emb_dim) patient embedding.

        Returns:
            (v_dim,) or (batch, v_dim) adapter v-vector delta.
        """
        return self.net(embedding)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def save(self, path: str):
        """Save hypernetwork weights and config."""
        torch.save({
            "state_dict": self.state_dict(),
            "config": {
                "emb_dim": self.emb_dim,
                "hidden_dim": self.hidden_dim,
                "v_dim": self.v_dim,
            },
        }, path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "PatientHyperNetwork":
        """Load hypernetwork from saved checkpoint."""
        state = torch.load(path, map_location=device, weights_only=True)
        config = state["config"]
        model = cls(**config)
        model.load_state_dict(state["state_dict"])
        return model.to(device)


class PatientEmbeddingIndex:
    """Fast lookup of pre-computed patient embeddings by patient index.

    Loads embeddings from .npz files (train and/or test) and provides
    O(1) lookup by patient index.
    """

    def __init__(
        self,
        train_emb_path: Optional[str] = None,
        test_emb_path: Optional[str] = None,
    ):
        self._embeddings: dict[int, np.ndarray] = {}

        if train_emb_path and Path(train_emb_path).exists():
            data = np.load(train_emb_path)
            embs = data["embeddings"]
            pids = data["patient_indices"]
            for i, pid in enumerate(pids):
                self._embeddings[int(pid)] = embs[i]
            print(f"  Loaded {len(pids)} train embeddings ({embs.shape[1]}-dim)")

        if test_emb_path and Path(test_emb_path).exists():
            data = np.load(test_emb_path)
            embs = data["embeddings"]
            pids = data["patient_indices"]
            for i, pid in enumerate(pids):
                self._embeddings[int(pid)] = embs[i]
            print(f"  Loaded {len(pids)} test embeddings ({embs.shape[1]}-dim)")

        self.emb_dim = next(iter(self._embeddings.values())).shape[0] if self._embeddings else 768

    def get(self, patient_idx: int, device: str = "cpu") -> torch.Tensor:
        """Look up embedding for a patient index.

        Args:
            patient_idx: Patient index in the dataset.
            device: Target device for the tensor.

        Returns:
            (emb_dim,) tensor. Returns zeros if patient not found.
        """
        emb = self._embeddings.get(int(patient_idx))
        if emb is not None:
            return torch.from_numpy(emb).float().to(device)
        return torch.zeros(self.emb_dim, device=device)

    def has(self, patient_idx: int) -> bool:
        return int(patient_idx) in self._embeddings

    def __len__(self) -> int:
        return len(self._embeddings)

    def __contains__(self, patient_idx: int) -> bool:
        return self.has(patient_idx)


# Default paths
DEFAULT_TRAIN_EMB_PATH = os.environ.get("PRIME_TRAIN_EMB_PATH", "")
DEFAULT_TEST_EMB_PATH = os.environ.get("PRIME_TEST_EMB_PATH", "")
DEFAULT_CENTROID_PATH = os.environ.get("PRIME_CENTROID_PATH", "")


def get_nearest_cohort(patient_embedding: np.ndarray, centroids: np.ndarray) -> int:
    """Find nearest cohort centroid for a patient embedding.

    Used for top-1 GEPA guidance routing.

    Args:
        patient_embedding: (768,) array.
        centroids: (n_cohorts, 768) array.

    Returns:
        Cohort index (0..n_cohorts-1).
    """
    dists = np.linalg.norm(centroids - patient_embedding, axis=1)
    return int(np.argmin(dists))


# ---------------------------------------------------------------------------
# v14: Per-patient clinical profile and per-chapter guidance composition
# ---------------------------------------------------------------------------

# ICD-10 chapter names for profile display
_ICD_CHAPTER_NAMES = {
    "A": "Infectious", "B": "Infectious", "C": "Neoplasms",
    "D": "Blood/Immune", "E": "Endocrine/Metabolic", "F": "Mental/Behavioral",
    "G": "Nervous System", "H": "Eye/Ear", "I": "Circulatory",
    "J": "Respiratory", "K": "Digestive", "L": "Skin",
    "M": "Musculoskeletal", "N": "Genitourinary", "O": "Pregnancy",
    "P": "Perinatal", "Q": "Congenital", "R": "Symptoms/Signs",
    "S": "Injury", "T": "Injury/Poisoning", "Z": "Health Services",
    "Y": "External Causes",
}


def extract_patient_chapter_distribution(
    patient_data: np.ndarray,
    labels: list[str],
    cutoff_idx: int,
) -> dict[str, float]:
    """Extract ICD chapter frequency distribution from patient history.

    Uses _get_diagnosis_chapter() from rewards.py which handles BOTH
    ICD-9 (numeric, e.g. 401→I) and ICD-10 (alphanumeric, e.g. I25→I).

    Returns:
        Dict mapping chapter letter → fraction, sorted by frequency descending.
    """
    from rewards import _get_diagnosis_chapter
    from data.prepare_trajectory import parse_event_label
    from collections import Counter

    chapter_counts = Counter()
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
        version = parsed.get("version", "")
        ch = _get_diagnosis_chapter(code, version)
        if ch:
            chapter_counts[ch] += 1

    total = sum(chapter_counts.values())
    if total == 0:
        return {}
    return {ch: cnt / total for ch, cnt in chapter_counts.most_common()}


def get_top_k_chapters(
    patient_data: np.ndarray,
    labels: list[str],
    cutoff_idx: int,
    k: int = 3,
) -> list[str]:
    """Get the top-k most frequent ICD chapters from patient history."""
    dist = extract_patient_chapter_distribution(patient_data, labels, cutoff_idx)
    return list(dist.keys())[:k]


def extract_recurring_codes(
    patient_data: np.ndarray,
    labels: list[str],
    cutoff_idx: int,
    min_count: int = 2,
) -> list[tuple[str, int]]:
    """Extract diagnosis codes appearing min_count+ times in history.

    Returns list of (code, count) sorted by count descending.
    """
    from data.prepare_trajectory import parse_event_label
    from collections import Counter

    code_counts = Counter()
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
        if code:
            code_counts[code[:3].upper()] += 1

    return [(code, cnt) for code, cnt in code_counts.most_common()
            if cnt >= min_count]


def extract_recent_diagnoses(
    patient_data: np.ndarray,
    labels: list[str],
    cutoff_idx: int,
    n: int = 5,
) -> list[str]:
    """Extract the last n diagnosis codes before cutoff."""
    from data.prepare_trajectory import parse_event_label

    codes = []
    history = patient_data[:cutoff_idx]

    for row in reversed(history):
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
        if code:
            code3 = code[:3].upper()
            if code3 not in codes:
                codes.append(code3)
            if len(codes) >= n:
                break

    return codes


def build_patient_profile(
    patient_data: np.ndarray,
    labels: list[str],
    cutoff_idx: int,
    tag_code_status: bool = False,
    active_window_days: int = 365,
) -> str:
    """Build a per-patient clinical profile string for prompt injection.

    Includes:
      - Dominant ICD chapters with percentages
      - Recurring diagnosis codes (appeared 2+ times)
      - Most recent unique diagnoses

    Uses _get_diagnosis_chapter() for ICD-9 compatibility.
    """
    # Chapter distribution
    dist = extract_patient_chapter_distribution(patient_data, labels, cutoff_idx)
    if not dist:
        return ""

    top_chapters = list(dist.items())[:5]
    ch_parts = []
    for ch, frac in top_chapters:
        name = _ICD_CHAPTER_NAMES.get(ch, ch)
        ch_parts.append(f"{ch} ({name}, {frac:.0%})")
    dominant_line = "- Dominant conditions: " + ", ".join(ch_parts)

    # Code status block (NEW/RECURRING/RESOLVED) replaces the plain "Recurring"
    # line when enabled; default off so the legacy profile is byte-identical.
    if tag_code_status:
        from data.code_status import compute_code_status, format_status_block
        status = compute_code_status(patient_data, labels, cutoff_idx,
                                     active_window_days=active_window_days)
        recur_line = format_status_block(status)
    else:
        recurring = extract_recurring_codes(patient_data, labels, cutoff_idx, min_count=2)
        recur_line = ""
        if recurring:
            recur_parts = [f"{code} (x{cnt})" for code, cnt in recurring[:7]]
            recur_line = "- Recurring: " + ", ".join(recur_parts)

    # Recent diagnoses
    recent = extract_recent_diagnoses(patient_data, labels, cutoff_idx, n=5)
    recent_line = ""
    if recent:
        recent_line = "- Recent: " + ", ".join(recent)

    lines = [dominant_line]
    if recur_line:
        lines.append(recur_line)
    if recent_line:
        lines.append(recent_line)

    return "\n".join(lines)


def compose_chapter_guidance(
    chapter_guidances: dict[str, str],
    top_chapters: list[str],
    max_words_per_chapter: int = 150,
) -> str:
    """Compose per-patient clinical guidance from chapter-specific GEPA results.

    Concatenates the GEPA-evolved guidance for the patient's top chapters,
    truncated to stay within token budget.

    Args:
        chapter_guidances: {chapter_letter: guidance_text} from per-chapter GEPA.
        top_chapters: Patient's top-k chapter letters (from get_top_k_chapters).
        max_words_per_chapter: Truncate each chapter's guidance.

    Returns:
        Composed guidance string, or empty string if no matching chapters.
    """
    parts = []
    for ch in top_chapters:
        guidance = chapter_guidances.get(ch, "")
        if not guidance:
            continue
        # Truncate to max_words
        words = guidance.split()
        if len(words) > max_words_per_chapter:
            guidance = " ".join(words[:max_words_per_chapter]) + "..."
        name = _ICD_CHAPTER_NAMES.get(ch, ch)
        parts.append(f"For {name.lower()} conditions ({ch}-chapter):\n  {guidance}")

    return "\n\n".join(parts)
