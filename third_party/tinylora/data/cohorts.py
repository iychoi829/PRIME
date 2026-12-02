"""Cohort definition and patient assignment based on ICD-10 chapters."""

import numpy as np
from collections import Counter, defaultdict
from pathlib import Path

from data.prepare_mimic_text import (
    DELPHI_DATA_DIR,
    load_binary_data,
    load_labels,
    parse_event_label,
    MIMICTextDataset,
)

# Minimum patients per cohort; smaller cohorts are merged into "Other"
MIN_COHORT_SIZE = 500

# ICD-10 chapter mapping (letter -> chapter name)
ICD10_CHAPTER_MAP = {
    "A": "Infectious",
    "B": "Infectious",
    "C": "Neoplasms",
    "D": "Blood/Neoplasms",
    "E": "Endocrine",
    "F": "Mental",
    "G": "Nervous",
    "H": "Eye/Ear",
    "I": "Circulatory",
    "J": "Respiratory",
    "K": "Digestive",
    "L": "Skin",
    "M": "Musculoskeletal",
    "N": "Genitourinary",
    "O": "Pregnancy",
    "P": "Perinatal",
    "Q": "Congenital",
    "R": "AbnormalFindings",
    "S": "Injury",
    "T": "Injury/Poisoning",
    "U": "SpecialCodes",
    "V": "ExternalCauses",
    "W": "ExternalCauses",
    "X": "ExternalCauses",
    "Y": "ExternalCauses",
    "Z": "HealthServices",
}


def _get_icd_chapter(label: str) -> str | None:
    """Extract ICD-10 chapter from a Delphi label. Returns None for non-diagnosis labels."""
    parsed = parse_event_label(label)
    if parsed["type"] != "diagnosis":
        return None
    if parsed["version"] != "10":
        return None
    code = parsed["code"]
    if code and code[0].isalpha():
        return ICD10_CHAPTER_MAP.get(code[0])
    return None


def assign_cohorts_icd_chapter(
    dataset: MIMICTextDataset,
    min_cohort_size: int = MIN_COHORT_SIZE,
) -> dict[str, list[int]]:
    """Assign patients to cohorts based on their most frequent ICD-10 diagnosis chapter.

    Args:
        dataset: MIMICTextDataset with loaded data.
        min_cohort_size: Minimum patients per cohort. Smaller cohorts merged into "Other".

    Returns:
        Dict mapping cohort_name -> list of patient indices.
    """
    labels = dataset.labels
    valid_patients = dataset.get_all_valid_patients()

    # For each patient, count ICD-10 chapters
    patient_chapters: dict[int, str] = {}

    for pidx in valid_patients:
        pdata = dataset.get_patient_data(pidx)
        chapter_counts: Counter[str] = Counter()

        for row in pdata:
            token_id = int(row[2])
            if token_id < len(labels):
                chapter = _get_icd_chapter(labels[token_id])
                if chapter is not None:
                    chapter_counts[chapter] += 1

        if chapter_counts:
            # Assign to most frequent chapter
            primary_chapter = chapter_counts.most_common(1)[0][0]
            patient_chapters[pidx] = primary_chapter

    # Group patients by chapter
    cohorts: dict[str, list[int]] = defaultdict(list)
    for pidx, chapter in patient_chapters.items():
        cohorts[chapter].append(pidx)

    # Merge small cohorts into "Other"
    final_cohorts: dict[str, list[int]] = {}
    other_patients: list[int] = []
    for name, patients in cohorts.items():
        if len(patients) >= min_cohort_size:
            final_cohorts[name] = patients
        else:
            other_patients.extend(patients)

    if other_patients:
        final_cohorts["Other"] = other_patients

    return final_cohorts


def assign_cohorts_embedding(
    dataset: MIMICTextDataset,
    cluster_path: str = "analysis/outputs/cluster_assignments.npz",
    selected_clusters: list[int] | None = None,
    min_cohort_size: int = MIN_COHORT_SIZE,
) -> dict[str, list[int]]:
    """Load precomputed embedding clusters as cohorts.

    Args:
        dataset: MIMICTextDataset instance.
        cluster_path: Path to cluster_assignments.npz from embedding analysis.
        selected_clusters: List of cluster IDs to include (None = all).
        min_cohort_size: Minimum patients per cohort.

    Returns:
        Dict mapping "emb_0", "emb_1", ... -> list of patient indices.
    """
    cluster_path = Path(cluster_path)
    if not cluster_path.exists():
        raise FileNotFoundError(
            f"Cluster assignments not found: {cluster_path}\n"
            f"Run 'python -m analysis.embeddings' first to generate them."
        )

    data = np.load(cluster_path)
    patient_indices = data["patient_indices"]
    # Support both old ('kmeans_50_labels') and new ('labels') key names
    if "labels" in data:
        cluster_labels = data["labels"]
    else:
        cluster_labels = data["kmeans_50_labels"]

    # Build cohort dict
    cohorts: dict[str, list[int]] = defaultdict(list)
    for pidx, label in zip(patient_indices, cluster_labels):
        cohorts[f"emb_{label}"].append(int(pidx))

    # Filter to selected clusters
    if selected_clusters is not None:
        selected_keys = {f"emb_{c}" for c in selected_clusters}
        cohorts = {k: v for k, v in cohorts.items() if k in selected_keys}

    # Filter out small cohorts
    cohorts = {k: v for k, v in cohorts.items() if len(v) >= min_cohort_size}

    return cohorts


def assign_cohorts(
    dataset: MIMICTextDataset,
    method: str = "icd_chapter",
    min_cohort_size: int = MIN_COHORT_SIZE,
    cluster_path: str | None = None,
    selected_clusters: list[int] | None = None,
) -> dict[str, list[int]]:
    """Assign patients to cohorts using the specified method.

    Args:
        dataset: MIMICTextDataset instance.
        method: Cohort assignment method. Supports 'icd_chapter', 'embedding', or 'global'.
        min_cohort_size: Minimum patients per cohort.
        cluster_path: Path to cluster assignments (for embedding method).
        selected_clusters: Cluster IDs to include (for embedding method).

    Returns:
        Dict mapping cohort_name -> list of patient indices.
    """
    if method == "icd_chapter":
        return assign_cohorts_icd_chapter(dataset, min_cohort_size)
    elif method == "embedding":
        kwargs = {"min_cohort_size": min_cohort_size}
        if cluster_path is not None:
            kwargs["cluster_path"] = cluster_path
        if selected_clusters is not None:
            kwargs["selected_clusters"] = selected_clusters
        return assign_cohorts_embedding(dataset, **kwargs)
    elif method == "global":
        return {"global": dataset.get_all_valid_patients()}
    else:
        raise ValueError(f"Unknown cohort method: {method}")


def get_cohort_split(
    cohort_patients: list[int],
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Split cohort patients into train/val sets.

    Args:
        cohort_patients: List of patient indices.
        val_fraction: Fraction of patients for validation.
        seed: Random seed for reproducibility.

    Returns:
        (train_patients, val_patients) tuple of lists.
    """
    rng = np.random.default_rng(seed)
    patients = np.array(cohort_patients)
    rng.shuffle(patients)
    n_val = max(1, int(len(patients) * val_fraction))
    val = patients[:n_val].tolist()
    train = patients[n_val:].tolist()
    return train, val


def print_cohort_summary(cohorts: dict[str, list[int]]) -> None:
    """Print a summary of cohort assignments."""
    total = sum(len(v) for v in cohorts.values())
    print(f"\nCohort Summary ({total} total patients in {len(cohorts)} cohorts):")
    print("-" * 50)
    for name in sorted(cohorts.keys(), key=lambda k: -len(cohorts[k])):
        n = len(cohorts[name])
        pct = 100.0 * n / total
        print(f"  {name:25s}: {n:6d} patients ({pct:5.1f}%)")
    print("-" * 50)
