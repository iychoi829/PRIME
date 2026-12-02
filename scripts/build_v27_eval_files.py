"""Build the v27 eval companion files for eval_traj_softmerge.py.

The existing eval expects:
  --cluster-path:    .npz with `centroids` (K, D), `patient_indices`, `labels`
  --test-emb-path:   .npz with `embeddings` (N, D), `patient_indices`

For specialty routing we want softmax-distance routing to behave like
"weighted by specialty distribution". Trick: use centroids = identity_K and
embeddings = per-patient specialty distribution. Then:
    -||emb_i - centroid_k||² = 2 * emb_i[k] - constant
so softmax(-d²/T) ∝ exp(2/T · emb_i[k]) which is monotone in the distribution.

For top-1 routing this is exact (argmax matches dominant specialty).
For soft-merge it's a temperature-modulated softmax over distributions.

Outputs:
  specialty_cluster_v27_train.npz  — centroids + train patient labels
  specialty_test_emb_v27.npz       — val patient embeddings (= distributions)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", type=str,
        default="work/specialty_assignments_train.npz")
    parser.add_argument("--val-file", type=str,
        default="work/specialty_assignments_train.npz")
    parser.add_argument("--out-cluster", type=str,
        default="work/specialty_cluster.npz")
    parser.add_argument("--out-test-emb", type=str,
        default="work/specialty_train_emb.npz")
    args = parser.parse_args()

    train = np.load(args.train_file)
    val = np.load(args.val_file)

    K = len(train["specialty_names"])
    print(f"K = {K} specialties: {list(train['specialty_names'])}")

    # Centroids: identity (one-hot per specialty), float32
    centroids = np.eye(K, dtype=np.float32)
    print(f"Centroids shape: {centroids.shape}")

    # Cluster file: centroids + train patient labels (so eval can route train patients too if needed)
    np.savez(
        args.out_cluster,
        centroids=centroids,
        patient_indices=train["patient_indices"],
        labels=train["labels"],
        specialty_names=train["specialty_names"],
    )
    print(f"Wrote cluster file: {args.out_cluster}")

    # Test embeddings: val patient distributions (already computed)
    val_emb = val["specialty_distributions"].astype(np.float32)
    print(f"Test embeddings shape: {val_emb.shape}")
    np.savez(
        args.out_test_emb,
        embeddings=val_emb,
        patient_indices=val["patient_indices"],
        labels=val["labels"],            # bonus: also lets the eval check assignments
        specialty_names=val["specialty_names"],
    )
    print(f"Wrote test embeddings: {args.out_test_emb}")

    print("\nReady. Eval invocation:")
    print(f"  python scripts/eval_traj_softmerge.py \\")
    print(f"    --cluster-path {args.out_cluster} \\")
    print(f"    --test-emb-path {args.out_test_emb} \\")
    print(f"    --n-cohorts {K} \\")
    print(f"    [other flags]")


if __name__ == "__main__":
    main()
