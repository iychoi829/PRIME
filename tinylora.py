"""TinyLoRA: Extreme low-rank adaptation via frozen SVD + trainable scalar projections.

Reference: TinyLoRA paper, Section 4.
"""

import math
import torch
import torch.nn as nn
from typing import Optional


class TinyLoRALayer(nn.Module):
    """TinyLoRA adapter for a single nn.Linear layer.

    Adds a low-rank update: W' = W + U @ Sigma @ R @ V^T
    where R = sum_i(v_i * P_i) is parameterized by a tiny trainable vector v.

    Only v requires gradients. Everything else is frozen.
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        r: int = 2,
        u: int = 1,
        random_seed: int = 42,
        v_vector: Optional[nn.Parameter] = None,
    ):
        """
        Args:
            base_linear: The frozen nn.Linear layer to adapt.
            r: Frozen SVD rank (paper finds r=2 optimal).
            u: Trainable projection dimension (# trainable params per module).
            random_seed: Seed for the fixed random projection tensor P.
            v_vector: Optional shared parameter vector (for weight tying).
                      If None, creates a fresh parameter.
        """
        super().__init__()

        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.r = r
        self.u = u

        # Store the base linear layer (frozen)
        self.base_linear = base_linear
        for param in self.base_linear.parameters():
            param.requires_grad = False

        # Compute truncated SVD on CPU to avoid GPU OOM during init.
        # Only the tiny rank-r buffers are moved to GPU afterwards.
        W = _dequantize_weight(base_linear).float().cpu()
        U_full, S_full, Vh_full = torch.linalg.svd(W, full_matrices=False)
        del W

        # Truncate to rank r
        # U: (out_features, r), S: (r,), Vh: (r, in_features)
        U_trunc = U_full[:, :r].contiguous()
        S_trunc = S_full[:r].contiguous()
        Vh_trunc = Vh_full[:r, :].contiguous()
        del U_full, S_full, Vh_full

        # Store as frozen buffers on the model's device
        device = base_linear.weight.device
        self.register_buffer("U", U_trunc.to(device))   # (out_features, r)
        self.register_buffer("S", S_trunc.to(device))    # (r,)
        self.register_buffer("Vh", Vh_trunc.to(device))  # (r, in_features)

        # Fixed random projection tensor P: (u, r, r)
        # Generate on CPU (generator is CPU-only) then move to match base_linear device
        gen = torch.Generator()
        gen.manual_seed(random_seed)
        P = torch.randn(u, r, r, generator=gen) / math.sqrt(r)
        self.register_buffer("P", P.to(device))

        # Trainable vector v: (u,) — the ONLY trainable parameter
        if v_vector is not None:
            self.v = v_vector
            # Ensure shared v is on the same device as this layer
            if self.v.device != device:
                self.v.data = self.v.data.to(device)
        else:
            self.v = nn.Parameter(torch.zeros(u, device=device))

    def get_delta_weight(self) -> torch.Tensor:
        """Compute the low-rank weight update delta W.

        delta_W = U @ diag(S) @ R @ Vh
        where R = sum_i(v_i * P_i), shape (r, r)
        """
        # R = sum_i v_i * P_i -> (r, r)
        R = torch.einsum("i,ijk->jk", self.v, self.P)

        # delta_W = U @ diag(S) @ R @ Vh
        # = U @ (S.unsqueeze(1) * (R @ Vh))
        SRVh = self.S.unsqueeze(1) * (R @ self.Vh)  # (r, in_features)
        delta_W = self.U @ SRVh  # (out_features, in_features)

        return delta_W

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: base_linear(x) + x @ delta_W^T.

        Avoids materializing the full (out, in) delta_W matrix by decomposing
        through the rank-r bottleneck:
            x @ delta_W^T = x @ (U @ SRVh)^T = (x @ SRVh^T) @ U^T
        The intermediate x @ SRVh^T has shape (..., r) which is tiny (r=2).

        If the parent TinyLoRAModel has _v_overrides set (by a hypernetwork),
        uses the override v instead of self.v, maintaining gradient flow.
        """
        base_out = self.base_linear(x)

        # Use external v override if set (hypernetwork), else use own v param
        v = self.v
        if hasattr(self, '_parent_model') and self._parent_model is not None:
            overrides = self._parent_model._v_overrides
            if overrides is not None:
                v = overrides[self._group_idx]

        # R = sum_i v_i * P_i -> (r, r)
        R = torch.einsum("i,ijk->jk", v, self.P)
        # SRVh: (r, in_features)
        SRVh = self.S.unsqueeze(1) * (R @ self.Vh)

        # Project x down to rank r, then back up — never form (out, in) matrix
        x_proj = x.to(SRVh.dtype) @ SRVh.T   # (..., r)  — tiny
        delta_out = x_proj @ self.U.T          # (..., out_features)

        return base_out + delta_out.to(base_out.dtype)


def _dequantize_weight(linear: nn.Module) -> torch.Tensor:
    """Extract the weight matrix from a linear layer, dequantizing if needed."""
    try:
        import bitsandbytes as bnb
        if isinstance(linear, bnb.nn.Linear4bit):
            # Dequantize 4-bit weight back to float
            return bnb.functional.dequantize_4bit(
                linear.weight.data, linear.weight.quant_state
            )
    except ImportError:
        pass
    return linear.weight.data


def _is_linear(module: nn.Module) -> bool:
    """Check if a module is a linear layer (including quantized variants)."""
    if isinstance(module, nn.Linear):
        return True
    try:
        import bitsandbytes as bnb
        if isinstance(module, (bnb.nn.Linear4bit, bnb.nn.Linear8bitLt)):
            return True
    except ImportError:
        pass
    return False


# Default target modules for Qwen2.5 / LLaMA-style architectures
DEFAULT_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]


class TinyLoRAModel(nn.Module):
    """Wraps a HuggingFace model with TinyLoRA adapters on selected linear layers.

    Freezes all base model parameters and adds tiny trainable v vectors.
    """

    def __init__(
        self,
        base_model: nn.Module,
        r: int = 2,
        u: int = 1,
        n_tie: int = 1,
        target_modules: Optional[list[str]] = None,
        random_seed: int = 42,
    ):
        """
        Args:
            base_model: Pre-trained HuggingFace model.
            r: Frozen SVD rank per TinyLoRA layer.
            u: Trainable projection dimension per module group.
            n_tie: Weight tying factor. Every n_tie modules share the same v vector.
                   n_tie=1: each module has its own v (most expressive).
                   n_tie=num_modules: all share one v (most compressed).
            target_modules: Names of linear layers to adapt (substring match).
            random_seed: Seed for random projections.
        """
        super().__init__()

        self.base_model = base_model
        self.r = r
        self.u = u
        self.n_tie = n_tie
        self.target_modules = target_modules or DEFAULT_TARGET_MODULES
        self.random_seed = random_seed

        # Freeze all base model parameters
        for param in self.base_model.parameters():
            param.requires_grad = False

        # Find and replace target modules with TinyLoRA layers
        self.tinylora_layers: list[TinyLoRALayer] = []
        self.v_params: nn.ParameterList = nn.ParameterList()

        # v14 hypernetwork support: external v overrides
        self._v_overrides: list[torch.Tensor] | None = None

        self._replace_linear_layers()

    def _find_target_modules(self) -> list[tuple[str, nn.Module, str]]:
        """Find all linear layers matching target_modules.

        Returns list of (parent_path, parent_module, attr_name) tuples.
        """
        targets = []
        for name, module in self.base_model.named_modules():
            if _is_linear(module):
                for target_name in self.target_modules:
                    if target_name in name:
                        # Split name into parent path and attribute
                        parts = name.rsplit(".", 1)
                        if len(parts) == 2:
                            parent_path, attr_name = parts
                            parent = dict(self.base_model.named_modules())[parent_path]
                        else:
                            parent = self.base_model
                            attr_name = parts[0]
                        targets.append((name, parent, attr_name))
                        break
        return targets

    def _replace_linear_layers(self):
        """Replace target linear layers with TinyLoRA layers."""
        targets = self._find_target_modules()
        num_modules = len(targets)

        if num_modules == 0:
            raise ValueError(
                f"No target modules found matching {self.target_modules}. "
                f"Check model architecture."
            )

        # Create shared v vectors based on weight tying
        num_groups = math.ceil(num_modules / self.n_tie)
        shared_vs = []
        for g in range(num_groups):
            v = nn.Parameter(torch.zeros(self.u))
            shared_vs.append(v)
            self.v_params.append(v)

        # Replace each target module
        for idx, (name, parent, attr_name) in enumerate(targets):
            base_linear = getattr(parent, attr_name)
            group_idx = idx // self.n_tie
            v_vector = shared_vs[group_idx]

            lora_layer = TinyLoRALayer(
                base_linear=base_linear,
                r=self.r,
                u=self.u,
                random_seed=self.random_seed + idx,  # unique seed per layer
                v_vector=v_vector,
            )
            # v14: back-reference + group index for hypernetwork overrides.
            # Use object.__setattr__ to avoid registering _parent_model as a
            # submodule (which would create circular references and cause
            # infinite recursion in .train()/.eval()/.to() calls).
            object.__setattr__(lora_layer, '_parent_model', self)
            object.__setattr__(lora_layer, '_group_idx', group_idx)

            setattr(parent, attr_name, lora_layer)
            self.tinylora_layers.append(lora_layer)

        self._num_modules = num_modules
        self._num_groups = num_groups

    def set_v_overrides(self, v_flat: torch.Tensor, additive: bool = False):
        """Set external v overrides from a hypernetwork output.

        The v_flat tensor (num_groups * u,) is split into num_groups chunks
        of size u and stored as _v_overrides. Each TinyLoRALayer reads its
        chunk via _group_idx during forward(). Gradient flows back through
        the split operation to the hypernetwork.

        Args:
            v_flat: (num_groups * u,) tensor from hypernetwork.
            additive: If True, v_override = v_params (frozen) + v_flat (delta).
                This preserves warmup-learned formatting knowledge while adding
                per-patient personalization from the hypernetwork.
                Gradient flows only through v_flat (the delta).
        """
        deltas = list(v_flat.split(self.u, dim=0))
        if additive:
            # v_final = v_base (detached, no grad) + v_delta (from hypernetwork, has grad)
            self._v_overrides = [
                param.detach() + delta
                for param, delta in zip(self.v_params, deltas)
            ]
        else:
            self._v_overrides = deltas

    def clear_v_overrides(self):
        """Clear external v overrides, reverting to stored v_params."""
        self._v_overrides = None

    def forward(self, *args, **kwargs):
        """Forward pass through the adapted model."""
        return self.base_model(*args, **kwargs)

    def generate(self, *args, **kwargs):
        """Delegate generation to the base model (which now has TinyLoRA layers installed)."""
        return self.base_model.generate(*args, **kwargs)

    def trainable_parameters(self) -> list[nn.Parameter]:
        """Return only the trainable v parameters."""
        return list(self.v_params)

    def num_trainable_params(self) -> int:
        """Total number of trainable scalar parameters."""
        return sum(p.numel() for p in self.v_params)

    def save_adapter(self, path: str):
        """Save only the tiny adapter weights (v vectors)."""
        state = {
            "v_params": [p.data.cpu() for p in self.v_params],
            "config": {
                "r": self.r,
                "u": self.u,
                "n_tie": self.n_tie,
                "target_modules": self.target_modules,
                "random_seed": self.random_seed,
                "num_modules": self._num_modules,
                "num_groups": self._num_groups,
            },
        }
        torch.save(state, path)

    def load_adapter(self, path: str):
        """Load adapter weights from a saved file."""
        state = torch.load(path, map_location="cpu", weights_only=True)
        for param, saved in zip(self.v_params, state["v_params"]):
            param.data.copy_(saved)

    def reset_adapter(self):
        """Reset all v vectors to zero (fresh adapter)."""
        for p in self.v_params:
            p.data.zero_()

    def summary(self) -> str:
        """Return a summary string of the adapter configuration."""
        total = self.num_trainable_params()
        return (
            f"TinyLoRA Config:\n"
            f"  SVD rank (r):        {self.r}\n"
            f"  Trainable dim (u):   {self.u}\n"
            f"  Weight tying (n_tie):{self.n_tie}\n"
            f"  Target modules:      {self.target_modules}\n"
            f"  Num adapted layers:  {self._num_modules}\n"
            f"  Num param groups:    {self._num_groups}\n"
            f"  Total trainable:     {total} parameters\n"
            f"  Adapter size:        ~{total * 4} bytes (float32)"
        )
