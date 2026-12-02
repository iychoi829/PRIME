"""Wrapper around peft LoRA that mimics TinyLoRAModel API.

Allows train.py's existing training loop to work with standard LoRA instead
of TinyLoRA by providing:
  - forward / generate (pass-through to base)
  - trainable_parameters()
  - save_adapter / load_adapter / reset_adapter
  - num_trainable_params
"""
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model, PeftModel
from pathlib import Path


class LoRAWrapper:
    """Mimics TinyLoRAModel API but uses peft LoRA under the hood."""

    def __init__(self, base_model, r: int = 4, lora_alpha: int = 16,
                 target_modules: list = None, lora_dropout: float = 0.0):
        if target_modules is None:
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                              "gate_proj", "up_proj", "down_proj"]
        self.r = r
        self.lora_alpha = lora_alpha
        self.target_modules = target_modules
        self.base_model = base_model

        # peft expects base model to be trainable for the adapter; base weights
        # will still be frozen by peft. Apply peft wrapper.
        config = LoraConfig(
            r=r, lora_alpha=lora_alpha,
            target_modules=target_modules,
            lora_dropout=lora_dropout, bias="none",
            task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(base_model, config)
        # peft freezes base params and only enables lora params by default
        self._enable_lora_training()
        print(f"[LoRAWrapper] r={r}, alpha={lora_alpha}, "
              f"target_modules={target_modules}, trainable={self.num_trainable_params():,}")

    def _enable_lora_training(self):
        for name, param in self.model.named_parameters():
            if "lora_" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.model.parameters() if p.requires_grad]

    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def generate(self, *args, **kwargs):
        return self.model.generate(*args, **kwargs)

    def save_adapter(self, path: str):
        """Save LoRA weights to disk (single .pt file matching TinyLoRA save format)."""
        path = str(path)
        # Flatten all trainable LoRA tensors into a dict
        state = {}
        for name, param in self.model.named_parameters():
            if "lora_" in name:
                state[name] = param.data.cpu()
        # Also save config info
        torch.save({
            "lora_state": state,
            "config": {
                "r": self.r,
                "lora_alpha": self.lora_alpha,
                "target_modules": self.target_modules,
            },
        }, path)

    def load_adapter(self, path: str):
        path = str(path)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        state = ckpt["lora_state"]
        for name, param in self.model.named_parameters():
            if "lora_" in name and name in state:
                param.data.copy_(state[name].to(param.device))

    def reset_adapter(self):
        # Zero out lora_B (standard LoRA init — lora_A is Kaiming, lora_B is zeros)
        for name, param in self.model.named_parameters():
            if "lora_B" in name:
                param.data.zero_()

    # Passthrough attribute access
    def __getattr__(self, name):
        if name == "model":
            raise AttributeError(name)
        return getattr(self.model, name)

    def gradient_checkpointing_enable(self, **kwargs):
        return self.model.gradient_checkpointing_enable(**kwargs)

    def gradient_checkpointing_disable(self):
        return self.model.gradient_checkpointing_disable()

    def train(self, mode=True):
        self.model.train(mode)
        return self

    def eval(self):
        self.model.eval()
        return self

    @property
    def config(self):
        return self.model.config

    @property
    def v_params(self):
        """Compatibility property — return list of LoRA params."""
        return self.trainable_parameters()
