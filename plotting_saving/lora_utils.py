# plotting_saving/lora_utils.py
# LoRA (Low-Rank Adaptation) implementation and helper for applying
# LoRA to PatchTST linear layers. Used for inference-time model loading.
import torch.nn as nn
import math

class LoRALinear(nn.Module):
    def __init__(self, in_features, out_features, r=8, alpha=16, dropout_p=0.0, bias=True):
        super().__init__()
        self.orig_module = nn.Linear(in_features, out_features, bias=bias)

        for param in self.orig_module.parameters():
            param.requires_grad = False

        self.lora_A = nn.Linear(in_features, r, bias=False)
        self.lora_B = nn.Linear(r, out_features, bias=False)
        self.dropout = nn.Dropout(dropout_p)
        self.alpha = alpha
        self.r = r
        self.scaling = alpha / r

        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        orig_output = self.orig_module(x)
        lora_output = self.lora_B(self.dropout(self.lora_A(x))) * self.scaling
        return orig_output + lora_output


def apply_lora(model, args):
    """
    Apply LoRA to specific layers of a PatchTST model based on the provided args.

    Args:
        model: The PatchTST model to apply LoRA on.
        args: An object (usually from Args.json) with attributes:
              - lora_r
              - lora_alpha
              - lora_dropout
              - target_lora_modules (optional)
    """
    rank = getattr(args, "lora_r", 8)
    alpha = getattr(args, "lora_alpha", 1)
    dropout = getattr(args, "lora_dropout", 0.3)
    target_modules = getattr(args, "target_lora_modules", ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"])

    lora_layers = []

    def find_and_replace_linear(module, name):
        for child_name, child in module.named_children():
            full_name = f"{name}.{child_name}" if name else child_name

            if isinstance(child, nn.Linear) and any(target in full_name for target in target_modules):
                lora_layer = LoRALinear(
                    in_features=child.in_features,
                    out_features=child.out_features,
                    r=rank,
                    alpha=alpha,
                    dropout_p=dropout,
                    bias=child.bias is not None
                )

                # Copy the original weights
                lora_layer.orig_module.weight.data.copy_(child.weight.data)
                if child.bias is not None:
                    lora_layer.orig_module.bias.data.copy_(child.bias.data)

                # Replace the original linear with LoRA-enhanced version
                setattr(module, child_name, lora_layer)
                lora_layers.append(lora_layer)

                print(f"Applied LoRA to: {full_name}")
            else:
                find_and_replace_linear(child, full_name)

    find_and_replace_linear(model, "")
    print(f"Total LoRA layers applied: {len(lora_layers)}")
    return model
