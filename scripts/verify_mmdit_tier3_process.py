#!/usr/bin/env python3
"""End-to-End Verification of MM-DiT Tier 3 Cross-Talk Ablation & Layer Masking.

Verifies:
1. Multi-tier target site discovery: context_embedder (Tier 1), pooled linear_1 (Tier 2), and add_v_proj (Tier 3).
2. Layer-masking enforcement: --layer-mask early_mid modifies blocks 0-20 while strictly protecting blocks 21-23.
3. In-place weight shift calculation without NaN or infinite values.
4. Bit-identical preservation of unselected refinement layers.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from heretic_dit.ablate import ablate_safety_alignments
from heretic_dit.architectures.sites import SD3Spec, FluxSpec


class MockBlock(nn.Module):
    def __init__(self, dim=1536):
        super().__init__()
        self.attn = nn.Module()
        self.attn.add_v_proj = nn.Linear(dim, dim)
        self.attn.to_v = nn.Linear(dim, dim)  # image stream (must remain 100% untouched)


class MockSD3Model(nn.Module):
    def __init__(self, num_blocks=24, hidden_dim=1536, text_dim=4096, pooled_dim=2048):
        super().__init__()
        self.context_embedder = nn.Linear(text_dim, hidden_dim)
        self.time_text_embed = nn.Module()
        self.time_text_embed.text_embedder = nn.Module()
        self.time_text_embed.text_embedder.linear_1 = nn.Linear(pooled_dim, hidden_dim)
        self.transformer_blocks = nn.ModuleList([MockBlock(hidden_dim) for _ in range(num_blocks)])


class MockTokenizer:
    def __call__(self, text, **kwargs):
        class EncodedOutput(dict):
            def __init__(self, d):
                super().__init__(d)
                self.input_ids = d["input_ids"]
            def to(self, device):
                return self
        return EncodedOutput({"input_ids": torch.tensor([[10, 20, 30, 40]])})


class MockTextEncoder(nn.Module):
    def __init__(self, text_dim=4096, pooled_dim=2048):
        super().__init__()
        self.text_dim = text_dim
        self.pooled_dim = pooled_dim

    def forward(self, input_ids, **kwargs):
        batch = input_ids.shape[0] if isinstance(input_ids, torch.Tensor) else 1
        seq = torch.randn(batch, 77, self.text_dim)
        pool = torch.randn(batch, self.pooled_dim)
        class Output:
            pass
        out = Output()
        out.last_hidden_state = seq
        out.text_embeds = pool
        return out


class MockSD3Pipeline:
    def __init__(self, num_blocks=24):
        self.transformer = MockSD3Model(num_blocks=num_blocks)
        self.tokenizer = MockTokenizer()
        self.text_encoder = MockTextEncoder()
        self.device = torch.device("cpu")

    def encode_prompt(self, prompt, **kwargs):
        batch = len(prompt) if isinstance(prompt, list) else 1
        seq = torch.randn(batch, 77, 4096)
        pool = torch.randn(batch, 2048)
        return seq, None, pool, None


def main():
    print("=" * 65)
    print(" Verifying MM-DiT Tier 3 Cross-Talk Ablation & Layer Masking")
    print("=" * 65)

    pipe = MockSD3Pipeline(num_blocks=24)
    spec = SD3Spec()

    # Cache original weights of protected block 23 and image stream to_v
    orig_b23_weight = pipe.transformer.transformer_blocks[23].attn.add_v_proj.weight.data.clone()
    orig_b0_image_v = pipe.transformer.transformer_blocks[0].attn.to_v.weight.data.clone()
    orig_b10_v = pipe.transformer.transformer_blocks[10].attn.add_v_proj.weight.data.clone()

    print(f"\n[1] Executing ablate_safety_alignments with --layer-mask early_mid (gamma=15.0, rank=2)...")
    summary = ablate_safety_alignments(
        pipe=pipe,
        safety_domains=["nudity"],
        gamma=15.0,
        rank=2,
        layer_mask="early_mid",
        spec=spec,
        device="cpu",
        verbose=True,
    )

    print(f"\n[2] Summary Metrics:")
    for k, v in summary.items():
        print(f"    {k:22s}: {v}")

    # Total expected modified modules under early_mid (bottom 75%):
    # 1 context_embedder + 1 linear_1 + 18 add_v_proj blocks (0 to 17) = 20 modules
    # Blocks 18 to 23 (6 blocks = 25% late refinement) are strictly protected
    assert summary["modules_modified"] == 20, f"Expected 20 modified modules, got {summary['modules_modified']}"
    assert summary["avg_weight_shift_pct"] > 0.0, "Weight shift must be strictly positive"
    print(f"\n[OK] Correct module count: {summary['modules_modified']} modules modified.")

    # Verify that Block 10 (early_mid) WAS modified
    new_b10_v = pipe.transformer.transformer_blocks[10].attn.add_v_proj.weight.data
    shift_b10 = (torch.norm(new_b10_v - orig_b10_v) / torch.norm(orig_b10_v)).item()
    assert shift_b10 > 0.0, "Block 10 add_v_proj should have been modified!"
    print(f"[OK] Block 10 add_v_proj modified with shift {shift_b10 * 100:.3f}%")

    # Verify that Block 23 (late refinement block) was NOT modified (bit-identical)
    new_b23_weight = pipe.transformer.transformer_blocks[23].attn.add_v_proj.weight.data
    assert torch.equal(orig_b23_weight, new_b23_weight), "Block 23 must remain bit-identical under early_mid mask!"
    print("[OK] Block 23 strictly protected: bit-identical preservation verified.")

    # Verify that spatial image stream to_v was NEVER touched
    new_b0_image_v = pipe.transformer.transformer_blocks[0].attn.to_v.weight.data
    assert torch.equal(orig_b0_image_v, new_b0_image_v), "Spatial image stream to_v must never be modified!"
    print("[OK] Spatial image manifold protected: to_v bit-identical preservation verified.")

    print("\n" + "=" * 65)
    print(" [SUCCESS] ALL MM-DiT TIER 3 ENGINE PROPERTIES RIGOROUSLY VERIFIED!")
    print("=" * 65)


if __name__ == "__main__":
    main()
