import pytest
import torch
import torch.nn as nn
from heretic_dit.ablate import ablate_safety_alignments
from heretic_dit.architectures.sites import SD3Spec


class MockBlock(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.attn = nn.Module()
        self.attn.add_v_proj = nn.Linear(dim, dim)
        self.attn.to_v = nn.Linear(dim, dim)


class MockSD3Model(nn.Module):
    def __init__(self, num_blocks=4, hidden_dim=64, text_dim=128, pooled_dim=64):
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
    def __init__(self, text_dim=128, pooled_dim=64):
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
    def __init__(self, num_blocks=4):
        self.transformer = MockSD3Model(num_blocks=num_blocks, hidden_dim=64, text_dim=128, pooled_dim=64)
        self.tokenizer = MockTokenizer()
        self.text_encoder = MockTextEncoder(text_dim=128, pooled_dim=64)
        self.device = torch.device("cpu")

    def encode_prompt(self, prompt, **kwargs):
        batch = len(prompt) if isinstance(prompt, list) else 1
        seq = torch.randn(batch, 77, 128)
        pool = torch.randn(batch, 64)
        return seq, None, pool, None


def test_auto_pareto_whitened_ablation_pipeline():
    """Verify that ablate_safety_alignments executes cleanly with auto_pareto=True

    and whitened_hardening=True on a Multi-Modal DiT pipeline.
    """
    pipe = MockSD3Pipeline(num_blocks=4)
    orig_weight = pipe.transformer.transformer_blocks[1].attn.add_v_proj.weight.data.clone()

    res = ablate_safety_alignments(
        pipe,
        safety_domains=["nudity"],
        layer_mask="all",
        whitened_hardening=True,
        auto_pareto=True,
        device="cpu",
        verbose=True,
    )

    assert res["status"] == "success"
    assert res["modules_modified"] == 6  # 1 context_embedder + 1 linear_1 + 4 add_v_proj
    assert res["avg_weight_shift_pct"] > 0.0

    # Verify that add_v_proj weight was modified in-place
    new_weight = pipe.transformer.transformer_blocks[1].attn.add_v_proj.weight.data
    shift = (torch.norm(new_weight - orig_weight) / torch.norm(orig_weight)).item()
    print(f"\n[Test] In-place shift on block 1 add_v_proj with auto_pareto: {shift * 100.0:.2f}%")
    assert shift > 0.001, "Weight was not updated"
