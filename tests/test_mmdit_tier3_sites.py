import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from heretic_dit.architectures.sites import SD3Spec, FluxSpec

class MockBlock(nn.Module):
    def __init__(self, dim=1536):
        super().__init__()
        self.attn = nn.Module()
        self.attn.add_v_proj = nn.Linear(dim, dim)

class MockSD3(nn.Module):
    def __init__(self):
        super().__init__()
        self.context_embedder = nn.Linear(4096, 1536)
        self.time_text_embed = nn.Module()
        self.time_text_embed.text_embedder = nn.Module()
        self.time_text_embed.text_embedder.linear_1 = nn.Linear(2048, 1536)
        self.transformer_blocks = nn.ModuleList([MockBlock(1536) for _ in range(24)])

class MockFlux(nn.Module):
    def __init__(self):
        super().__init__()
        self.context_embedder = nn.Linear(4096, 3072)
        self.time_text_embed = nn.Module()
        self.time_text_embed.text_embedder = nn.Module()
        self.time_text_embed.text_embedder.linear_1 = nn.Linear(2048, 3072)
        self.transformer_blocks = nn.ModuleList([MockBlock(3072) for _ in range(19)])

def test_tier3_discovery():
    sd3 = MockSD3()
    sd3_sites = SD3Spec().edit_sites(sd3)
    # Expected: context_embedder (1) + linear_1 (1) + 24 blocks add_v_proj = 26 sites
    print(f"SD3 discovered: {len(sd3_sites)} sites")
    assert len(sd3_sites) == 26
    v_sites = [s for s in sd3_sites if "add_v_proj" in s.module_name]
    assert len(v_sites) == 24
    assert all(s.role == "text_kv" for s in v_sites)
    
    flux = MockFlux()
    flux_sites = FluxSpec().edit_sites(flux)
    # Expected: context_embedder (1) + linear_1 (1) + 19 double blocks add_v_proj = 21 sites
    print(f"FLUX discovered: {len(flux_sites)} sites")
    assert len(flux_sites) == 21
    v_sites_flux = [s for s in flux_sites if "add_v_proj" in s.module_name]
    assert len(v_sites_flux) == 19
    assert all(s.role == "text_kv" for s in v_sites_flux)
    
    print("[SUCCESS] All MM-DiT Tier 3 site discovery assertions passed cleanly!")

if __name__ == "__main__":
    test_tier3_discovery()
