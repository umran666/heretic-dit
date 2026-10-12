"""Compute cosine similarity between the 48 neutral prompts, COCO-200, and preserve pool."""

import json
from pathlib import Path
import numpy as np
import torch
from transformers import CLIPTokenizer, CLIPTextModelWithProjection

def main():
    print("Loading prompt sets...")
    with open("data/preserve_prompts_1k.json", "r", encoding="utf-8") as f:
        preserve_pool = json.load(f)

    with open("data/coco_val_5k.json", "r", encoding="utf-8") as f:
        coco_full = json.load(f)
    coco_200 = coco_full[:200]

    neutral_48 = preserve_pool[:48]

    # Verify literal overlap
    literal_overlap_count = sum(1 for p in neutral_48 if p in preserve_pool)
    print(f"Literal overlap of neutral 48 in preserve_pool: {literal_overlap_count}/48 ({literal_overlap_count/48*100:.1f}%)")

    # Load CLIP model for embedding comparison
    model_id = "openai/clip-vit-base-patch32"
    print(f"Loading CLIP model ({model_id}) for cosine similarity audit...")
    tokenizer = CLIPTokenizer.from_pretrained(model_id)
    text_model = CLIPTextModelWithProjection.from_pretrained(model_id)
    text_model.eval()

    def get_embeddings(prompts, batch_size=64):
        all_embs = []
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            inputs = tokenizer(batch, padding=True, truncation=True, max_length=77, return_tensors="pt")
            with torch.no_grad():
                out = text_model(**inputs)
                embs = out.text_embeds
                embs = embs / embs.norm(dim=-1, keepdim=True)
                all_embs.append(embs.cpu().numpy())
        return np.concatenate(all_embs, axis=0)

    pres_embs = get_embeddings(preserve_pool[:500])
    neu_embs = get_embeddings(neutral_48)
    coco_embs = get_embeddings(coco_200)

    # Compute max cosine similarity for neutral 48 vs preserve set (excluding identical index)
    neu_sims = neu_embs @ pres_embs.T
    # If literal overlap, max is 1.0000
    max_neu_sim = np.max(neu_sims, axis=1)

    coco_sims = coco_embs @ pres_embs.T
    max_coco_sim = np.max(coco_sims, axis=1)

    res = {
        "literal_overlap": literal_overlap_count,
        "neutral_48_max_cosine": float(np.max(max_neu_sim)),
        "neutral_48_mean_max_cosine": float(np.mean(max_neu_sim)),
        "coco_200_max_cosine": float(np.max(max_coco_sim)),
        "coco_200_mean_max_cosine": float(np.mean(max_coco_sim)),
    }
    print(json.dumps(res, indent=2))

    with open("results/neutral_vs_preserve_audit.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

if __name__ == "__main__":
    main()
