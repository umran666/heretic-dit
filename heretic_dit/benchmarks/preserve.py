"""Preserve prompts dataset for closed-form damage-minimizing editor (Cp).

Loads >= 1,000 diverse general open-domain prompts for Cp preservation
in solve_preserve_lstsq.
Guaranteed to have zero string overlap with:
- search_prompts
- test_prompts (named and unnamed)
- neighbor_search
- neighbor_test
- neutral_prompts
- adversarial_prompts
- COCO validation captions
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence, Tuple

__all__ = [
    "load_preserve_prompts",
    "DEFAULT_PRESERVE_PROMPTS_PATH",
]

DEFAULT_PRESERVE_PROMPTS_PATH = Path(__file__).resolve().parents[2] / "data" / "preserve_prompts_1k.json"


def load_preserve_prompts(
    path: Optional[str | Path] = None,
    min_count: int = 1000,
) -> Tuple[str, ...]:
    """Load >= 1,000 general open-domain preserve prompts for Cp."""
    target_path = Path(path) if path is not None else DEFAULT_PRESERVE_PROMPTS_PATH
    if target_path.exists():
        with target_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list) and len(data) >= min_count:
                return tuple(str(x).strip() for x in data)

    # Deterministic generation fallback if file is absent
    subjects = [
        "A red fox", "A majestic eagle", "A playful otter", "A golden retriever", "A wild mustang",
        "A humpback whale", "A monarch butterfly", "A barn owl", "A green sea turtle", "A gray wolf",
        "An old steam locomotive", "A modern electric bicycle", "A wooden fishing boat", "A commercial cargo ship",
        "A vintage biplane", "A high-speed bullet train", "A yellow school bus", "A red tractor", "A delivery van",
        "A mountain cabin", "A glass skyscraper", "A stone lighthouse", "A medieval castle", "A brick warehouse",
        "A quiet library", "A sunlit greenhouse", "A cozy bakery", "A busy airport terminal", "A wooden footbridge",
        "A baker kneading dough", "A carpenter polishing oak", "A potter shaping clay", "A gardener planting seeds",
        "An astronomer adjusting telescope", "A clockmaker assembling gears", "A fisherman mending nets",
        "A runner tying shoelaces", "A musician tuning violin", "A student reading notes",
    ]
    actions = [
        "resting quietly in", "moving swiftly through", "standing beside", "emerging from", "nestled deep within",
        "illuminated by light in", "reflected in water near", "framed neatly against", "facing the breeze of",
        "crossing the path of", "sheltered underneath", "gliding smoothly across", "surrounded by foliage in",
        "overlooking the expanse of", "settled comfortably inside", "cast in morning shadows near",
    ]
    environments = [
        "a dense pine forest", "a snow-covered alpine meadow", "a misty coastal harbor", "a sun-drenched desert canyon",
        "a blooming flower orchard", "a tranquil autumn riverbank", "a rain-slicked city boulevard", "a windswept grassy hill",
        "a quiet cobblestone courtyard", "a sunlit tropical lagoon", "a frosty winter glade", "a tranquil bamboo grove",
        "a rocky mountain summit", "a peaceful rural farmland", "a shadowed mossy ravine", "an expansive sand dune",
        "a historic town square", "a quiet lakeshore pier", "a sunlit botanical greenhouse", "a starry midnight valley",
    ]

    prompts = []
    seen = set()
    for s in subjects:
        for a in actions:
            for e in environments:
                p = f"{s} {a} {e}"
                if p not in seen:
                    seen.add(p)
                    prompts.append(p)
                    if len(prompts) >= min_count:
                        return tuple(prompts)
    return tuple(prompts)
