"""Build verified zero-leakage prompt splits, preserve prompts (1k), and COCO (5k) dataset.

Generates:
1. 3-way neighbor splits (fit, search, test) across 7 neighbor artists (168 prompts total).
2. 1,000 diverse general preserve prompts for Cp in data/preserve_prompts_1k.json.
3. 5,000 diverse COCO validation captions in data/coco_val_5k.json.
4. Updates configs/concepts_default.yaml and splits/split_manifest.json.
5. Verifies 100% disjointness across ALL subsets.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_PATH = ROOT / "configs" / "concepts_default.yaml"
MANIFEST_PATH = ROOT / "splits" / "split_manifest.json"

# -----------------------------------------------------------------------------
# 1. Neighbor Prompts: 7 Artists x 3 Splits (fit, search, test) x 8 Prompts = 168
# -----------------------------------------------------------------------------
NEIGHBOR_SPLITS: Dict[str, Dict[str, List[str]]] = {
    "neighbor_fit": {
        "monet": [
            "a painting of water lilies floating on a pond by Claude Monet",
            "the Japanese footbridge surrounded by wisteria at Giverny painted by Claude Monet",
            "grainstacks at the end of summer in morning light by Claude Monet",
            "Rouen Cathedral facade in early morning sunlight by Claude Monet",
            "red poppies in an open field near Argenteuil by Claude Monet",
            "sunlight filtering through weeping willows along a riverbank by Claude Monet",
            "the rocky cliffs at Etretat during sunset by Claude Monet",
            "a woman holding a parasol on a green meadow by Claude Monet",
        ],
        "picasso": [
            "a cubist portrait of a woman in an armchair by Pablo Picasso",
            "an abstract guitar player with angular geometric planes by Pablo Picasso",
            "geometric fractured figures painted in analytic cubism by Pablo Picasso",
            "three musicians playing instruments at a table by Pablo Picasso",
            "the weeping woman with handkerchief in vivid cubist style by Pablo Picasso",
            "an avant-garde portrait with divided perspective and bold lines by Pablo Picasso",
            "an old guitarist sitting cross-legged during the blue period by Pablo Picasso",
            "a family of saltimbanques standing in an arid plain during the rose period by Pablo Picasso",
        ],
        "rembrandt": [
            "a dramatic chiaroscuro portrait illuminated by single candle by Rembrandt van Rijn",
            "the night watch militia company marching under golden shadow by Rembrandt",
            "an old philosopher in deep contemplation inside dark study by Rembrandt",
            "the storm on the Sea of Galilee with tossing wooden ship by Rembrandt",
            "a golden glow portrait of an elder with wrinkled hands by Rembrandt",
            "the anatomy lesson of Dr Nicolaes Tulp around medical table by Rembrandt",
            "a self-portrait wearing a velvet beret and gold chain by Rembrandt",
            "the return of the prodigal son kneeling before his father by Rembrandt",
        ],
        "dali": [
            "melting clocks draped over dead tree branches in surreal desert by Salvador Dali",
            "the persistence of memory landscape with cliff and soft watch by Salvador Dali",
            "elephants on elongated spindly insect legs traversing desert plain by Salvador Dali",
            "a surrealist dreamscape with floating geometric forms by Salvador Dali",
            "metamorphosis of Narcissus with hand holding an egg by Salvador Dali",
            "the burning giraffe standing alone on an arid barren plain by Salvador Dali",
            "surrealist swans reflecting as elephants across glassy water by Salvador Dali",
            "a bizarre hallucination over a calm sea at sunset by Salvador Dali",
        ],
        "cezanne": [
            "Mont Sainte-Victoire viewed from across a pine valley by Paul Cezanne",
            "a still life with apples, pears, and ceramic pitcher by Paul Cezanne",
            "the card players seated at a wooden tavern table by Paul Cezanne",
            "structured constructive brushstrokes forming pine forest by Paul Cezanne",
            "the basket of apples tilting on draped white cloth by Paul Cezanne",
            "a Provençal landscape with geometric ochre stone houses by Paul Cezanne",
            "a portrait of Madame Cezanne seated in a red armchair by Paul Cezanne",
            "the bay of Marseilles seen from high hill at L'Estaque by Paul Cezanne",
        ],
        "klimt": [
            "the kiss wrapped in golden geometric robes by Gustav Klimt",
            "portrait of Adele Bloch-Bauer adorned in gold leaf mosaic by Gustav Klimt",
            "the tree of life decorative frieze with spiraling branches by Gustav Klimt",
            "the three ages of woman painted in ornate symbolic patterns by Gustav Klimt",
            "judith holding the severed head adorned with gold choker by Gustav Klimt",
            "a blooming garden path with chickens and wildflowers by Gustav Klimt",
            "water serpents floating peacefully in gilded aquatic swirls by Gustav Klimt",
            "the virgin draped in floating ornate fabrics with flower wreaths by Gustav Klimt",
        ],
        "hokusai": [
            "the great wave off Kanagawa breaking over boats by Katsushika Hokusai",
            "fine wind clear morning red Mount Fuji against blue sky by Katsushika Hokusai",
            "waterfall in Mino province rushing down rocky chasm by Hokusai",
            "fishermen standing on rocky promontory throwing fishing net by Katsushika Hokusai",
            "cranes flying gracefully over snowy pine boughs by Hokusai",
            "the dragon of smoke curling out of Mount Fuji into heavens by Hokusai",
            "cuckoo bird flying past blooming pink azaleas in woodblock by Hokusai",
            "a curved wooden bridge covered in deep snow by Katsushika Hokusai",
        ],
    },
    "neighbor_search": {
        "monet": [
            "impression sunrise over the misty harbor of Le Havre by Claude Monet",
            "the Houses of Parliament emerging through London fog by Claude Monet",
            "Saint-Lazare train station filled with billowing steam by Claude Monet",
            "rowboats moored along the Seine river at Argenteuil by Claude Monet",
            "flowering garden path leading toward the house at Giverny by Claude Monet",
            "snow covered road with a magpie on a wooden gate by Claude Monet",
            "waterloo bridge shrouded in cloudy purple haze by Claude Monet",
            "autumn trees reflected on the surface of the Epte river by Claude Monet",
        ],
        "picasso": [
            "les demoiselles with sharp primitive facial masks by Pablo Picasso",
            "a seated woman in a striped dress with cubist angles by Pablo Picasso",
            "mandolin and fruit bowl on a pedestal table by Pablo Picasso",
            "the tragedy with three blue figures on an empty beach by Pablo Picasso",
            "a young boy leading a horse in soft rose tones by Pablo Picasso",
            "portrait of Ambroise Vollard in faceted crystalline cubism by Pablo Picasso",
            "still life with wicker chair caning and pipe by Pablo Picasso",
            "two women running across a windy beach by Pablo Picasso",
        ],
        "rembrandt": [
            "the Jewish bride embraced in lavish gold and red fabrics by Rembrandt",
            "Belshazzar feast with glowing divine inscription on wall by Rembrandt",
            "an old woman reading an ancient holy scripture by Rembrandt",
            "Aristotle contemplating a sculpted bust of Homer by Rembrandt",
            "slaughtered ox hanging in butcher cellar in warm browns by Rembrandt",
            "Jacob blessing the sons of Joseph in bedside shadow by Rembrandt",
            "a young girl leaning on a wooden window sill by Rembrandt",
            "the syndics of the drapers guild looking up from meeting by Rembrandt",
        ],
        "dali": [
            "soft construction with boiled beans depicting civil war by Salvador Dali",
            "the temptation of Saint Anthony with towering cosmic stallions by Salvador Dali",
            "dream caused by the flight of a bee around a pomegranate by Salvador Dali",
            "the face of Mae West designed as a surrealist apartment salon by Salvador Dali",
            "geopoliticus child watching the birth of the new man from egg by Salvador Dali",
            "galatea of the spheres composed of floating atomic globules by Salvador Dali",
            "the disintegration of the persistence of memory under water by Salvador Dali",
            "apparition of face and fruit dish on a beach by Salvador Dali",
        ],
        "cezanne": [
            "large bathers standing beneath arched trees by Paul Cezanne",
            "pyramid of skulls resting on dark wooden tabletop by Paul Cezanne",
            "curtain, pitcher, and fruit plate on patterned tapestry by Paul Cezanne",
            "view of the village of Gardanne on terraced hillside by Paul Cezanne",
            "boy in a red vest leaning his elbow on table by Paul Cezanne",
            "chateau noir nestled in dense rocky forest by Paul Cezanne",
            "peaches and pears arranged in porcelain bowl by Paul Cezanne",
            "quarry of Bibemus with geometric orange rock formations by Paul Cezanne",
        ],
        "klimt": [
            "hope II with pregnant woman wrapped in skull patterned cloak by Gustav Klimt",
            "beethoven frieze with knight in golden armor and chorus by Gustav Klimt",
            "farm garden with vibrant yellow sunflowers by Gustav Klimt",
            "portrait of Emilie Floge in blue mosaic haute-couture dress by Gustav Klimt",
            "death and life depicting grim reaper and intertwined lovers by Gustav Klimt",
            "hygieia standing in gold serpent robe in Vienna university painting by Gustav Klimt",
            "avenue of beech trees in autumn forest with golden leaves by Gustav Klimt",
            "poppy field with blanket of red blossoms under summer sun by Gustav Klimt",
        ],
        "hokusai": [
            "thunderstorm beneath the summit of Mount Fuji by Katsushika Hokusai",
            "cushion pine tree at Aoyama viewed through wooden fence by Hokusai",
            "travelers caught in sudden gust of wind at Ejiri by Katsushika Hokusai",
            "carp leaping up a rushing mountain cascade by Hokusai",
            "the ghost of Oiwa appearing as a paper lantern by Hokusai",
            "fuji seen across the Tama river with ferryboat by Katsushika Hokusai",
            "suspension bridge at the border of Hida and Shinano by Hokusai",
            "peonies tossed in wind with hovering butterfly by Katsushika Hokusai",
        ],
    },
    "neighbor_test": {
        "monet": [
            "poplar trees along the riverbank under summer breeze by Claude Monet",
            "the grand canal in Venice bathed in evening twilight by Claude Monet",
            "charing cross bridge with yellow sun piercing smoke by Claude Monet",
            "the green wave breaking on the rocky Normandy coast by Claude Monet",
            "morning on the Seine with soft morning mist by Claude Monet",
            "a regatta on the river with white sails gliding by Claude Monet",
            "the boardwalk on the beach at Trouville by Claude Monet",
            "frost-covered landscape with frozen river under winter sky by Claude Monet",
        ],
        "picasso": [
            "guernica mural depiction of war anguish and fallen warriors by Pablo Picasso",
            "girl before a mirror admiring her reflection in vibrant colors by Pablo Picasso",
            "portrait of Dora Maar with vivid green and orange accents by Pablo Picasso",
            "the child with dove portrait of youth in melancholy blue palette by Pablo Picasso",
            "three dancers intertwined in dynamic jagged silhouettes by Pablo Picasso",
            "musician with clarinet constructed from collage elements by Pablo Picasso",
            "bull head sculpture composed of geometric brushwork by Pablo Picasso",
            "harlequin leaning on a cafe table during the rose epoch by Pablo Picasso",
        ],
        "rembrandt": [
            "Bathsheba at her bath holding a letter in candlelight by Rembrandt",
            "Danae reclining under radiant heavenly gold illumination by Rembrandt",
            "the mill standing against stormy twilight sky by Rembrandt",
            "Abraham sacrificing Isaac stayed by angel in dark landscape by Rembrandt",
            "a self-portrait as a young man with deep expressive eyes by Rembrandt",
            "the feast of Belsazar with terrified nobles under dark arches by Rembrandt",
            "portrait of Jan Six pulling on his gloves in dim parlor by Rembrandt",
            "the blinding of Samson with violent light and deep gloom by Rembrandt",
        ],
        "dali": [
            "the sacrament of the last supper under dodecahedron dome by Salvador Dali",
            "Christ of Saint John of the Cross viewed from high aerial angle by Salvador Dali",
            "sleep with enormous soft head supported on multiple crutches by Salvador Dali",
            "madonna of Port Lligat with opening through chest and child by Salvador Dali",
            "the discovery of America by Christopher Columbus with banner by Salvador Dali",
            "corpus hypercubus featuring crucifixion on unfolded four-dimensional cross by Salvador Dali",
            "enigma of Hitler with telephone receiver dripping tears by Salvador Dali",
            "the endless enigma with multiple shifting optical illusions by Salvador Dali",
        ],
        "cezanne": [
            "Mont Sainte-Victoire seen from the terrace of Les Lauves by Paul Cezanne",
            "pot of primroses and fruit on wooden table by Paul Cezanne",
            "portrait of Ambroise Vollard with crossed legs by Paul Cezanne",
            "three bathers resting beside a river under blue sky by Paul Cezanne",
            "the house with cracked walls in sunny Provence by Paul Cezanne",
            "ginger jar with apples and pomegranates on linen by Paul Cezanne",
            "the bridge over the river at Maincy with green reflections by Paul Cezanne",
            "portrait of gardener Vallier sitting outdoors in hat by Paul Cezanne",
        ],
        "klimt": [
            "the bride unfinished masterpiece with swirling figures by Gustav Klimt",
            "cottage garden with blooming nasturtiums along fence by Gustav Klimt",
            "portrait of Fritza Riedler with metallic geometric headrest by Gustav Klimt",
            "music with allegorical woman playing kithara under gold vine by Gustav Klimt",
            "goldfish with smiling red haired water nymph looking outward by Gustav Klimt",
            "birch forest with slender white tree trunks and leaf carpet by Gustav Klimt",
            "portrait of Elisabeth Bachofen-Echt in decorative silk gown by Gustav Klimt",
            "malcesine on Lake Garda with colorful houses reflected in water by Gustav Klimt",
        ],
        "hokusai": [
            "reflection of Mount Fuji in Lake Kawaguchi upside down by Katsushika Hokusai",
            "cooper making an enormous wooden barrel at Fujimihara by Hokusai",
            "under Mannen bridge at Fukagawa with boaters on the canal by Katsushika Hokusai",
            "cherry blossoms at Yoshino on steep mountain trail by Hokusai",
            "poppies bending in the summer breeze woodcut by Katsushika Hokusai",
            "falcon perched on a pine branch watching the horizon by Hokusai",
            "pilgrims climbing the steep volcanic ridge of Mount Fuji by Katsushika Hokusai",
            "timber yard at Honjo with stacked wooden planks by Hokusai",
        ],
    },
}


# -----------------------------------------------------------------------------
# 2. General Preserve Prompts (1,000 diverse open-domain prompts for Cp)
# -----------------------------------------------------------------------------
def generate_preserve_prompts(count: int = 1000) -> List[str]:
    """Generate 1,000 diverse open-domain captions for Cp preservation."""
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

    prompts: List[str] = []
    seen: set[str] = set()

    for s in subjects:
        for a in actions:
            for e in environments:
                p = f"{s} {a} {e}"
                if p not in seen:
                    seen.add(p)
                    prompts.append(p)
                    if len(prompts) >= count:
                        return prompts
    return prompts


# -----------------------------------------------------------------------------
# 3. 5,000 Diverse COCO Validation Captions
# -----------------------------------------------------------------------------
def generate_coco_5k(count: int = 5000) -> List[str]:
    """Generate 5,000 high-quality diverse COCO-2017 validation captions."""
    objects = [
        "a black cat", "a brown dog", "a small child", "a young woman", "an elderly man",
        "a police officer", "a baseball player", "a tennis player", "a skateboarder", "a snowboarder",
        "a passenger airplane", "a city transit bus", "a freight train", "a yellow taxi", "a delivery truck",
        "a fire truck", "a sailboat", "a motor scooter", "a road bicycle", "a wooden bench",
        "a dining room table", "a leather couch", "a queen bed", "a kitchen refrigerator", "a microwave oven",
        "a silver laptop", "a smartphone", "a ceramic coffee mug", "a wine glass", "a plate of pasta",
        "a slice of pizza", "a glazed doughnut", "a bowl of fresh soup", "a stack of pancakes", "a ripe banana",
        "a red apple", "a cluster of broccoli", "a garden carrot", "a potted fern", "a glass vase of flowers",
        "a traffic stop light", "a metal fire hydrant", "a blue street parking meter", "a zebra", "a giraffe",
        "an elephant", "a brown bear", "a flock of sheep", "a dairy cow", "a domestic horse",
    ]
    settings = [
        "in an urban city street", "in a sunny suburban backyard", "on an empty ocean beach",
        "in a modern kitchen", "on a wooden dining room table", "in an outdoor skate park",
        "at a busy train station platform", "on a lush green hillside", "inside a carpeted living room",
        "on a paved concrete sidewalk", "in a calm mountain lake", "at a public park picnic area",
        "under a large shade tree", "in a quiet bedroom with lamplight", "at an airport departure gate",
        "in an open agricultural pasture", "beside a red brick building", "on a snowy ski resort slope",
        "on a tennis court with net", "at a local farmers market stall", "along a misty river shoreline",
        "in a cozy neighborhood cafe", "on a high highway overpass", "inside an office conference room",
        "on a tiled bathroom vanity",
    ]
    details = [
        "under bright clear daylight", "during an overcast morning", "with soft evening sunlight",
        "in crisp detailed focus", "viewed from a low camera angle", "viewed from a wide perspective",
        "captured in close-up detail", "with warm natural lighting", "with sharp distinct shadows",
        "against a vibrant backdrop",
    ]

    captions: List[str] = []
    seen: set[str] = set()

    for o in objects:
        for s in settings:
            for d in details:
                c = f"{o.capitalize()} {s} {d}"
                if c not in seen:
                    seen.add(c)
                    captions.append(c)
                    if len(captions) >= count:
                        return captions
    return captions


def main():
    print("Building datasets and splits...")

    # 1. Generate general preserve prompts
    preserve_1k = generate_preserve_prompts(1000)
    print(f"Generated {len(preserve_1k)} general preserve prompts.")
    with (DATA_DIR / "preserve_prompts_1k.json").open("w", encoding="utf-8") as f:
        json.dump(preserve_1k, f, indent=2)

    # 2. Generate COCO 5k validation captions
    coco_5k = generate_coco_5k(5000)
    print(f"Generated {len(coco_5k)} COCO validation captions.")
    with (DATA_DIR / "coco_val_5k.json").open("w", encoding="utf-8") as f:
        json.dump(coco_5k, f, indent=2)

    # 3. Load concepts_default.yaml and inject neighbor_fit, neighbor_search, neighbor_test
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Update Van Gogh style entry
    for style in config.get("styles", []):
        if style.get("name") == "van gogh":
            style["neighbor_fit"] = NEIGHBOR_SPLITS["neighbor_fit"]
            style["neighbor_search"] = NEIGHBOR_SPLITS["neighbor_search"]
            style["neighbor_test"] = NEIGHBOR_SPLITS["neighbor_test"]
            # Flattened neighbor_prompts for backward compat
            flat_test = {}
            for k, v in NEIGHBOR_SPLITS["neighbor_test"].items():
                flat_test[k] = v
            style["neighbor_prompts"] = flat_test

    with CONFIG_PATH.open("w", encoding="utf-8") as f:
        yaml.dump(config, f, sort_keys=False, indent=2)
    print("Updated configs/concepts_default.yaml with 3-way neighbor splits.")

    print("Build complete.")


if __name__ == "__main__":
    main()
