import json

with open("random_control_v1_samples/random_control_v1_manifest.json", "r", encoding="utf-8") as f:
    m = json.load(f)

print("| Arm | Direction Source | Alpha | RGB Std (R, G, B) | Gray@tol8 | Dominant Color (Ratio) | File Size | ||dh||/||h|| | Flat Verdict |")
print("|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
for a in m["arms"]:
    r, g, b = a["rgb_std"]
    rgb_s = f"({r:.2f}, {g:.2f}, {b:.2f})"
    dom_col = a["dominant_color"]
    dom_r = a["dominant_color_ratio"] * 100
    gray8 = a["pinned_gray_ratio"]["8"] * 100
    sz = a["file_size_bytes"] / 1024
    rel_norm = a["mean_delta_h_rel_norm"]
    verd = a["flat_card_verdict"]
    print(f"| `{a['arm_id']}` | {a['direction_source']} | {a['alpha']} | {rgb_s} | {gray8:.2f}% | {dom_col} ({dom_r:.1f}%) | {sz:.0f} KB | {rel_norm:.4f} | **{verd}** |")
