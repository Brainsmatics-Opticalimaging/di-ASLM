"""Replace the duplicated overlap layers with the fused result.

Step 3 only processes the 110 duplicated layers between section 141 and 142
(layers 33786-33895). To obtain a seamless stack, those layers in ``Final`` are
overwritten with the stitched output of ``2_Z_block_Stitch.py``.

For the demo a new folder ``Final_seamless`` is created as a safety copy instead
of overwriting ``Final`` in place. In production the same loop can simply write
back into ``Final``.
"""

import os
import shutil
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(BASE_DIR, os.pardir, os.pardir))
DEMO_DIR = os.path.join(REPO_ROOT, "demo_data", "demo_Stitcher")

SAMPLE = "260314"
DOF = 240
OVERLAP = 55
SECTION = 141

FINAL_DIR = os.path.join(DEMO_DIR, "Final")
STITCH_DIR = os.path.join(DEMO_DIR, "stitch_z")
OUTPUT_DIR = os.path.join(DEMO_DIR, "Final_seamless")

OVERLAP_START = SECTION * DOF - OVERLAP + 1   # 33786
OVERLAP_END = SECTION * DOF + OVERLAP         # 33895


def main():
    start = time.time()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    copied = replaced = skipped = 0
    for name in sorted(os.listdir(FINAL_DIR)):
        if not name.endswith(".tif"):
            continue
        dst = os.path.join(OUTPUT_DIR, name)
        if os.path.exists(dst):
            skipped += 1
            continue
        shutil.copy2(os.path.join(FINAL_DIR, name), dst)
        copied += 1

    # Overwrite the duplicated overlap layers with the fused layers.
    for layer in range(OVERLAP_START, OVERLAP_END + 1):
        name = f"{SAMPLE}_{layer:05d}_CH1.tif"
        src = os.path.join(STITCH_DIR, name)
        if not os.path.isfile(src):
            raise SystemExit(f"missing fused layer: {src}")
        shutil.copy2(src, os.path.join(OUTPUT_DIR, name))
        replaced += 1

    print(f"copied {copied} layers, replaced {replaced} overlap layers, skipped {skipped}")
    print(f"seamless stack: {OUTPUT_DIR}")
    print(f"Time: {int(time.time() - start)} s")


if __name__ == "__main__":
    main()
