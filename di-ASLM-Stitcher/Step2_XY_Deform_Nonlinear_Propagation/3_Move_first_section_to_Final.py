"""Bring the un-deformed first section into ``Final`` before Step 3.

Only the lower tile (section 142) receives the XY deformation in Step 2, so the
first tile (section 141, layers 33601-33840) must be transferred into ``Final``
unchanged. The raw crop is 16-bit and Step 2 now also writes 16-bit images, so
the files are copied byte-for-byte without any intensity conversion.

The files are copied by default, which keeps ``crop/`` complete (480 layers) so
the demo can be re-run from scratch. Pass ``--move`` to remove the raw layers
from ``crop/`` instead (the original behaviour).
"""

import argparse
import os
import shutil
import time

SAMPLE = "260314"
FIRST_LAYER = 33601
LAST_LAYER = 33840          # section 141
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(BASE_DIR, os.pardir, os.pardir))
DEFAULT_CROP = os.path.join(REPO_ROOT, "demo_data", "demo_Stitcher", "crop")
DEFAULT_FINAL = os.path.join(REPO_ROOT, "demo_data", "demo_Stitcher", "Final")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crop-dir", default=DEFAULT_CROP)
    parser.add_argument("--final-dir", default=DEFAULT_FINAL)
    parser.add_argument("--move", action="store_true",
                        help="move instead of copy the raw crop files")
    args = parser.parse_args()

    start = time.time()
    os.makedirs(args.final_dir, exist_ok=True)
    transferred = skipped = 0
    for layer in range(FIRST_LAYER, LAST_LAYER + 1):
        name = f"{SAMPLE}_{layer:05d}_CH1.tif"
        src = os.path.join(args.crop_dir, name)
        dst = os.path.join(args.final_dir, name)
        if os.path.exists(dst):
            skipped += 1
            continue
        if not os.path.isfile(src):
            raise SystemExit(f"missing input file: {src}")
        if args.move:
            shutil.move(src, dst)
        else:
            shutil.copy2(src, dst)
        transferred += 1

    action = "moved" if args.move else "copied"
    print(f"section 141: {transferred} layers {action}, {skipped} already present")
    print(f"Time: {int(time.time() - start)} s")


if __name__ == "__main__":
    main()
