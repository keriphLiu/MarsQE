import argparse
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="JPEG-compress PNGs and save the decoded images as PNGs.")
    parser.add_argument("dataset", help="Dataset directory under data/, e.g. MIC/train")
    parser.add_argument("src_name", help="Source directory, e.g. raw")
    parser.add_argument("tar_name", nargs="?", default=".",
                        help="Output directory, e.g. jpeg. Omit to write qfXX directly under the dataset.")
    parser.add_argument("quality", type=int, help="JPEG quality from 0 to 100")
    args = parser.parse_args()
    if not 0 <= args.quality <= 100:
        parser.error("JPEG quality must be between 0 and 100")

    root = Path(__file__).resolve().parents[1] / "data" / args.dataset
    src_dir = root / args.src_name
    tar_dir = root / args.tar_name / f"qf{args.quality}"
    sources = sorted(src_dir.glob("*.png"))
    if not sources:
        parser.error(f"No input PNGs found in {src_dir}")

    tar_dir.mkdir(parents=True, exist_ok=True)
    params = [cv2.IMWRITE_JPEG_QUALITY, args.quality]
    for index, source in enumerate(sources, 1):
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f"Could not read {source}")
        ok, encoded = cv2.imencode(".jpg", image, params)
        if not ok:
            raise OSError(f"Could not JPEG-encode {source}")
        decoded = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            raise OSError(f"Could not JPEG-decode {source}")
        target = tar_dir / source.name
        if not cv2.imwrite(str(target), decoded):
            raise OSError(f"Could not write {target}")
        print(f"{index} / {len(sources)}: {target}")


if __name__ == "__main__":
    main()
