import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Run JPEG compression at multiple quality levels.")
    parser.add_argument("dataset", help="Dataset directory under data/, e.g. MIC/train")
    parser.add_argument("src_name", help="Source directory, e.g. raw")
    parser.add_argument("tar_name", help="Output directory, e.g. jpeg")
    args = parser.parse_args()

    script = Path(__file__).resolve().with_name("main_compress_jpeg.py")
    root = script.parents[1] / "data" / args.dataset / args.tar_name
    for quality in (10, 20, 30, 40, 50):
        tar_dir = root / f"qf{quality}"
        if tar_dir.exists():
            print(f"skip {tar_dir}: already exists.")
            continue
        subprocess.run(
            [sys.executable, str(script), args.dataset, args.src_name, args.tar_name, str(quality)],
            check=True,
        )


if __name__ == "__main__":
    main()
