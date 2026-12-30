"""Download public royalty-free demo videos for tracking & counting evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

import requests

# Official Supervision sample assets hosted by Roboflow (public CV benchmark demos)
DEMO_VIDEOS = {
    "vehicles": "https://media.roboflow.com/supervision/video-examples/vehicles.mp4",
    "people": "https://media.roboflow.com/supervision/video-examples/people-walking.mp4",
}


def download_video(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"Already exists: {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest

    print(f"Downloading {url} -> {dest} ...")
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        downloaded = 0
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0 and downloaded % (1024 * 1024 * 2) < 1024 * 256:
                        print(f"  {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB", flush=True)
    print(f"Saved: {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public MOT demo video(s).")
    parser.add_argument(
        "--dataset",
        choices=["vehicles", "people", "both"],
        default="vehicles",
        help="Which public sample video to download.",
    )
    parser.add_argument("--out-dir", type=str, default="data/sample")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    targets = ["vehicles", "people"] if args.dataset == "both" else [args.dataset]
    for name in targets:
        dest = out_dir / f"{name}.mp4"
        download_video(DEMO_VIDEOS[name], dest)


if __name__ == "__main__":
    main()
