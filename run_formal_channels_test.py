"""
Run a formal batch watermark test for all images in input/channels.

This helper:
1) Recursively scans all image files
2) Builds a localhost URL list
3) Starts a local HTTP server (ThreadingHTTPServer)
4) Runs watermark_detect.py in selected mode
5) Writes run log/results/errors into output/
"""

from __future__ import annotations

import argparse
import functools
import http.server
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import quote


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return


def collect_images(root: Path) -> list[Path]:
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def write_url_file(images: list[Path], root: Path, port: int, out_path: Path) -> None:
    base = f"http://127.0.0.1:{port}/"
    with out_path.open("w", encoding="utf-8") as f:
        for p in images:
            rel = p.relative_to(root).as_posix()
            f.write(base + quote(rel, safe="/") + "\n")


def remove_if_exists(path: Path) -> None:
    if path.exists():
        path.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description="Formal channels watermark test runner")
    parser.add_argument("--images-root", default="input/channels")
    parser.add_argument("--port", type=int, default=18767)
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--mode", choices=["baseline", "enhanced"], default="enhanced")
    parser.add_argument("--urls-out", default="output/channels_all_urls.txt")
    parser.add_argument("--results-out", default="output/channels_formal_results.jsonl")
    parser.add_argument("--errors-out", default="output/channels_formal_errors.log")
    parser.add_argument("--run-log", default="output/channels_formal_run.log")
    args = parser.parse_args()

    root = Path(args.images_root)
    if not root.exists():
        print(f"images root not found: {root}")
        return 1

    out_dir = Path("output")
    out_dir.mkdir(parents=True, exist_ok=True)

    images = collect_images(root)
    if not images:
        print(f"no images found under: {root}")
        return 1

    urls_out = Path(args.urls_out)
    results_out = Path(args.results_out)
    errors_out = Path(args.errors_out)
    run_log = Path(args.run_log)

    write_url_file(images, root, args.port, urls_out)
    remove_if_exists(results_out)
    remove_if_exists(errors_out)
    remove_if_exists(run_log)

    handler = functools.partial(QuietHandler, directory=str(root))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    cmd = [
        sys.executable,
        "watermark_detect.py",
        "--urls",
        str(urls_out),
        "--output",
        str(results_out),
        "--error-log",
        str(errors_out),
        "--concurrency",
        str(args.concurrency),
        "--max-retries",
        str(args.max_retries),
    ]

    if args.mode == "enhanced":
        cmd.extend(["--nms-mode", "soft", "--multiscale"])

    start = time.time()
    rc = 1
    try:
        with run_log.open("w", encoding="utf-8") as logf:
            logf.write(f"image_count={len(images)}\n")
            logf.write("cmd=" + " ".join(cmd) + "\n")
            logf.flush()
            proc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT)
            rc = proc.returncode
    finally:
        server.shutdown()
        server.server_close()

    elapsed = time.time() - start
    print(f"image_count={len(images)}")
    print(f"mode={args.mode}")
    print(f"return_code={rc}")
    print(f"elapsed_seconds={elapsed:.1f}")
    print(f"urls_file={urls_out.as_posix()}")
    print(f"run_log={run_log.as_posix()}")
    print(f"results_file={results_out.as_posix()}")
    print(f"errors_file={errors_out.as_posix()}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
