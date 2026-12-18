#!/usr/bin/env python
"""Download a public HTTP(S) object with parallel byte-range requests.

S3 from the 252 server is slow per TCP connection, so several ranges are
fetched concurrently.  Partial results are kept in ``<out>.parts`` and can be
resumed by re-running the same command.
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests


def download(
    url: str,
    out: str,
    chunk: int = 1 << 20,
    workers: int = 16,
    retries: int = 5,
    timeout: tuple[int, int] = (15, 60),
    part_timeout: float = 180.0,
) -> None:
    head = requests.head(url, timeout=30)
    head.raise_for_status()
    total = int(head.headers["Content-Length"])
    parts_dir = out + ".parts"
    os.makedirs(parts_dir, exist_ok=True)
    n = (total + chunk - 1) // chunk

    def fetch(i: int) -> int:
        path = os.path.join(parts_dir, f"{i:06d}")
        start = i * chunk
        end = min(total, (i + 1) * chunk) - 1
        want = end - start + 1
        if os.path.exists(path) and os.path.getsize(path) == want:
            return want
        for attempt in range(retries):
            try:
                deadline = time.monotonic() + part_timeout
                with requests.get(
                    url,
                    headers={"Range": f"bytes={start}-{end}"},
                    stream=True,
                    timeout=timeout,
                ) as r:
                    r.raise_for_status()
                    if r.status_code != 206:
                        raise RuntimeError(f"unexpected status {r.status_code}")
                    tmp = path + ".tmp"
                    with open(tmp, "wb") as f:
                        for block in r.iter_content(1 << 16):
                            if time.monotonic() > deadline:
                                raise TimeoutError(
                                    f"part {i} exceeded {part_timeout:.0f}s"
                                )
                            f.write(block)
                if os.path.getsize(tmp) != want:
                    raise RuntimeError(
                        f"short read {os.path.getsize(tmp)} != {want} for part {i}"
                    )
                os.replace(tmp, path)
                return want
            except Exception:
                if attempt == retries - 1:
                    raise
                time.sleep(2 * (attempt + 1))
        raise RuntimeError("unreachable")

    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(fetch, i) for i in range(n)]
        for k, future in enumerate(as_completed(futures), 1):
            done += future.result()
            if k % max(1, n // 10) == 0 or k == n:
                dt = time.time() - t0
                print(
                    f"{k}/{n} parts, {done / 1e6:.1f}/{total / 1e6:.1f} MB, "
                    f"{done / 1e6 / dt:.2f} MB/s",
                    flush=True,
                )

    tmp = out + ".tmp"
    with open(tmp, "wb") as w:
        for i in range(n):
            with open(os.path.join(parts_dir, f"{i:06d}"), "rb") as r:
                while True:
                    block = r.read(1 << 20)
                    if not block:
                        break
                    w.write(block)
    os.replace(tmp, out)
    for i in range(n):
        os.remove(os.path.join(parts_dir, f"{i:06d}"))
    os.rmdir(parts_dir)
    print(f"saved {out} ({total} bytes) in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("out")
    parser.add_argument("--chunk", type=int, default=1 << 20)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--part-timeout", type=float, default=180.0)
    args = parser.parse_args()
    download(
        args.url,
        args.out,
        args.chunk,
        args.workers,
        part_timeout=args.part_timeout,
    )


if __name__ == "__main__":
    main()
