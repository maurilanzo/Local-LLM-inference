#!/usr/bin/env python3
"""Synchronized read-ahead for running a model bigger than RAM from disk (macOS).

llama.cpp mmaps the weights; when they do not fit in RAM every pass page-faults them back in at 16 KB
a time (~150 MB/s on a disk that reads 2300 MB/s). This script keeps a window of the file in the page
cache just ahead of the computation, reading in large sequential chunks.

How it knows where the computation is: it leaves one page unread every HOLE bytes. When llama.cpp
touches a hole, that page enters the cache, which shows up as a near-instant uncached read
(F_NOCACHE). The script advances its "compute pointer" past every hole that became resident and
keeps reading up to WINDOW GiB ahead of it.

    prefetch.py MODEL.gguf WINDOW_GIB      (run next to llama-perplexity / llama-imatrix; Ctrl+C to stop)

Result on a 37.8 GB Q8_0 with 16 GB RAM: 217 s -> 64 s per pass over 4 chunks of 2048 tokens.
The offsets HEAD/TAIL below are specific to that file layout (embeddings first, output head last).
"""
import fcntl
import os
import sys
import time

F_RDAHEAD, F_NOCACHE = 45, 48           # macOS fcntl commands
PAGE = 16384                             # Apple Silicon page size
HOLE = 96 << 20                          # one unread page every 96 MiB
CHUNK = 8 << 20                          # read size
HEAD = 1056 << 20                        # tensors used on every pass at the start of the file
TAIL = 840 << 20                         # ... and at the end


def main() -> None:
    path, window = sys.argv[1], int(float(sys.argv[2]) * 2**30)
    size = os.path.getsize(path)
    start = HEAD // HOLE * HOLE
    end = (size - TAIL) // HOLE * HOLE

    fd = os.open(path, os.O_RDONLY)
    fcntl.fcntl(fd, F_RDAHEAD, 0)        # we do our own read-ahead
    probe = os.open(path, os.O_RDONLY)
    fcntl.fcntl(probe, F_NOCACHE, 1)     # reads through this fd do not populate the cache

    def resident(off: int) -> bool:      # cached pages come back almost instantly
        t = time.perf_counter()
        os.pread(probe, PAGE, off)
        return time.perf_counter() - t < 40e-6

    def read_range(a: int, b: int) -> None:  # read [a, b) skipping the hole pages
        p = a
        while p < b:
            if p % HOLE == 0:
                p += PAGE
                continue
            n = min(CHUNK, b - p, HOLE - p % HOLE)
            os.pread(fd, n, p)
            p += n

    def read_head() -> None:
        for p in range(0, start, CHUNK):
            os.pread(fd, CHUNK, p)

    compute = ahead = start
    passes, t0, last_log = 0, time.time(), 0.0
    read_head()
    while True:
        if time.time() - last_log > 15:
            last_log = time.time()
            print(f"  compute={compute >> 20} MiB  read-ahead={ahead >> 20} MiB", flush=True)
        while compute < ahead and resident(compute):  # the computation has passed this hole
            compute += HOLE
        if compute >= end and ahead >= end:           # pass finished: start over
            passes += 1
            print(f"pass {passes}: {time.time() - t0:.0f} s", flush=True)
            compute = ahead = start
            read_head()
            continue
        if ahead < end and ahead - compute < window:
            nxt = min(ahead + HOLE, end)
            read_range(ahead, nxt)
            ahead = nxt
        else:
            time.sleep(0.05)


if __name__ == "__main__":
    main()
