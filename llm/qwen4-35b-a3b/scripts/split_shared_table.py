#!/usr/bin/env python3
"""Split a Qwen4 GGUF in two: part 1 = everything except the n-gram table, part 2 = the table alone.

Qwen4-35B-A3B carries a 10.7 GiB per-layer token-embedding table (`per_layer_token_embd.weight`)
that llama.cpp reads through mmap. It is identical in every quantized variant, so keeping it in its
own part 2 and hard-linking that file saves ~11.5 GB of disk per variant.

    split_shared_table.py SOURCE.gguf PREFIX [--part 1|2]
    -> PREFIX-00001-of-00002.gguf, PREFIX-00002-of-00002.gguf
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "tools"))
from _gguf import architecture, copy_metadata, gguf, write_raw  # noqa: E402

TABLE = "per_layer_token_embd.weight"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source")
    p.add_argument("prefix")
    p.add_argument("--part", type=int, choices=[1, 2], help="write only this part")
    a = p.parse_args()

    r = gguf.GGUFReader(a.source)
    for no, keep in ((1, lambda n: n != TABLE), (2, lambda n: n == TABLE)):
        if a.part and a.part != no:
            continue
        w = gguf.GGUFWriter(f"{a.prefix}-{no:05d}-of-00002.gguf", arch=architecture(r), endianess=r.endianess)
        if no == 1:
            copy_metadata(r, w)
        w.add_uint16("split.no", no - 1)
        w.add_uint16("split.count", 2)
        w.add_int32("split.tensors.count", len(r.tensors))
        tensors = [t for t in r.tensors if keep(t.name)]
        write_raw(w, tensors, r.endianess)
        print(f"part {no}: {len(tensors)} tensors, {sum(int(t.n_bytes) for t in tensors) / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
