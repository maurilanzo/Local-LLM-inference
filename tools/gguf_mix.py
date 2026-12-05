#!/usr/bin/env python3
"""Assemble a GGUF by taking each tensor from a different source file, without re-quantizing.

This is how every mixed-precision variant in this repo was built: quantize the whole model once per
type (e.g. all experts IQ2_XXS, all experts IQ3_XXS), then pick per tensor which source to copy from.
Building a variant takes seconds instead of a full llama-quantize run.

    gguf_mix.py OUT.gguf BASE.gguf ['REGEX=SOURCE.gguf' ...] [--drop REGEX] [--split-off NAME]

  BASE          every tensor comes from here unless a rule says otherwise; metadata is copied from here
  REGEX=SOURCE  tensors whose name matches REGEX come from SOURCE (the last matching rule wins)
  --drop        leave out tensors matching REGEX
  --split-off   leave out tensor NAME and write OUT as part 1 of a 2-part split, so that NAME can live in
                a shared part 2 (Qwen4's 10.7 GiB n-gram table is identical in every variant)

Example (Qwen4 "fast" v3):
    gguf_mix.py v3.gguf base.gguf '^output\\.weight$=out_q4_k.gguf' 'ffn_gate_inp\\.weight$=router_bf16.gguf' \\
        'blk\\.3[45]\\.ffn_(gate|up|down)_exps=experts_iq3_xxs.gguf' --split-off per_layer_token_embd.weight
"""
import argparse
import collections
import re

from _gguf import architecture, copy_metadata, gguf, write_raw


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("base")
    p.add_argument("rules", nargs="*", metavar="REGEX=SOURCE")
    p.add_argument("--drop", type=re.compile)
    p.add_argument("--split-off", metavar="NAME")
    a = p.parse_args()

    rules = []
    for r in a.rules:
        rx, sep, src = r.partition("=")
        if not sep:
            p.error(f"rule without '=': {r}")
        rules.append((re.compile(rx), src))

    readers = {a.base: gguf.GGUFReader(a.base)}
    for _, src in rules:
        readers.setdefault(src, gguf.GGUFReader(src))
    by_name = {f: {t.name: t for t in r.tensors} for f, r in readers.items()}
    base = readers[a.base]

    chosen = []
    for t in base.tensors:
        if t.name == a.split_off or (a.drop and a.drop.search(t.name)):
            continue
        src = a.base
        for rx, f in rules:
            if rx.search(t.name):
                src = f
        if t.name not in by_name[src]:
            raise SystemExit(f"{src} has no tensor {t.name}")
        chosen.append(by_name[src][t.name])

    w = gguf.GGUFWriter(a.out, arch=architecture(base), endianess=base.endianess)
    copy_metadata(base, w)
    if a.split_off:
        w.add_uint16("split.no", 0)
        w.add_uint16("split.count", 2)
        w.add_int32("split.tensors.count", len(chosen) + 1)
    write_raw(w, chosen, base.endianess)

    types = collections.Counter((re.sub(r"blk\.\d+\.", "blk.N.", t.name), t.tensor_type.name) for t in chosen)
    print(f"{a.out}: {len(chosen)} tensors, {sum(int(t.n_bytes) for t in chosen) / 2**20:.0f} MiB")
    for (name, ty), n in sorted(types.items()):
        if n > 1 or "exps" in name:
            print(f"  {n:3d} x {name} {ty}")


if __name__ == "__main__":
    main()
