#!/usr/bin/env python3
"""Extract the tensors whose name matches REGEX into a new GGUF, optionally converting F32 tensors to BF16.

The output is a "tensor container" for gguf_mix.py: it keeps the source metadata, but it is not a
loadable model. Use it to keep only what a recipe needs from a large quantized file, e.g. only the
experts of an IQ3_XXS quantization, or a Q4_K output head re-quantized from Q8.

    gguf_extract.py IN.gguf OUT.gguf REGEX [--bf16 REGEX2]

Examples:
    gguf_extract.py all_iq3_xxs.gguf experts_iq3_xxs.gguf 'ffn_(gate|up|down)_exps'
    gguf_extract.py model_q8.gguf router_bf16.gguf 'ffn_gate_inp\\.weight$' --bf16 'ffn_gate_inp'
"""
import argparse
import re

import numpy as np

from _gguf import architecture, copy_metadata, gguf
from gguf import quants  # noqa: E402  (after _gguf has made the package importable)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src")
    p.add_argument("out")
    p.add_argument("regex", type=re.compile)
    p.add_argument("--bf16", type=re.compile, help="convert matching F32 tensors to BF16")
    a = p.parse_args()

    r = gguf.GGUFReader(a.src)
    w = gguf.GGUFWriter(a.out, arch=architecture(r), endianess=r.endianess)
    copy_metadata(r, w)

    n = 0
    for t in r.tensors:
        if not a.regex.search(t.name):
            continue
        data, ty = t.data, t.tensor_type
        if a.bf16 and a.bf16.search(t.name):
            if ty != gguf.GGMLQuantizationType.F32:
                raise SystemExit(f"{t.name} is {ty.name}, --bf16 only converts F32")
            ty = gguf.GGMLQuantizationType.BF16
            data = quants.quantize(np.asarray(data, dtype=np.float32), ty)
        w.add_tensor(t.name, data, raw_shape=data.shape, raw_dtype=ty)
        n += 1
    if not n:
        raise SystemExit("no tensor matched")
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"{a.out}: {n} tensors")


if __name__ == "__main__":
    main()
