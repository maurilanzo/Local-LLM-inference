# The machine and its limits

| | |
|---|---|
| Machine | MacBook Air M4 (base), 16 GB unified memory, 4 performance + 6 efficiency cores, fanless |
| GPU memory ceiling (Metal) | ~10.9 GB (`recommendedMaxWorkingSetSize`, 11 453 MB reported; 10 922 MiB usable by llama.cpp) |
| Memory bandwidth reached | ~93-104 GB/s on well-shaped mat-vecs |
| GPU compute | ~2.6 TFLOPS (relevant for diffusion models, which are compute-bound) |
| Inference engines | llama.cpp (built from source, Metal), ComfyUI on PyTorch MPS |
| External storage | NVMe SSD that turned out to run at USB 2.0 speed (~39 MB/s) |

## What each limit means in practice

- **The Metal ceiling, not the 16 GB, decides what runs on GPU.** Model + KV cache + compute buffer must
  stay under ~10.9 GB, or Metal fails with "Insufficient Memory". It can be raised with
  `sudo sysctl iogpu.wired_limit_mb=...` until reboot; some builds (Inkling quality) assume 12 800 MB.
- **All-on-GPU vs split.** Moving MoE expert layers to CPU is the escape hatch for bigger builds. The
  first layer moved costs the most; after that each one costs only ~0.2-0.4 tok/s (Qwen4). The real
  limit becomes total RAM, shared by GPU, CPU and the rest of the system.
- **mmap is a feature.** Tensors that are only read sparsely (Qwen4's 10.7 GiB n-gram table) can live in
  the page cache instead of GPU memory, and identical tensors can be shared between variants on disk.
- **Thermals.** A fanless laptop drifts by 0.5-3 tok/s between runs. Speed comparisons are therefore
  interleaved (A, B, A, B, ...) and repeated, and the first repetition is discarded (cold page cache).
- **Disk.** Every 10 GB variant counts on a nearly full internal disk; local Time Machine snapshots
  keep deleted variants alive for up to 24 hours, which once made disk space "disappear" mid-run.
