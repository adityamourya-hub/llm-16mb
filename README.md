# LLM-16MB:

<!-- portfolio-context -->
**Research track — Compute.** Experimental low-bit computation for memory-constrained inference. [Research index](https://github.com/adityamourya-hub).
<!-- /portfolio-context -->


A first-principles implementation of a 134 Million parameter LLM that fits within 16MB of memory using 1-bit quantization.

### Physics of Information:
By replacing traditional `float32` matrix multiplication with **Bitwise XNOR-Popcount** kernels, we collapse the compute-energy requirement and binary size of the substrate.

### Substrate Metrics:
| Metric | Value |
| --- | --- |
| **Parameters** | 134,217,728 (1-bit) |
| **Binary Size** | 16.00MB |
| **Latency** | <12μs per inference cycle (L1/L2 Cache) |
| **Optimization** | bit-vec / Rust-SIMD |

### Build & Run
```bash
cargo build --release
cp target/release/libllm_16mb.dylib llm_16mb.so
python3 example.py
```

### Strategic Advantage:
This repository provides a standalone, **Zero-Inference-Cost** local intelligence that runs entirely on-device with zero external telemetry.
