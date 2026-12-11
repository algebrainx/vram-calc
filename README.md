# vram-calc

Will this LLM run on my machine, with which quantization, and how much context?

`vramcalc.py` is a single-file, zero-dependency (Python standard library only, 3.8+) CLI for people running models offline (llama.cpp, Ollama, LM Studio, vLLM) and for fine-tuners (full, LoRA, QLoRA).

> **All numbers are estimates (roughly +-10-15%).** Real memory use depends on the backend, build options, driver, flash attention, batch/ubatch settings and the exact model. Treat results as a planning aid, not a guarantee. All sizes are in **GiB (1024^3 bytes)**.

## Install / run

```
git clone https://github.com/algebrainx/vram-calc
cd vram-calc
python vramcalc.py --help
```

No install step. Every command accepts `--json`.

## Commands

| Command | Purpose |
|---|---|
| `estimate MODEL` | weights, KV cache, overhead, total, verdict, `-ngl` for llama.cpp, max context |
| `fit` | matrix of preset models x quants for a given VRAM/RAM |
| `train MODEL --method full\|lora\|qlora` | fine-tuning VRAM estimate |
| `gpus` / `models` | list the built-in GPU database / model presets |

Target hardware: `--gpu "RTX 4090"` (fuzzy, see `gpus`), `--vram 24` (GiB), `--ram 32` (GiB), or `--detect` (uses `nvidia-smi`, or `sysctl hw.memsize` on macOS with 70% of unified memory assumed usable).

`MODEL` can be a preset (case-insensitive, fuzzy: `llama3.1-8b`), a parameter count (`7B`, `13b`, `70B`; layers and KV heads are derived from size buckets and flagged as **rough**), or the path to a Hugging Face `config.json` (or the folder containing it).

Exit codes: `0` ok (fits, offload, or no target given), `1` does not fit, `2` usage error (unknown model/GPU/quant, bad arguments).

## Example: estimate

```
$ python vramcalc.py estimate llama3.1-8b --quant q4_k_m --ctx 8192 --gpu "RTX 4090" --ram 32
Model:  Llama-3.1-8B  (8.03B params, 32 layers, 8 KV heads, head_dim 128)
Setup:  q4_k_m (4.85 bpw), ctx 8192, batch 1, KV cache f16
Target: RTX 4090, 24.0 GiB VRAM, 32.0 GiB RAM

Weights                   4.53 GiB
KV cache                  1.00 GiB
Runtime + compute buffer  0.80 GiB
Total                     6.33 GiB

Verdict: FITS fully on GPU
  llama.cpp: -ngl 32  (of 32 layers)
  Max context fully on GPU at this quant/batch: ~139756 tokens
```

```
$ python vramcalc.py estimate llama3.1-70b --quant q4_k_m --gpu "RTX 4090" --ram 64
...
Total                     43.16 GiB

Verdict: NEEDS partial CPU offload
  llama.cpp: -ngl 43  (of 80 layers)
  19.59 GiB of weights/KV stay in system RAM
```

## Example: fit

```
$ python vramcalc.py context Llama-3.1-8B     # how memory grows from 2k to 128k context
$ python vramcalc.py fit --vram 16 --ram 32
Model                f16     q8_0     q6_k   q5_k_m   q4_k_m   q3_k_m     q2_k  best
---------------  -------  -------  -------  -------  -------  -------  -------  ----
Llama-3.2-1B       [fit]      fit      fit      fit      fit      fit      fit   f16
Mistral-7B-v0.3    [fit]      fit      fit      fit      fit      fit      fit   f16
Llama-3.1-8B     offload    [fit]      fit      fit      fit      fit      fit  q8_0
Qwen2.5-14B      offload  offload    [fit]      fit      fit      fit      fit  q6_k
Gemma-2-27B           no  offload  offload  offload  offload  offload    [fit]  q2_k
Llama-3.1-70B         no       no       no       no  offload  offload  offload     -
```

`[fit]` marks the best-quality quant that fully fits on the GPU (excerpt shown; the real output lists all presets).

## Example: train

```
$ python vramcalc.py train llama3.1-8b --method qlora --rank 16 --batch 4 --seq 2048 --grad-ckpt --gpu "RTX 4090"
Trainable parameters: 41.94M

Weights                 4.36 GiB
Gradients               0.16 GiB
Optimizer states        0.31 GiB
Activations (+logits)   6.98 GiB
Runtime                 1.00 GiB
Total                  12.81 GiB

Verdict: FITS fully on GPU
```

## Formulas and assumptions

Inference:

```
weights   = params * bits_per_weight / 8
KV cache  = 2 * layers * kv_heads * head_dim * ctx * batch * bytes_per_elem
            bytes_per_elem: f16 = 2, q8_0 = 1.0625, q4_0 = 0.5625
overhead  = 0.5 GiB runtime + compute buffer (0.2 GiB + 0.1 GiB per 8192 tokens of ctx*batch)
total     = weights + KV cache + overhead
```

- Offload: layers are assumed equal-sized, `per_layer = (weights + KV) / layers`; `ngl = floor((VRAM - overhead) / per_layer)`. Embedding/output tensors are spread evenly, which is a simplification. If the CPU-resident part does not fit in `--ram`, the verdict is "does not fit".
- Max context: the largest `ctx` for which `total <= VRAM` (fully on GPU).
- Bits per weight (llama.cpp GGUF approximations): f32 32, f16/bf16 16, q8_0 8.5, q6_k 6.56, q5_k_m 5.68, q5_0 5.5, q4_k_m 4.85, q4_0 4.5, q3_k_m 3.9, q2_k 3.35, iq4_xs 4.25; HF stacks: gptq/awq-4bit 4.25, int8 8, fp8 8, nf4 4.5.
- Presets are approximate public architecture values (params, layers, KV heads, head_dim). Hidden/intermediate sizes used for training estimates are also approximate.
- `config.json` parameter count (llama-style decoder): `layers * (attn + 3*hidden*intermediate*experts + 2*hidden) + vocab*hidden*(1 or 2 if untied) + hidden`, with `attn = hidden*q_dim + 2*hidden*kv_dim + q_dim*hidden`.
- Apple Silicon presets assume 70% of unified memory is usable by the GPU.

Training (`train`):

```
full : weights 2 B/param (bf16) + grads 2 B/param + optimizer states
lora : frozen bf16 weights + fp32 adapters (4 B) + fp32 adapter grads (4 B) + optimizer on adapters
qlora: frozen weights at 4.5 bpw (nf4 + constants) + same adapter terms
optimizer states per trainable param: adamw 8 B (fp32 m,v), adamw8bit 2 B, sgd 4 B (momentum)
LoRA trainable params = rank * sum over adapted matrices of (in + out),
                        adapting q,k,v,o and gate/up/down in every layer
activations = layers * batch*seq*hidden * 34 B            (16-bit, flash attention, Korthikanti et al.)
  with --grad-ckpt: layers * batch*seq*hidden * 2 B + one layer's worth (34 B)
  plus logits: batch*seq*vocab*4 B (fp32); plus 1 GiB CUDA/runtime
```

`full` assumes pure bf16 training; classic mixed precision with fp32 master weights adds about 4 B/param.

## Limitations

- Estimates only; no backend is actually run. Expect +-10-15%, sometimes more (especially long contexts, large batches, sliding-window/MLA/MoE models, speculative decoding, multi-GPU).
- Dense llama-style transformers are modelled. MoE models loaded from `config.json` count all experts; sliding-window attention and MLA caches are not modelled (KV is over-estimated for them).
- Multi-GPU splits, tensor-parallel overhead, vision encoders and LoRA merging are not covered.
- Training activations ignore attention without flash attention (the `s^2` term), pipeline/ZeRO sharding and fragmentation.
- `--detect` uses the largest NVIDIA GPU found, or macOS unified memory; AMD/Intel detection is not implemented (use `--gpu`/`--vram`).

## Tests

```
python -m unittest discover -s tests
```

## Docker

A ready-made image is published on the GitHub Container Registry:

```sh
docker run --rm -v "$PWD:/work" ghcr.io/algebrainx/vram-calc fit --vram 24 --ram 32
```

The image contains only Python and this tool, runs as a non-root user and needs no network access.

**Windows:** in PowerShell write `${PWD}` instead of `$PWD`. In Git Bash set `MSYS_NO_PATHCONV=1` and mount `$(pwd -W)`, otherwise Docker may mount an empty folder.
Build it yourself with `docker build -t vram-calc .`.

## License

MIT, see [LICENSE](LICENSE). Deutsche Kurzfassung: [README.de.md](README.de.md).
