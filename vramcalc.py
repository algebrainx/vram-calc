#!/usr/bin/env python3
"""vram-calc: will this LLM run on my machine? Pure standard library, Python 3.8+.

All sizes are in GiB (1024**3 bytes). Every number is an ESTIMATE (roughly
+-10-15%); real usage depends on the backend (llama.cpp, Ollama, LM Studio,
vLLM, transformers, ...), driver, fragmentation and build options.

Formulas (see README for details):
  weights   = params * bits_per_weight / 8
  KV cache  = 2 * layers * kv_heads * head_dim * ctx * batch * bytes_per_elem
  overhead  = 0.5 GiB runtime + compute buffer (0.2 GiB + 0.1 GiB per 8192 tokens)
  training  = weights + grads + optimizer states + activations + 1 GiB runtime
"""
import argparse
import difflib
import json
import math
import os
import re
import subprocess
import sys

__version__ = "0.1.0"

GIB = 1024 ** 3

DISCLAIMER = (
    "All numbers are ESTIMATES (about +-10-15%). Sizes are in GiB (1024^3 bytes). "
    "Real usage depends on backend, build, driver and model details."
)

# --------------------------------------------------------------------------
# Data tables
# --------------------------------------------------------------------------

# Bits per weight (llama.cpp GGUF approximations + common HF formats).
QUANTS = {
    "f32": 32.0,
    "f16": 16.0,
    "bf16": 16.0,
    "q8_0": 8.5,
    "q6_k": 6.56,
    "q5_k_m": 5.68,
    "q5_0": 5.5,
    "q4_k_m": 4.85,
    "q4_0": 4.5,
    "q3_k_m": 3.9,
    "q2_k": 3.35,
    "iq4_xs": 4.25,
    "gptq-4bit": 4.25,
    "awq-4bit": 4.25,
    "int8": 8.0,
    "fp8": 8.0,
    "nf4": 4.5,
}

# Quants shown (best quality first) in the `fit` matrix.
FIT_QUANTS = ["f16", "q8_0", "q6_k", "q5_k_m", "q4_k_m", "q3_k_m", "q2_k"]

# KV cache bytes per element.
KV_QUANTS = {"f16": 2.0, "q8_0": 1.0625, "q4_0": 0.5625}

# Presets: name -> (params_b, layers, kv_heads, head_dim, heads, hidden, intermediate, vocab)
# The first four numbers are approximate public architecture values; the rest
# are only used for training estimates (LoRA parameter count, activations).
PRESETS = {
    "Llama-3.2-1B": (1.24, 16, 8, 64, 32, 2048, 8192, 128256),
    "Llama-3.2-3B": (3.21, 28, 8, 128, 24, 3072, 8192, 128256),
    "Llama-3.1-8B": (8.03, 32, 8, 128, 32, 4096, 14336, 128256),
    "Llama-3.1-70B": (70.6, 80, 8, 128, 64, 8192, 28672, 128256),
    "Mistral-7B-v0.3": (7.25, 32, 8, 128, 32, 4096, 14336, 32768),
    "Qwen2.5-3B": (3.09, 36, 2, 128, 16, 2048, 11008, 151936),
    "Qwen2.5-7B": (7.62, 28, 4, 128, 28, 3584, 18944, 152064),
    "Qwen2.5-14B": (14.7, 48, 8, 128, 40, 5120, 13824, 152064),
    "Qwen2.5-32B": (32.5, 64, 8, 128, 40, 5120, 27648, 152064),
    "Gemma-2-9B": (9.24, 42, 8, 256, 16, 3584, 14336, 256000),
    "Gemma-2-27B": (27.2, 46, 16, 128, 32, 4608, 36864, 256000),
    "Phi-3-mini-3.8B": (3.82, 32, 32, 96, 32, 3072, 8192, 32064),
}

# Size buckets for "7B"-style arguments:
# (max_params_b, layers, kv_heads, head_dim, heads, hidden, intermediate)
BUCKETS = [
    (1.5, 16, 8, 64, 32, 2048, 8192),
    (4.0, 28, 8, 128, 24, 3072, 8192),
    (9.0, 32, 8, 128, 32, 4096, 14336),
    (15.0, 40, 8, 128, 40, 5120, 13824),
    (35.0, 64, 8, 128, 40, 5120, 27648),
    (80.0, 80, 8, 128, 64, 8192, 28672),
    (float("inf"), 126, 8, 128, 128, 16384, 53248),
]
DEFAULT_VOCAB = 128256

# GPU database: (name, VRAM GiB). Apple entries are computed from unified memory.
APPLE_USABLE = 0.70
GPUS = [
    ("RTX 3060", 12), ("RTX 3060 Ti", 8), ("RTX 3070", 8), ("RTX 3080", 10),
    ("RTX 3090", 24), ("RTX 4060", 8), ("RTX 4060 Ti", 16), ("RTX 4070", 12),
    ("RTX 4070 Ti Super", 16), ("RTX 4080", 16), ("RTX 4090", 24),
    ("RTX 5070", 12), ("RTX 5080", 16), ("RTX 5090", 32),
    ("RX 7900 XTX", 24), ("RX 7800 XT", 16),
    ("A100 40GB", 40), ("A100 80GB", 80), ("H100", 80), ("L4", 24), ("T4", 16),
    ("RTX A6000", 48),
]
APPLE_MEMORY = [16, 32, 64, 96, 128]


def gpu_table():
    rows = [(n, float(v), "") for n, v in GPUS]
    for mem in APPLE_MEMORY:
        rows.append(("Apple M-series %dGB" % mem, mem * APPLE_USABLE,
                     "unified memory, %d%% usable" % int(APPLE_USABLE * 100)))
    return rows


# --------------------------------------------------------------------------
# Model handling
# --------------------------------------------------------------------------

class VramCalcError(Exception):
    pass


class Model(object):
    def __init__(self, name, params_b, layers, kv_heads, head_dim, heads=None,
                 hidden=None, intermediate=None, vocab=DEFAULT_VOCAB,
                 rough=False, source="preset"):
        self.name = name
        self.params_b = float(params_b)
        self.layers = int(layers)
        self.kv_heads = int(kv_heads)
        self.head_dim = int(head_dim)
        self.heads = int(heads) if heads else None
        self.hidden = int(hidden) if hidden else None
        self.intermediate = int(intermediate) if intermediate else None
        self.vocab = int(vocab)
        self.rough = rough
        self.source = source

    def to_dict(self):
        return {
            "name": self.name, "params_b": round(self.params_b, 3),
            "layers": self.layers, "kv_heads": self.kv_heads,
            "head_dim": self.head_dim, "rough": self.rough, "source": self.source,
        }


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def preset_model(name):
    p, l, kv, hd, heads, hidden, inter, vocab = PRESETS[name]
    return Model(name, p, l, kv, hd, heads, hidden, inter, vocab, False, "preset")


def fuzzy_pick(query, names):
    """Return the best matching name from `names` or None. Raises on ambiguity."""
    q = norm(query)
    if not q:
        return None
    table = dict((norm(n), n) for n in names)
    if q in table:
        return table[q]
    subs = sorted([k for k in table if q in k], key=len)
    if len(subs) == 1:
        return table[subs[0]]
    if len(subs) > 1:
        # Prefer the shortest key if it is clearly the only shortest one.
        if len(subs[0]) < len(subs[1]):
            return table[subs[0]]
        raise VramCalcError("ambiguous name %r, could be: %s"
                            % (query, ", ".join(table[k] for k in subs)))
    close = difflib.get_close_matches(q, list(table), n=1, cutoff=0.7)
    return table[close[0]] if close else None


def model_from_config(path):
    if os.path.isdir(path):
        path = os.path.join(path, "config.json")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
    except (OSError, ValueError) as exc:
        raise VramCalcError("cannot read config %s: %s" % (path, exc))
    if isinstance(cfg.get("text_config"), dict):
        cfg = cfg["text_config"]
    try:
        hidden = int(cfg["hidden_size"])
        layers = int(cfg["num_hidden_layers"])
        heads = int(cfg["num_attention_heads"])
    except KeyError as exc:
        raise VramCalcError("config.json is missing required key %s" % exc)
    kv = int(cfg.get("num_key_value_heads") or heads)
    head_dim = int(cfg.get("head_dim") or hidden // heads)
    inter = int(cfg.get("intermediate_size") or 4 * hidden)
    vocab = int(cfg.get("vocab_size") or DEFAULT_VOCAB)
    experts = int(cfg.get("num_local_experts") or cfg.get("n_routed_experts") or 1)
    tied = bool(cfg.get("tie_word_embeddings", False))
    q_dim = heads * head_dim
    kv_dim = kv * head_dim
    attn = hidden * q_dim + 2 * hidden * kv_dim + q_dim * hidden
    mlp = 3 * hidden * inter * experts
    per_layer = attn + mlp + 2 * hidden
    embed = vocab * hidden * (1 if tied else 2)
    total = layers * per_layer + embed + hidden
    parent = os.path.basename(os.path.dirname(os.path.abspath(path)))
    name = parent or os.path.splitext(os.path.basename(path))[0]
    return Model(name, total / 1e9, layers, kv, head_dim, heads, hidden, inter,
                 vocab, False, "config.json")


def model_from_params(params_b, label):
    for mx, layers, kv, hd, heads, hidden, inter in BUCKETS:
        if params_b <= mx:
            return Model(label, params_b, layers, kv, hd, heads, hidden, inter,
                         DEFAULT_VOCAB, True, "param-count (rough)")
    raise VramCalcError("unsupported size")  # pragma: no cover


def resolve_model(arg):
    arg = arg.strip()
    if os.path.isfile(arg) or os.path.isdir(arg) or arg.lower().endswith(".json"):
        return model_from_config(arg)
    m = re.match(r"^(\d+(?:\.\d+)?)\s*b$", arg, re.I)
    if m:
        val = float(m.group(1))
        if val <= 0:
            raise VramCalcError("parameter count must be > 0")
        return model_from_params(val, "%sB" % m.group(1))
    name = fuzzy_pick(arg, list(PRESETS))
    if name is None:
        raise VramCalcError("unknown model %r. Use a preset (see `models`), a size "
                            "like 7B, or a path to config.json" % arg)
    return preset_model(name)


def resolve_gpu(arg):
    table = gpu_table()
    by_name = dict((n, v) for n, v, _ in table)
    name = fuzzy_pick(arg, list(by_name))
    if name is None:
        raise VramCalcError("unknown GPU %r. See `gpus`, or use --vram" % arg)
    return name, by_name[name]


def get_quant(name):
    key = name.lower().replace("-", "_") if name.lower() not in QUANTS else name.lower()
    for cand in (name.lower(), key, name.lower().replace("_", "-")):
        if cand in QUANTS:
            return cand, QUANTS[cand]
    raise VramCalcError("unknown quant %r. Known: %s" % (name, ", ".join(QUANTS)))


def get_kv_quant(name):
    n = name.lower()
    if n not in KV_QUANTS:
        raise VramCalcError("unknown KV quant %r. Known: %s" % (name, ", ".join(KV_QUANTS)))
    return n, KV_QUANTS[n]


# --------------------------------------------------------------------------
# Inference estimation
# --------------------------------------------------------------------------

RUNTIME_GIB = 0.5
COMPUTE_BASE_GIB = 0.2
COMPUTE_PER_8K_GIB = 0.1


def weights_gib(model, bpw):
    return model.params_b * 1e9 * bpw / 8.0 / GIB


def kv_bytes_per_token(model, kv_bytes, batch=1):
    return 2 * model.layers * model.kv_heads * model.head_dim * batch * kv_bytes


def kv_cache_gib(model, ctx, batch, kv_bytes):
    return kv_bytes_per_token(model, kv_bytes, batch) * ctx / GIB


def overhead_gib(ctx, batch):
    return RUNTIME_GIB + COMPUTE_BASE_GIB + COMPUTE_PER_8K_GIB * (ctx * batch) / 8192.0


def max_context(model, bpw, batch, kv_bytes, vram):
    """Largest context that fits entirely in `vram` GiB (0 if even 0 tokens do not)."""
    fixed = weights_gib(model, bpw) + RUNTIME_GIB + COMPUTE_BASE_GIB
    per_tok = (kv_bytes_per_token(model, kv_bytes, batch) / GIB
               + COMPUTE_PER_8K_GIB * batch / 8192.0)
    free = vram - fixed
    if free <= 0:
        return 0
    return int(min(free / per_tok, 10 ** 7))


def estimate(model, quant="q4_k_m", ctx=8192, batch=1, kv_quant="f16",
             vram=None, ram=None):
    qname, bpw = get_quant(quant)
    kvname, kvb = get_kv_quant(kv_quant)
    if ctx <= 0 or batch <= 0:
        raise VramCalcError("ctx and batch must be > 0")
    w = weights_gib(model, bpw)
    kv = kv_cache_gib(model, ctx, batch, kvb)
    oh = overhead_gib(ctx, batch)
    total = w + kv + oh
    res = {
        "model": model.to_dict(), "quant": qname, "bits_per_weight": bpw,
        "ctx": ctx, "batch": batch, "kv_quant": kvname,
        "weights_gib": w, "kv_cache_gib": kv, "overhead_gib": oh,
        "total_gib": total, "vram_gib": vram, "ram_gib": ram,
        "verdict": "unknown", "ngl": None, "n_layers": model.layers,
        "max_ctx": None, "note": "",
    }
    if vram is None:
        if ram is not None:
            res["note"] = ("no GPU given; CPU-only %s"
                           % ("fits in RAM" if total <= ram else "does not fit in RAM"))
        else:
            res["note"] = "no GPU/VRAM given (use --gpu, --vram or --detect)"
        return res
    res["max_ctx"] = max_context(model, bpw, batch, kvb, vram)
    L = model.layers
    if total <= vram:
        res.update(verdict="fits", ngl=L)
        return res
    per_layer = (w + kv) / L
    ngl = int(max(0, min(L, math.floor((vram - oh) / per_layer))))
    cpu_part = (L - ngl) * per_layer
    res["ngl"] = ngl
    res["cpu_part_gib"] = cpu_part
    ram_ok = ram is None or cpu_part <= ram
    if ngl >= 1 and ram_ok:
        res["verdict"] = "offload"
        res["note"] = "%.2f GiB of weights/KV stay in system RAM" % cpu_part
        if ram is None:
            res["note"] += " (RAM not given, not checked)"
    elif ngl == 0 and ram is not None and total <= ram:
        res["verdict"] = "cpu_only"
        res["note"] = "no room for layers on the GPU; CPU-only fits in RAM"
    else:
        res["verdict"] = "no"
        res["note"] = ("not enough VRAM+RAM" if ngl >= 1 else
                       "not enough VRAM for even one layer plus overhead")
    return res


# --------------------------------------------------------------------------
# Training estimation
# --------------------------------------------------------------------------

OPT_BYTES = {"adamw": 8.0, "adamw8bit": 2.0, "sgd": 4.0}  # per trainable param
TRAIN_RUNTIME_GIB = 1.0
ACT_FACTOR = 34  # bytes per (token * hidden) per layer, 16-bit, flash attention
CKPT_FACTOR = 2  # bytes per (token * hidden) per layer kept with checkpointing
NF4_BPW = 4.5


def lora_params(model, rank):
    """rank * sum over adapted matrices of (in + out), all linear layers."""
    h = model.hidden
    if not (h and model.intermediate and model.heads):
        raise VramCalcError("model lacks hidden/intermediate/heads for LoRA estimate")
    q_dim = model.heads * model.head_dim
    kv_dim = model.kv_heads * model.head_dim
    per_layer = ((h + q_dim) + 2 * (h + kv_dim) + (q_dim + h)
                 + 3 * (h + model.intermediate))
    return rank * per_layer * model.layers


def train_estimate(model, method="lora", rank=16, batch=4, seq=2048,
                   optimizer="adamw", grad_ckpt=False, vram=None):
    if method not in ("full", "lora", "qlora"):
        raise VramCalcError("method must be full, lora or qlora")
    if optimizer not in OPT_BYTES:
        raise VramCalcError("optimizer must be one of: %s" % ", ".join(OPT_BYTES))
    if batch <= 0 or seq <= 0 or rank <= 0:
        raise VramCalcError("batch, seq and rank must be > 0")
    n = model.params_b * 1e9
    opt_b = OPT_BYTES[optimizer]
    trainable = n
    if method == "full":
        weights = n * 2
        grads = n * 2
        opt = n * opt_b
    else:
        trainable = lora_params(model, rank)
        weights = n * (2 if method == "lora" else NF4_BPW / 8.0)
        grads = trainable * 4      # adapters kept in fp32
        opt = trainable * opt_b
        weights += trainable * 4
    h = model.hidden
    if not h:
        raise VramCalcError("model lacks hidden size for activation estimate")
    tokens = batch * seq
    per_layer = tokens * h * ACT_FACTOR
    if grad_ckpt:
        acts = model.layers * tokens * h * CKPT_FACTOR + per_layer
    else:
        acts = model.layers * per_layer
    logits = tokens * model.vocab * 4
    acts += logits
    parts = {"weights_gib": weights / GIB, "grads_gib": grads / GIB,
             "optimizer_gib": opt / GIB, "activations_gib": acts / GIB,
             "runtime_gib": TRAIN_RUNTIME_GIB}
    total = sum(parts.values())
    res = {"model": model.to_dict(), "method": method, "rank": rank if method != "full" else None,
           "batch": batch, "seq": seq, "optimizer": optimizer, "grad_ckpt": bool(grad_ckpt),
           "trainable_params": int(trainable), "total_gib": total, "vram_gib": vram,
           "verdict": "unknown"}
    res.update(parts)
    if vram is not None:
        res["verdict"] = "fits" if total <= vram else "no"
    return res


# --------------------------------------------------------------------------
# Hardware detection
# --------------------------------------------------------------------------

def parse_nvidia_smi(text):
    """Parse `name,memory.total` csv (MiB). Returns list of (name, GiB)."""
    out = []
    for line in text.strip().splitlines():
        if "," not in line:
            continue
        name, mem = line.rsplit(",", 1)
        try:
            out.append((name.strip(), float(mem.strip()) / 1024.0))
        except ValueError:
            continue
    return out


def _run(cmd):
    try:
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL,
                                       universal_newlines=True, timeout=10)
    except Exception:
        return None


def detect_ram_gib():
    try:
        if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / GIB
    except (OSError, ValueError):
        pass
    if sys.platform == "win32":
        try:
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            ms = MS()
            ms.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            return ms.ullTotalPhys / GIB
        except Exception:
            return None
    return None


def detect():
    """Return dict(gpu=name|None, vram_gib=float|None, ram_gib=float|None)."""
    info = {"gpu": None, "vram_gib": None, "ram_gib": detect_ram_gib()}
    txt = _run(["nvidia-smi", "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits"])
    if txt:
        gpus = parse_nvidia_smi(txt)
        if gpus:
            best = max(gpus, key=lambda g: g[1])
            info["gpu"], info["vram_gib"] = best
            return info
    if sys.platform == "darwin":
        txt = _run(["sysctl", "-n", "hw.memsize"])
        if txt and txt.strip().isdigit():
            total = int(txt.strip()) / GIB
            info["gpu"] = "Apple unified memory (%.0f GiB, %d%% usable)" % (
                total, int(APPLE_USABLE * 100))
            info["vram_gib"] = total * APPLE_USABLE
            info["ram_gib"] = total
    return info


# --------------------------------------------------------------------------
# Output helpers
# --------------------------------------------------------------------------

def fmt_table(rows, header=None):
    rows = [list(map(str, r)) for r in rows]
    if header:
        rows.insert(0, list(header))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = []
    for idx, r in enumerate(rows):
        lines.append("  ".join(c.ljust(widths[i]) if i == 0 else c.rjust(widths[i])
                               for i, c in enumerate(r)))
        if header and idx == 0:
            lines.append("  ".join("-" * w for w in widths))
    return "\n".join(lines)


def clean(obj):
    if isinstance(obj, float):
        return round(obj, 4)
    if isinstance(obj, dict):
        return dict((k, clean(v)) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    return obj


def emit_json(obj):
    print(json.dumps(clean(obj), indent=2))


VERDICT_TEXT = {
    "fits": "FITS fully on GPU",
    "offload": "NEEDS partial CPU offload",
    "cpu_only": "GPU too small; CPU-only possible",
    "no": "DOES NOT FIT",
    "unknown": "unknown (no target given)",
}


def resolve_target(args):
    """Return (gpu_name, vram, ram) from CLI args."""
    gpu = None
    vram = None
    ram = getattr(args, "ram", None)
    if getattr(args, "detect", False):
        d = detect()
        if d["vram_gib"] is None:
            print("note: --detect found no GPU (nvidia-smi / macOS sysctl)", file=sys.stderr)
        else:
            gpu, vram = d["gpu"], d["vram_gib"]
        if ram is None:
            ram = d["ram_gib"]
    if getattr(args, "gpu", None):
        gpu, vram = resolve_gpu(args.gpu)
    if getattr(args, "vram", None) is not None:
        if args.vram <= 0:
            raise VramCalcError("--vram must be > 0")
        vram = float(args.vram)
        gpu = "custom"
    return gpu, vram, ram


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------

def cmd_estimate(args):
    model = resolve_model(args.model)
    gpu, vram, ram = resolve_target(args)
    res = estimate(model, args.quant, args.ctx, args.batch, args.kv_quant, vram, ram)
    res["gpu"] = gpu
    if args.json:
        emit_json(res)
    else:
        m = res["model"]
        print("Model:  %s  (%.2fB params, %d layers, %d KV heads, head_dim %d)%s"
              % (m["name"], m["params_b"], m["layers"], m["kv_heads"], m["head_dim"],
                 "  [ROUGH: dims from size bucket]" if m["rough"] else ""))
        print("Setup:  %s (%.2f bpw), ctx %d, batch %d, KV cache %s"
              % (res["quant"], res["bits_per_weight"], res["ctx"], res["batch"], res["kv_quant"]))
        if vram is not None:
            print("Target: %s, %.1f GiB VRAM%s" % (gpu or "custom", vram,
                  (", %.1f GiB RAM" % ram) if ram else ""))
        print()
        print(fmt_table([
            ("Weights", "%.2f GiB" % res["weights_gib"]),
            ("KV cache", "%.2f GiB" % res["kv_cache_gib"]),
            ("Runtime + compute buffer", "%.2f GiB" % res["overhead_gib"]),
            ("Total", "%.2f GiB" % res["total_gib"]),
        ]))
        print()
        print("Verdict: %s" % VERDICT_TEXT[res["verdict"]])
        if res["verdict"] in ("fits", "offload"):
            print("  llama.cpp: -ngl %d  (of %d layers)" % (res["ngl"], res["n_layers"]))
        if res["max_ctx"]:
            print("  Max context fully on GPU at this quant/batch: ~%d tokens" % res["max_ctx"])
        elif res["max_ctx"] == 0:
            print("  Weights alone do not fit on the GPU at this quant; no context fits fully.")
        if res["note"]:
            print("  " + res["note"])
        print("\n" + DISCLAIMER)
    return 1 if res["verdict"] == "no" else 0


CONTEXT_LENGTHS = [2048, 4096, 8192, 16384, 32768, 65536, 131072]


def cmd_context(args):
    """Show how KV cache and total memory grow with context length."""
    model = resolve_model(args.model)
    rows, data = [], []
    for ctx in CONTEXT_LENGTHS:
        res = estimate(model, args.quant, ctx, args.batch, args.kv_quant)
        data.append({"ctx": ctx, "kv_cache_gib": res["kv_cache_gib"], "total_gib": res["total_gib"]})
        rows.append((ctx, "%.2f" % res["kv_cache_gib"], "%.2f" % res["total_gib"]))
    if args.json:
        emit_json({"model": model.to_dict(), "quant": args.quant, "kv_quant": args.kv_quant,
                   "batch": args.batch, "rows": data})
    else:
        print("%s, %s, batch %d, KV cache %s%s\n" % (
            model.name, args.quant, args.batch, args.kv_quant,
            "  [ROUGH: dims from size bucket]" if model.rough else ""))
        print(fmt_table(rows, ("Context (tokens)", "KV cache GiB", "Total GiB")))
        print("\n" + DISCLAIMER)
    return 0


def cmd_fit(args):
    gpu, vram, ram = resolve_target(args)
    if vram is None:
        vram = 24.0
        gpu = gpu or "default"
    rows = []
    for name in sorted(PRESETS, key=lambda n: PRESETS[n][0]):
        model = preset_model(name)
        cells = {}
        best = None
        for q in FIT_QUANTS:  # best quality first
            r = estimate(model, q, args.ctx, args.batch, args.kv_quant, vram, ram)
            cells[q] = {"verdict": r["verdict"], "total_gib": r["total_gib"], "ngl": r["ngl"]}
            if best is None and r["verdict"] == "fits":
                best = q
        rows.append({"model": name, "params_b": model.params_b, "best_full_fit": best,
                     "quants": cells})
    if args.json:
        emit_json({"vram_gib": vram, "ram_gib": ram, "ctx": args.ctx, "batch": args.batch,
                   "kv_quant": args.kv_quant, "rows": rows})
        return 0
    sym = {"fits": "fit", "offload": "offload", "cpu_only": "cpu", "no": "no", "unknown": "?"}
    table = []
    for r in rows:
        line = [r["model"]]
        for q in FIT_QUANTS:
            c = sym[r["quants"][q]["verdict"]]
            line.append("[%s]" % c if q == r["best_full_fit"] else c)
        line.append(r["best_full_fit"] or "-")
        table.append(line)
    print("Target: %.1f GiB VRAM%s, ctx %d, batch %d, KV %s"
          % (vram, (", %.1f GiB RAM" % ram) if ram else "", args.ctx, args.batch, args.kv_quant))
    print("fit = fully on GPU, offload = partial CPU offload, cpu = CPU-only, no = does not fit")
    print("[fit] = best quality quant that fully fits\n")
    print(fmt_table(table, ["Model"] + FIT_QUANTS + ["best"]))
    print("\n" + DISCLAIMER)
    return 0


def cmd_train(args):
    model = resolve_model(args.model)
    gpu, vram, _ = resolve_target(args)
    res = train_estimate(model, args.method, args.rank, args.batch, args.seq,
                         args.optimizer, args.grad_ckpt, vram)
    res["gpu"] = gpu
    if args.json:
        emit_json(res)
    else:
        m = res["model"]
        print("Model:  %s (%.2fB params)%s" % (m["name"], m["params_b"],
              "  [ROUGH]" if m["rough"] else ""))
        print("Setup:  %s%s, batch %d, seq %d, optimizer %s, grad checkpointing %s"
              % (res["method"], (" r=%d" % res["rank"]) if res["rank"] else "", res["batch"],
                 res["seq"], res["optimizer"], "on" if res["grad_ckpt"] else "off"))
        print("Trainable parameters: %.2fM" % (res["trainable_params"] / 1e6))
        print()
        print(fmt_table([
            ("Weights", "%.2f GiB" % res["weights_gib"]),
            ("Gradients", "%.2f GiB" % res["grads_gib"]),
            ("Optimizer states", "%.2f GiB" % res["optimizer_gib"]),
            ("Activations (+logits)", "%.2f GiB" % res["activations_gib"]),
            ("Runtime", "%.2f GiB" % res["runtime_gib"]),
            ("Total", "%.2f GiB" % res["total_gib"]),
        ]))
        print()
        if vram is not None:
            print("Target: %s, %.1f GiB VRAM" % (gpu or "custom", vram))
        print("Verdict: %s" % VERDICT_TEXT[res["verdict"]])
        if res["verdict"] == "no" and not res["grad_ckpt"]:
            print("  Try --grad-ckpt, a smaller --batch/--seq, qlora or adamw8bit.")
        print("\n" + DISCLAIMER)
    return 1 if res["verdict"] == "no" else 0


def cmd_gpus(args):
    rows = gpu_table()
    if args.json:
        emit_json([{"name": n, "vram_gib": v, "note": note} for n, v, note in rows])
    else:
        print(fmt_table([(n, "%.1f GiB" % v, note) for n, v, note in rows],
                        ["GPU", "VRAM", "Note"]))
    return 0


def cmd_models(args):
    rows = []
    for name in PRESETS:
        m = preset_model(name)
        rows.append((name, m.params_b, m.layers, m.kv_heads, m.head_dim,
                     kv_cache_gib(m, 1024, 1, 2.0)))
    if args.json:
        emit_json([{"name": r[0], "params_b": r[1], "layers": r[2], "kv_heads": r[3],
                    "head_dim": r[4], "kv_gib_per_1k_ctx_f16": r[5]} for r in rows])
    else:
        print(fmt_table([(r[0], "%.2f" % r[1], r[2], r[3], r[4], "%.3f" % r[5]) for r in rows],
                        ["Model", "Params(B)", "Layers", "KV heads", "Head dim", "KV GiB/1k ctx (f16)"]))
        print("\nApproximate public architecture values. " + DISCLAIMER)
    return 0


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="machine-readable JSON output")

    target = argparse.ArgumentParser(add_help=False)
    target.add_argument("--gpu", help='GPU name from `gpus`, e.g. "RTX 4090"')
    target.add_argument("--vram", type=float, help="VRAM in GiB (overrides --gpu)")
    target.add_argument("--ram", type=float, help="system RAM in GiB")
    target.add_argument("--detect", action="store_true",
                        help="detect GPU via nvidia-smi (or macOS unified memory)")

    kvopts = argparse.ArgumentParser(add_help=False)
    kvopts.add_argument("--ctx", type=int, default=8192, help="context length (default 8192)")
    kvopts.add_argument("--batch", type=int, default=1, help="batch/parallel sequences (default 1)")
    kvopts.add_argument("--kv-quant", default="f16", choices=sorted(KV_QUANTS),
                        help="KV cache type (default f16)")

    p = argparse.ArgumentParser(
        prog="vramcalc",
        description="Estimate whether an LLM fits your GPU/RAM for inference or fine-tuning.",
        epilog=DISCLAIMER + " Formulas: weights = params*bpw/8; KV = 2*layers*kv_heads*"
               "head_dim*ctx*batch*bytes; see README.")
    p.add_argument("--version", action="version", version="vramcalc " + __version__)
    sub = p.add_subparsers(dest="cmd")

    e = sub.add_parser("estimate", parents=[common, target, kvopts],
                       help="memory estimate for inference")
    e.add_argument("model", help="preset name, size like 7B, or path to config.json")
    e.add_argument("--quant", default="q4_k_m", help="weight quant (default q4_k_m)")
    e.set_defaults(func=cmd_estimate)

    f = sub.add_parser("fit", parents=[common, target, kvopts],
                       help="matrix of preset models x quants")
    f.set_defaults(func=cmd_fit)

    c = sub.add_parser("context", parents=[common, kvopts],
                       help="how memory grows with context length (2k to 128k)")
    c.add_argument("model", help="preset name, size like 7B, or path to config.json")
    c.add_argument("--quant", default="q4_k_m", help="weight quant (default q4_k_m)")
    c.set_defaults(func=cmd_context)

    t = sub.add_parser("train", parents=[common, target], help="memory estimate for fine-tuning")
    t.add_argument("model")
    t.add_argument("--method", required=True, choices=["full", "lora", "qlora"])
    t.add_argument("--rank", type=int, default=16, help="LoRA rank (default 16)")
    t.add_argument("--batch", type=int, default=4)
    t.add_argument("--seq", type=int, default=2048)
    t.add_argument("--optimizer", default="adamw", choices=sorted(OPT_BYTES))
    t.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing")
    t.set_defaults(func=cmd_train)

    g = sub.add_parser("gpus", parents=[common], help="list built-in GPU database")
    g.set_defaults(func=cmd_gpus)
    m = sub.add_parser("models", parents=[common], help="list model presets")
    m.set_defaults(func=cmd_models)
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 2
    try:
        return args.func(args)
    except VramCalcError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
