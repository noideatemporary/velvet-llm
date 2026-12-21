#!/usr/bin/env python3
"""
Velvet-LLM Reference Oracle & Tokenizer/Logit Cross-Checker (`bench/ref_oracle.py`)
----------------------------------------------------------------------------------
1. Parses GGUF v2/v3 directly (zero external `gguf` package dependency).
2. Dequantizes F32 / Q8_0 / Q4_0 tensors directly into PyTorch 2.2.2 tensors
   via `torch.frombuffer` (cleanly avoiding NumPy 2.x ABI friction).
3. Runs exact reference Transformer forward pass (Llama / Qwen2, RMSNorm, GQA,
   RoPE, optional QKV bias, SwiGLU) to generate reference top-k logits and
   greedy next-token IDs for bit-exact validation of Velvet-LLM's inference engine.
4. Cross-checks `/tmp/test_tokenizer` (Pure-Velvet BPE) against HuggingFace
   `transformers.AutoTokenizer` and reports available CPU inference baselines.
"""

import argparse
import mmap
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
import torch
import torch.nn.functional as F

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8


class GGUFReader:
    SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    SCALAR_FMTS = {
        0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
        6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d",
    }

    def __init__(self, path: str):
        self.path = path
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        self.kv = {}
        self.tensors = {}
        self.data_offset = 0
        self._parse()

    def close(self):
        self.mm.close()
        self.f.close()

    def _read_str(self, off: int):
        ln, = struct.unpack_from("<Q", self.mm, off)
        off += 8
        return self.mm[off : off + ln].decode("utf-8", errors="replace"), off + ln

    def _parse(self):
        magic, ver, n_tensors, n_kv = struct.unpack_from("<4sIQQ", self.mm, 0)
        assert magic == b"GGUF" and ver in (2, 3), f"Invalid GGUF header: {magic} v{ver}"
        off = 24
        align = 32
        for _ in range(n_kv):
            k, off = self._read_str(off)
            vt, = struct.unpack_from("<I", self.mm, off)
            off += 4
            if vt in self.SCALAR_SIZES:
                v, = struct.unpack_from(self.SCALAR_FMTS[vt], self.mm, off)
                off += self.SCALAR_SIZES[vt]
                self.kv[k] = v
                if k == "general.alignment":
                    align = int(v)
            elif vt == 8:
                v, off = self._read_str(off)
                self.kv[k] = v
            elif vt == 9:
                et, alen = struct.unpack_from("<IQ", self.mm, off)
                off += 12
                if et in self.SCALAR_SIZES:
                    off += self.SCALAR_SIZES[et] * alen
                    self.kv[k] = f"<array type={et} len={alen}>"
                elif et == 8:
                    # Skip strings fast; store vocab length for metadata
                    if k == "tokenizer.ggml.tokens":
                        self.kv["_vocab_len"] = alen
                    for _ in range(alen):
                        ln, = struct.unpack_from("<Q", self.mm, off)
                        off += 8 + ln
                else:
                    raise ValueError(f"Unsupported nested array elem type {et}")
            else:
                raise ValueError(f"Unsupported GGUF value type {vt}")

        raw_tensors = []
        for _ in range(n_tensors):
            name, off = self._read_str(off)
            ndims, = struct.unpack_from("<I", self.mm, off)
            off += 4
            dims = struct.unpack_from(f"<{ndims}Q", self.mm, off)
            off += 8 * ndims
            gtype, rel_off = struct.unpack_from("<IQ", self.mm, off)
            off += 12
            raw_tensors.append((name, dims, gtype, rel_off))

        self.data_offset = ((off + align - 1) // align) * align
        for name, dims, gtype, rel_off in raw_tensors:
            self.tensors[name] = {
                "dims": dims,  # GGML order: (ne0, ne1, ...) where ne0 is contiguous inner dim
                "type": gtype,
                "abs_off": self.data_offset + rel_off,
            }

    def get_tensor_f32(self, name: str) -> torch.Tensor:
        info = self.tensors[name]
        dims = info["dims"]
        gtype = info["type"]
        abs_off = info["abs_off"]
        numel = 1
        for d in dims:
            numel *= d
        # PyTorch shape reverses GGML dims: (ne1, ne0) so row-major inner dim = ne0
        shape = tuple(reversed(dims))

        if gtype == GGML_TYPE_F32:
            buf = bytearray(self.mm[abs_off : abs_off + numel * 4])
            return torch.frombuffer(buf, dtype=torch.float32).clone().reshape(shape)

        if gtype == GGML_TYPE_Q8_0:
            # Q8_0: blocks of 32 elements -> 2-byte fp16 scale + 32 int8 quants = 34 bytes/block
            nblocks = numel // 32
            nbytes = nblocks * 34
            raw = bytearray(self.mm[abs_off : abs_off + nbytes])
            u8 = torch.frombuffer(raw, dtype=torch.uint8).reshape(nblocks, 34)
            scales = u8[:, :2].contiguous().view(torch.float16).to(torch.float32)  # (nblocks, 1)
            quants = u8[:, 2:].contiguous().view(torch.int8).to(torch.float32)     # (nblocks, 32)
            return (quants * scales).reshape(shape)

        if gtype == GGML_TYPE_Q4_0:
            # Q4_0: blocks of 32 elements -> 2-byte fp16 scale + 16 packed uint8 = 18 bytes/block
            nblocks = numel // 32
            nbytes = nblocks * 18
            raw = bytearray(self.mm[abs_off : abs_off + nbytes])
            u8 = torch.frombuffer(raw, dtype=torch.uint8).reshape(nblocks, 18)
            scales = u8[:, :2].contiguous().view(torch.float16).to(torch.float32)  # (nblocks, 1)
            packed = u8[:, 2:]                                                      # (nblocks, 16)
            lo = (packed & 0x0F).to(torch.int8) - 8
            hi = ((packed >> 4) & 0x0F).to(torch.int8) - 8
            quants = torch.cat([lo, hi], dim=1).to(torch.float32)                   # (nblocks, 32)
            return (quants * scales).reshape(shape)

        if gtype == 14:  # GGML_TYPE_Q6_K
            # Q6_K: 256 elements/block -> ql[128] + qh[64] + scales[16](i8) + d(f16) = 210 bytes
            nblocks = numel // 256
            nbytes = nblocks * 210
            raw = bytearray(self.mm[abs_off : abs_off + nbytes])
            u8 = torch.frombuffer(raw, dtype=torch.uint8).reshape(nblocks, 210)
            ql = u8[:, :128].reshape(nblocks, 2, 64)
            qh = u8[:, 128:192].reshape(nblocks, 2, 32)
            sc = u8[:, 192:208].contiguous().view(torch.int8).to(torch.float32).reshape(nblocks, 2, 8)
            d = u8[:, 208:210].contiguous().view(torch.float16).to(torch.float32).reshape(nblocks, 1, 1)
            ql_lo = ql[:, :, :32]
            ql_hi = ql[:, :, 32:]
            q1 = ((ql_lo & 0x0F) | (((qh >> 0) & 3) << 4)).to(torch.int16) - 32
            q2 = ((ql_hi & 0x0F) | (((qh >> 2) & 3) << 4)).to(torch.int16) - 32
            q3 = ((ql_lo >> 4)   | (((qh >> 4) & 3) << 4)).to(torch.int16) - 32
            q4 = ((ql_hi >> 4)   | (((qh >> 6) & 3) << 4)).to(torch.int16) - 32
            # Each 32-element group splits into two 16-element sub-blocks with consecutive scales
            def _scale32(q32, s_idx):
                s0 = sc[:, :, s_idx : s_idx + 1]      # (nb, 2, 1)
                s1 = sc[:, :, s_idx + 1 : s_idx + 2]
                return torch.cat([q32[:, :, :16].to(torch.float32) * s0,
                                  q32[:, :, 16:].to(torch.float32) * s1], dim=2)
            out_half = torch.cat([_scale32(q1, 0), _scale32(q2, 2), _scale32(q3, 4), _scale32(q4, 6)], dim=2)
            return (out_half * d).reshape(shape)

        raise ValueError(f"Unsupported ggml_type={gtype} for tensor {name}")


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * w


def apply_rope(x: torch.Tensor, pos: torch.Tensor, theta: float, neox: bool = True) -> torch.Tensor:
    # x: (seq_len, n_heads, head_dim)
    # GGUF convention: `qwen2` uses NeoX half-split `(i, i + d/2)`;
    # `llama` permutes Q/K weights during conversion and uses interleaved `(2i, 2i+1)`.
    seq_len, n_heads, head_dim = x.shape
    half = head_dim // 2
    freqs = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) * 2.0 / head_dim))
    angles = torch.outer(pos.to(torch.float32), freqs)  # (seq_len, half)
    cos = angles.cos().unsqueeze(1)
    sin = angles.sin().unsqueeze(1)
    if neox:
        x0 = x[..., :half]
        x1 = x[..., half:]
        return torch.cat([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1)
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x0 * cos - x1 * sin
    out[..., 1::2] = x0 * sin + x1 * cos
    return out


@torch.no_grad()
def run_reference_forward(gguf_path: str, prompt_ids: list[int], max_new: int = 8):
    t_load0 = time.perf_counter()
    r = GGUFReader(gguf_path)
    arch = r.kv["general.architecture"]
    dim = int(r.kv[f"{arch}.embedding_length"])
    n_layers = int(r.kv[f"{arch}.block_count"])
    n_heads = int(r.kv[f"{arch}.attention.head_count"])
    n_kv_heads = int(r.kv.get(f"{arch}.attention.head_count_kv", n_heads))
    head_dim = int(r.kv.get(f"{arch}.rope.dimension_count", dim // n_heads))
    rope_theta = float(r.kv.get(f"{arch}.rope.freq_base", 10000.0))
    rms_eps = float(r.kv.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5))

    tok_embd = r.get_tensor_f32("token_embd.weight")
    out_norm = r.get_tensor_f32("output_norm.weight")
    out_weight = r.get_tensor_f32("output.weight") if "output.weight" in r.tensors else tok_embd

    layers = []
    for i in range(n_layers):
        p = f"blk.{i}."
        layer = {
            "attn_norm": r.get_tensor_f32(p + "attn_norm.weight"),
            "wq": r.get_tensor_f32(p + "attn_q.weight"),
            "wk": r.get_tensor_f32(p + "attn_k.weight"),
            "wv": r.get_tensor_f32(p + "attn_v.weight"),
            "wo": r.get_tensor_f32(p + "attn_output.weight"),
            "bq": r.get_tensor_f32(p + "attn_q.bias") if (p + "attn_q.bias") in r.tensors else None,
            "bk": r.get_tensor_f32(p + "attn_k.bias") if (p + "attn_k.bias") in r.tensors else None,
            "bv": r.get_tensor_f32(p + "attn_v.bias") if (p + "attn_v.bias") in r.tensors else None,
            "ffn_norm": r.get_tensor_f32(p + "ffn_norm.weight"),
            "wgate": r.get_tensor_f32(p + "ffn_gate.weight"),
            "wup": r.get_tensor_f32(p + "ffn_up.weight"),
            "wdown": r.get_tensor_f32(p + "ffn_down.weight"),
        }
        layers.append(layer)
    r.close()
    t_load1 = time.perf_counter()

    # KV cache for incremental greedy generation
    kv_k = [None] * n_layers
    kv_v = [None] * n_layers
    n_rep = n_heads // n_kv_heads

    def forward_tokens(tok_ids: list[int], start_pos: int) -> torch.Tensor:
        seq_len = len(tok_ids)
        x = tok_embd[tok_ids]  # (seq_len, dim)
        pos = torch.arange(start_pos, start_pos + seq_len)

        for li, ly in enumerate(layers):
            h = rms_norm(x, ly["attn_norm"], rms_eps)
            q = F.linear(h, ly["wq"], ly["bq"]).view(seq_len, n_heads, head_dim)
            k = F.linear(h, ly["wk"], ly["bk"]).view(seq_len, n_kv_heads, head_dim)
            v = F.linear(h, ly["wv"], ly["bv"]).view(seq_len, n_kv_heads, head_dim)

            use_neox = (arch == "qwen2")
            q = apply_rope(q, pos, rope_theta, neox=use_neox)
            k = apply_rope(k, pos, rope_theta, neox=use_neox)

            if kv_k[li] is None:
                kv_k[li] = k
                kv_v[li] = v
            else:
                kv_k[li] = torch.cat([kv_k[li], k], dim=0)
                kv_v[li] = torch.cat([kv_v[li], v], dim=0)

            k_full = kv_k[li].repeat_interleave(n_rep, dim=1)  # (tot_len, n_heads, head_dim)
            v_full = kv_v[li].repeat_interleave(n_rep, dim=1)

            # (n_heads, seq_len, head_dim) @ (n_heads, head_dim, tot_len)
            qt = q.transpose(0, 1)
            kt = k_full.transpose(0, 1)
            vt = v_full.transpose(0, 1)
            scores = torch.matmul(qt, kt.transpose(-2, -1)) / (head_dim ** 0.5)
            if seq_len > 1:
                tot_len = k_full.shape[0]
                mask = torch.triu(torch.full((seq_len, tot_len), float("-inf")), diagonal=tot_len - seq_len + 1)
                scores = scores + mask.unsqueeze(0)
            attn = torch.softmax(scores, dim=-1)
            out = torch.matmul(attn, vt).transpose(0, 1).contiguous().view(seq_len, dim)
            x = x + F.linear(out, ly["wo"])

            h2 = rms_norm(x, ly["ffn_norm"], rms_eps)
            ffn = F.silu(F.linear(h2, ly["wgate"])) * F.linear(h2, ly["wup"])
            x = x + F.linear(ffn, ly["wdown"])

        h_last = rms_norm(x[-1:], out_norm, rms_eps)
        return F.linear(h_last, out_weight).squeeze(0)

    t_pf0 = time.perf_counter()
    logits = forward_tokens(prompt_ids, 0)
    t_pf1 = time.perf_counter()

    top_vals, top_idx = torch.topk(logits, 10)
    top10 = [(int(idx), round(float(val), 5)) for idx, val in zip(top_idx, top_vals)]

    gen_ids = []
    cur_pos = len(prompt_ids)
    next_tok = int(top_idx[0])
    gen_ids.append(next_tok)
    t_dec0 = time.perf_counter()
    for _ in range(max_new - 1):
        logits = forward_tokens([next_tok], cur_pos)
        cur_pos += 1
        next_tok = int(torch.argmax(logits))
        gen_ids.append(next_tok)
    t_dec1 = time.perf_counter()

    decode_toks = max(1, max_new - 1)
    decode_tps = decode_toks / max(1e-9, t_dec1 - t_dec0)
    return {
        "arch": arch,
        "load_dequant_s": round(t_load1 - t_load0, 3),
        "prefill_ms": round((t_pf1 - t_pf0) * 1000.0, 2),
        "decode_tps": round(decode_tps, 2),
        "top10_logits": top10,
        "greedy_ids": gen_ids,
    }


def verify_velvet_tokenizer(velvet_bin: str):
    from transformers import AutoTokenizer

    prompts = [
        "Hello, world!",
        "The capital of France is",
        "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)",
        "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n",
        "1234567890 + 42 = 1234567932",
    ]
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models = [
        ("HuggingFaceTB/SmolLM2-135M-Instruct", os.path.join(repo_root, "models", "SmolLM2-135M-Instruct-Q8_0.gguf")),
        ("Qwen/Qwen2.5-0.5B-Instruct", os.path.join(repo_root, "models", "qwen2.5-0.5b-instruct-q8_0.gguf")),
    ]
    all_ok = True
    for repo, gguf_path in models:
        tok = AutoTokenizer.from_pretrained(repo)
        out = subprocess.check_output([velvet_bin, gguf_path], text=True)
        vlv_cases = {}
        for line in out.splitlines():
            m = re.match(r"CASE (\d+) ids=\[([^\]]*)\] roundtrip=(\w+)", line)
            if m:
                ids = [int(x) for x in m.group(2).split(",") if x]
                vlv_cases[int(m.group(1))] = (ids, m.group(3))
        matches = 0
        for idx, p in enumerate(prompts):
            ref = tok.encode(p, add_special_tokens=False)
            got, rt = vlv_cases[idx]
            if ref == got and rt == "OK":
                matches += 1
            else:
                all_ok = False
                print(f"MISMATCH {repo} case {idx}: ref={ref} got={got} rt={rt}")
        print(f"TOKENIZER_CROSSCHECK {repo.split('/')[-1]}: {matches}/{len(prompts)} BIT-EXACT")
    return all_ok


def check_cpu_baselines():
    info = {}
    for pkg in ("torch", "transformers", "vllm", "llama_cpp", "onnxruntime", "ctransformers"):
        try:
            m = __import__(pkg)
            info[pkg] = getattr(m, "__version__", "installed")
        except Exception:
            info[pkg] = "not_installed"
    for exe in ("ollama", "llama-cli", "llama-bench", "gcc", "clang"):
        info[f"bin:{exe}"] = shutil.which(exe) or "not_found"
    info["torch_threads"] = torch.get_num_threads()
    return info


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(repo_root, "models", "SmolLM2-135M-Instruct-Q8_0.gguf"))
    ap.add_argument("--repo", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--velvet-tok-bin", default="/tmp/test_tokenizer")
    ap.add_argument("--skip-tok-check", action="store_true")
    args = ap.parse_args()

    print("=== CPU Baseline Environment ===")
    for k, v in check_cpu_baselines().items():
        print(f"  {k}: {v}")

    if not args.skip_tok_check and os.path.exists(args.velvet_tok_bin):
        print("\n=== Pure-Velvet vs HuggingFace Tokenizer Cross-Check ===")
        ok = verify_velvet_tokenizer(args.velvet_tok_bin)
        if not ok:
            sys.exit(1)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.repo)
    prompt_ids = tok.encode(args.prompt, add_special_tokens=False)
    print(f"\n=== PyTorch Reference Oracle ({os.path.basename(args.model)}) ===")
    print(f"  prompt: {args.prompt!r}")
    print(f"  prompt_ids: {prompt_ids}")
    res = run_reference_forward(args.model, prompt_ids, max_new=args.max_new)
    decoded = tok.decode(res["greedy_ids"])
    print(f"  arch={res['arch']} load+dequant={res['load_dequant_s']}s prefill={res['prefill_ms']}ms torch_decode={res['decode_tps']} tok/s")
    print(f"  top10_logits={res['top10_logits'][:5]}")
    print(f"  greedy_ids={res['greedy_ids']}")
    print(f"  greedy_text={decoded!r}")


if __name__ == "__main__":
    main()
