#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VELVET_LANG_DIR="${VELVET_LANG_DIR:-$(cd "$ROOT_DIR/.." && pwd)/velvet-lang}"
VELVETC="${VELVETC:-$VELVET_LANG_DIR/build/velvetc}"
X86_VERIFY="${X86_VERIFY:-$VELVET_LANG_DIR/build/vlv_x86_verify}"

if [[ ! -x "$VELVETC" ]]; then
  echo "ERROR: velvetc not found at $VELVETC" >&2
  echo "Clone velvet-lang alongside velvet-llm or set VELVET_LANG_DIR=/path/to/velvet-lang" >&2
  exit 1
fi

mkdir -p "$ROOT_DIR/build"

echo "[1/4] Building velvet-llm (unified CPU + Vulkan GPU + PTX + OpenAI SSE + WAL/Merkle DB)..."
"$VELVETC" --allow-cap -I "$VELVET_LANG_DIR" -I "$ROOT_DIR/src" \
  "$ROOT_DIR/src/velvet_llm.vlv" -o "$ROOT_DIR/build/velvet-llm"

echo "[2/4] Building velvet-router (prefix-aware fleet load balancer + P/D coordinator)..."
"$VELVETC" --allow-cap -I "$VELVET_LANG_DIR" -I "$ROOT_DIR/src" \
  "$ROOT_DIR/src/velvet_router.vlv" -o "$ROOT_DIR/build/velvet-router"

echo "[3/4] Building velvet-qwen4 (Qwen4-35B-A3B hybrid Gated-DeltaNet + 256-expert MoE)..."
"$VELVETC" --allow-cap -I "$VELVET_LANG_DIR" -I "$ROOT_DIR/src" \
  "$ROOT_DIR/tests/test_qwen4.vlv" -o "$ROOT_DIR/build/velvet-qwen4"

if [[ -x "$X86_VERIFY" ]]; then
  echo "[4/4] Verifying all 3 ELF64 binaries (W^X, exact decode, 16B aligned frames)..."
  for bin in velvet-llm velvet-router velvet-qwen4; do
    echo -n "  $bin: "
    "$X86_VERIFY" 0 < "$ROOT_DIR/build/$bin"
  done
  echo "  cert_paged_kv (Wall-1 SMT + Wall-3 ELF64 TV):"
  "$VELVETC" --cert --allow-syscalls 231 -I "$VELVET_LANG_DIR" \
    "$ROOT_DIR/tests/cert_paged_kv.vlv" -o /tmp/velvet_cert_paged_kv_check
  /tmp/velvet_cert_paged_kv_check
  rm -f /tmp/velvet_cert_paged_kv_check
fi

ls -lh "$ROOT_DIR/build/velvet-llm" "$ROOT_DIR/build/velvet-router" "$ROOT_DIR/build/velvet-qwen4"
