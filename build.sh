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

echo "[1/5] Building velvet-llm (Stage 25 comptime Q4_0_8x8 + unified Vulkan/PTX + OpenAI SSE + WAL/Merkle DB)..."
"$VELVETC" --allow-cap --crash-trace -I "$VELVET_LANG_DIR" -I "$ROOT_DIR" -I "$ROOT_DIR/src" \
  "$ROOT_DIR/src/velvet_llm.vlv" -o "$ROOT_DIR/build/velvet-llm.tmp" && mv "$ROOT_DIR/build/velvet-llm.tmp" "$ROOT_DIR/build/velvet-llm"

echo "[2/5] Building velvet-router (prefix-aware fleet load balancer + P/D coordinator + certified routing)..."
"$VELVETC" --allow-cap --crash-trace -I "$VELVET_LANG_DIR" -I "$ROOT_DIR" -I "$ROOT_DIR/src" \
  "$ROOT_DIR/src/velvet_router.vlv" -o "$ROOT_DIR/build/velvet-router.tmp" && mv "$ROOT_DIR/build/velvet-router.tmp" "$ROOT_DIR/build/velvet-router"

echo "[3/5] Building velvet-qwen4-server (Qwen4-35B-A3B OpenAI SSE server + native MTP/n-gram speculative decode)..."
"$VELVETC" --allow-cap --crash-trace -I "$VELVET_LANG_DIR" -I "$ROOT_DIR" -I "$ROOT_DIR/src" \
  "$ROOT_DIR/src/qwen4_server.vlv" -o "$ROOT_DIR/build/velvet-qwen4-server.tmp" && mv "$ROOT_DIR/build/velvet-qwen4-server.tmp" "$ROOT_DIR/build/velvet-qwen4-server"

echo "[4/5] Building velvet-qwen4 (Qwen4-35B-A3B CLI & benchmark suite)..."
"$VELVETC" --allow-cap -I "$VELVET_LANG_DIR" -I "$ROOT_DIR" -I "$ROOT_DIR/src" \
  "$ROOT_DIR/tests/test_qwen4.vlv" -o "$ROOT_DIR/build/velvet-qwen4.tmp" && mv "$ROOT_DIR/build/velvet-qwen4.tmp" "$ROOT_DIR/build/velvet-qwen4"

if [[ -x "$X86_VERIFY" ]]; then
  echo "[5/5] Verifying all 4 ELF64 binaries + 4-core Wall-1/Wall-3 formal certification..."
  for bin in velvet-llm velvet-router velvet-qwen4-server velvet-qwen4; do
    echo -n "  $bin: "
    "$X86_VERIFY" 0 "$ROOT_DIR/build/$bin"
  done
  echo "  cert_all_cores (PagedKV + HTTP Framing + Merkle WAL + Prefix-Router):"
  "$VELVETC" --cert --allow-syscalls 231 -I "$VELVET_LANG_DIR" -I "$ROOT_DIR" \
    "$ROOT_DIR/tests/cert_all_cores.vlv" -o /tmp/velvet_cert_all_cores_check
  /tmp/velvet_cert_all_cores_check
  rm -f /tmp/velvet_cert_all_cores_check
fi

ls -lh "$ROOT_DIR/build/velvet-llm" "$ROOT_DIR/build/velvet-router" "$ROOT_DIR/build/velvet-qwen4-server" "$ROOT_DIR/build/velvet-qwen4"
