#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

BARE_BIN="${BARE_BIN:-bare}"
BARE_MODEL="${BARE_MODEL:-RadixArk/Qwen4-35B-A3B-NVFP4}"
BARE_DRAFTER_REPO="${BARE_DRAFTER_REPO:-RadixArk/Qwen4-35B-A3B-Dflash2}"
BARE_HOST="${BARE_HOST:-127.0.0.1}"
BARE_PORT="${BARE_PORT:-8080}"
BARE_MODE="${BARE_MODE:-exact}"
BARE_DEFAULT_TEMPERATURE="${BARE_DEFAULT_TEMPERATURE-0.4}"
BARE_DEFAULT_TOP_P="${BARE_DEFAULT_TOP_P-0.85}"
BARE_DEFAULT_TOP_K="${BARE_DEFAULT_TOP_K-12}"
BARE_DEFAULT_PRESENCE_PENALTY="${BARE_DEFAULT_PRESENCE_PENALTY-0.0}"
BARE_DEFAULT_REPETITION_PENALTY="${BARE_DEFAULT_REPETITION_PENALTY-1.0}"
BARE_SPEC="${BARE_SPEC:-1}"
BARE_DRAFT_STEPS="${BARE_DRAFT_STEPS:-auto}"
BARE_SHORTLIST_LEN="${BARE_SHORTLIST_LEN:-65536}"
BARE_FP8_DENSE="${BARE_FP8_DENSE:-1}"
BARE_BATCH_LANES="${BARE_BATCH_LANES:-1}"
BARE_MAX_SEQ_LEN="${BARE_MAX_SEQ_LEN:-262144}"
BARE_SSD_CACHE_DIR="${BARE_SSD_CACHE_DIR:-$HOME/.cache/bare/qwen4-ssd}"
BARE_SSD_CACHE_GB="${BARE_SSD_CACHE_GB:-32}"
BARE_VMM_SHRINK="${BARE_VMM_SHRINK:-0}"
BARE_DISABLE_VMM="${BARE_DISABLE_VMM:-0}"

is_truthy() {
  local value="${1:-}"
  value="${value#"${value%%[![:space:]]*}"}"
  value="${value%"${value##*[![:space:]]}"}"
  value="${value,,}"
  case "$value" in
    1|true|yes|on) return 0 ;;
    *) return 1 ;;
  esac
}

PID_FILE="$ROOT_DIR/bare.pid"
mkdir -p "$ROOT_DIR/logs" "$BARE_SSD_CACHE_DIR"
LOG_FILE="$ROOT_DIR/logs/bare.log"

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "BARE is already running (PID $(cat "$PID_FILE")). Use ./status.sh or ./stop.sh."
  exit 0
fi

ensure_dflash2_dir() {
  local model_spec="$1"
  if [[ -d "$model_spec/Dflash2" && -f "$model_spec/Dflash2/model.safetensors" ]]; then
    return 0
  fi
  local slug="${model_spec//\//--}"
  local cached_bundled="$HOME/.cache/bare/models/${slug}/Dflash2"
  if [[ -f "$cached_bundled/config.json" && -f "$cached_bundled/model.safetensors" ]]; then
    return 0
  fi
  local dslug="${BARE_DRAFTER_REPO//\//--}"
  local ddir="$HOME/.cache/bare/models/${dslug}"
  mkdir -p "$ddir"
  local auth=()
  if [[ -n "${HF_TOKEN:-}" ]]; then
    auth=(-H "Authorization: Bearer ${HF_TOKEN}")
  fi
  for f in config.json model.safetensors; do
    if [[ ! -f "$ddir/$f" ]]; then
      echo "Downloading ${BARE_DRAFTER_REPO}/${f} -> ${ddir}/${f}" >&2
      curl -fL --progress-bar -C - "${auth[@]}" \
        -o "$ddir/${f}.part" \
        "https://huggingface.co/${BARE_DRAFTER_REPO}/resolve/main/${f}"
      mv "$ddir/${f}.part" "$ddir/$f"
    fi
  done
  echo "$ddir"
}

ARGS=(serve "$BARE_MODEL" --host "$BARE_HOST" --port "$BARE_PORT" --mode "$BARE_MODE" --batch-lanes "$BARE_BATCH_LANES" --max-seq-len "$BARE_MAX_SEQ_LEN")
if [[ "$BARE_SPEC" == "1" ]]; then
  if [[ -n "${BARE_DRAFTER:-}" ]]; then
    ARGS+=(--drafter "$BARE_DRAFTER")
  else
    RESOLVED_DRAFTER="$(ensure_dflash2_dir "$BARE_MODEL")"
    if [[ -n "$RESOLVED_DRAFTER" ]]; then
      ARGS+=(--drafter "$RESOLVED_DRAFTER")
    else
      ARGS+=(--spec)
    fi
  fi
  ARGS+=(--draft-steps "$BARE_DRAFT_STEPS")
  if [[ "${BARE_NO_SHORTLIST:-0}" == "1" ]]; then
    ARGS+=(--no-shortlist)
  elif [[ -n "${BARE_SHORTLIST_LEN:-}" ]]; then
    ARGS+=(--shortlist-len "$BARE_SHORTLIST_LEN")
  fi
fi
if [[ "$BARE_FP8_DENSE" == "1" ]]; then
  ARGS+=(--fp8-dense)
fi
if [[ -n "${BARE_LORAS:-}" ]]; then
  # shellcheck disable=SC2206
  LORA_ITEMS=($BARE_LORAS)
  for item in "${LORA_ITEMS[@]}"; do
    ARGS+=(--lora "$item")
  done
fi
if [[ -n "${BARE_DEFAULT_LORA:-}" ]]; then
  ARGS+=(--default-lora "$BARE_DEFAULT_LORA")
fi
if [[ -n "${BARE_LORA_SCALE:-}" ]]; then
  ARGS+=(--lora-scale "$BARE_LORA_SCALE")
fi
if [[ "${BARE_LORA_MERGE:-0}" == "1" ]]; then
  ARGS+=(--lora-merge)
fi
if [[ -n "${BARE_MAX_MEM_GB:-}" ]]; then
  ARGS+=(--max-mem-gb "$BARE_MAX_MEM_GB")
fi
if [[ -n "${BARE_PREFIX_SLOTS:-}" ]]; then
  ARGS+=(--prefix-slots "$BARE_PREFIX_SLOTS")
fi
if [[ -n "${BARE_PREFIX_CACHE_RAM_PERCENT:-}" ]]; then
  ARGS+=(--prefix-cache-ram-percent "$BARE_PREFIX_CACHE_RAM_PERCENT")
fi
if [[ -n "$BARE_DEFAULT_TEMPERATURE" ]]; then
  ARGS+=(--default-temperature "$BARE_DEFAULT_TEMPERATURE")
fi
if [[ -n "$BARE_DEFAULT_TOP_P" ]]; then
  ARGS+=(--default-top-p "$BARE_DEFAULT_TOP_P")
fi
if [[ -n "$BARE_DEFAULT_TOP_K" ]]; then
  ARGS+=(--default-top-k "$BARE_DEFAULT_TOP_K")
fi
if [[ -n "$BARE_DEFAULT_PRESENCE_PENALTY" ]]; then
  ARGS+=(--default-presence-penalty "$BARE_DEFAULT_PRESENCE_PENALTY")
fi
if [[ -n "$BARE_DEFAULT_REPETITION_PENALTY" ]]; then
  ARGS+=(--default-repetition-penalty "$BARE_DEFAULT_REPETITION_PENALTY")
fi
if [[ -n "$BARE_SSD_CACHE_DIR" ]]; then
  ARGS+=(--ssd-cache-dir "$BARE_SSD_CACHE_DIR" --ssd-cache-gb "$BARE_SSD_CACHE_GB")
fi
if [[ -n "${BARE_CORS_ORIGIN:-}" ]]; then
  ARGS+=(--cors-origin "$BARE_CORS_ORIGIN")
fi
if is_truthy "$BARE_DISABLE_VMM"; then
  ARGS+=(--no-vmm-kv)
fi
if is_truthy "$BARE_VMM_SHRINK"; then
  ARGS+=(--vmm-shrink)
fi

echo "Starting Qwen4-35B-A3B on BARE ($BARE_HOST:$BARE_PORT)..."
nohup "$BARE_BIN" "${ARGS[@]}" >>"$LOG_FILE" 2>&1 &
PID=$!
echo "$PID" > "$PID_FILE"

for _ in {1..240}; do
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "BARE exited unexpectedly. Last log lines:" >&2
    tail -n 30 "$LOG_FILE" >&2
    rm -f "$PID_FILE"
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:${BARE_PORT}/health" >/dev/null 2>&1; then
    echo "Ready on http://127.0.0.1:${BARE_PORT} (PID $PID)"
    exit 0
  fi
  sleep 0.5
done

echo "Timed out waiting for health check; inspect ./logs.sh" >&2
exit 1
