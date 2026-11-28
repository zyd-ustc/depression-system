#!/usr/bin/env bash
set -euo pipefail

# Dedicated ModelArts Ascend 910 NPU launcher for 3-chip parallel evaluation.
# IMPORTANT: Logical device 3 (NPU 6 Chip 1, port 8193) hosts Qwen3-VL-8B-Instruct
# and MUST NEVER be touched. We strictly use free logical devices 0, 1, 2:
#   - Device 0 (NPU 4 Chip 0, port 8195): qwen3-4b
#   - Device 1 (NPU 4 Chip 1, port 8196): qwen3-8b
#   - Device 2 (NPU 6 Chip 0, port 8197): qwen3-8b-b

VLLM_BIN="/data/zyd_workspace/qwen_pe/venv/qwen-pe-vllm-ascend/bin/vllm"
BASE_DIR="/data/zyd_workspace/depression-system"
LOG_DIR="${BASE_DIR}/logs"
mkdir -p "${LOG_DIR}"

QWEN4B_MODEL="/data/ltj/modelscope/Qwen3-4B-Instruct-2507"
QWEN8B_MODEL="/data/ltj/modelscope/Qwen3-8B"

QWEN4B_PORT=8195
QWEN8B_PORT=8196
QWEN8B_B_PORT=8197

start_one() {
  local name="$1"
  local device="$2"
  local model_path="$3"
  local port="$4"
  local pid_file="${LOG_DIR}/vllm_${name}.pid"
  local log_file="${LOG_DIR}/vllm_${name}.log"

  if [[ -f "${pid_file}" ]] && kill -0 "$(cat "${pid_file}")" 2>/dev/null; then
    echo "[${name}] already running (PID $(cat "${pid_file}") on port ${port})"
    return 0
  fi

  echo "[${name}] starting on ASCEND_RT_VISIBLE_DEVICES=${device}, port=${port} ..."
  ASCEND_RT_VISIBLE_DEVICES="${device}" \
  nohup "${VLLM_BIN}" serve "${model_path}" \
    --host 127.0.0.1 \
    --port "${port}" \
    --served-model-name "${name}" \
    --dtype bfloat16 \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.80 \
    --enable-prefix-caching \
    --enforce-eager \
    > "${log_file}" 2>&1 < /dev/null &
  echo $! > "${pid_file}"
  echo "[${name}] launched PID $(cat "${pid_file}"), log: ${log_file}"
}

stop_one() {
  local name="$1"
  local pid_file="${LOG_DIR}/vllm_${name}.pid"
  if [[ -f "${pid_file}" ]]; then
    local pid
    pid="$(cat "${pid_file}")"
    if kill -0 "${pid}" 2>/dev/null; then
      echo "[${name}] stopping PID ${pid} ..."
      kill "${pid}" || true
      for _ in $(seq 1 15); do
        if ! kill -0 "${pid}" 2>/dev/null; then
          break
        fi
        sleep 1
      done
      if kill -0 "${pid}" 2>/dev/null; then
        kill -9 "${pid}" || true
      fi
    fi
    rm -f "${pid_file}"
    echo "[${name}] stopped."
  else
    echo "[${name}] no pid file."
  fi
}

status_one() {
  local name="$1"
  local port="$2"
  local pid_file="${LOG_DIR}/vllm_${name}.pid"
  local pid="-"
  if [[ -f "${pid_file}" ]]; then
    pid="$(cat "${pid_file}")"
  fi
  if [[ "${pid}" != "-" ]] && kill -0 "${pid}" 2>/dev/null; then
    if curl -fsS --max-time 3 "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1; then
      echo "[${name}] RUNNING & READY (PID ${pid}, port ${port})"
    else
      echo "[${name}] RUNNING (warming up, PID ${pid}, port ${port})"
    fi
  else
    echo "[${name}] STOPPED"
  fi
}

case "${1:-status}" in
  start)
    start_one "qwen3-4b" "0" "${QWEN4B_MODEL}" "${QWEN4B_PORT}"
    start_one "qwen3-8b" "1" "${QWEN8B_MODEL}" "${QWEN8B_PORT}"
    start_one "qwen3-8b-b" "2" "${QWEN8B_MODEL}" "${QWEN8B_B_PORT}"
    ;;
  stop)
    stop_one "qwen3-4b"
    stop_one "qwen3-8b"
    stop_one "qwen3-8b-b"
    ;;
  status)
    status_one "qwen3-4b" "${QWEN4B_PORT}"
    status_one "qwen3-8b" "${QWEN8B_PORT}"
    status_one "qwen3-8b-b" "${QWEN8B_B_PORT}"
    ;;
  *)
    echo "Usage: $0 {start|stop|status}"
    exit 1
    ;;
esac
