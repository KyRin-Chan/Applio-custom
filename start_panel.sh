#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Personal Cloud GPU On-start Script for Applio-custom
# - Auto-detects already-deployed environments for fast container stop/start
# - Automatic retry with backoff for network downloads, installs & startup
# - Global uv install (/usr/local/bin)
# - Reuses container PyTorch/CUDA (--system-site-packages) with auto fallback
#   to standalone Python 3.12 + CUDA wheel (cu128 / cu126 / cu121)
# - Safe PID tracking & self-kill protection when executed via `bash -c`
# - Pre-launch Python & CUDA smoke test
# - Gradio Basic Auth + Cloudflare Tunnel (CF_TUNNEL_TOKEN or Quick Tunnel)
# ==============================================================================

export DEBIAN_FRONTEND="${DEBIAN_FRONTEND:-noninteractive}"
export UV_LINK_MODE="${UV_LINK_MODE:-copy}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-120}"
export PATH="/usr/local/bin:$HOME/.local/bin:$PATH"

APPLIO_REPO="${APPLIO_REPO:-https://github.com/KyRin-Chan/Applio-custom.git}"
APPLIO_BRANCH="${APPLIO_BRANCH:-main}"
APPLIO_DIR="${APPLIO_DIR:-/workspace/Applio-custom}"
APPLIO_PORT="${APPLIO_PORT:-6969}"
APPLIO_SERVER_NAME="${APPLIO_SERVER_NAME:-0.0.0.0}"
APPLIO_AUTH="${APPLIO_AUTH:-}"
CF_TUNNEL_TOKEN="${CF_TUNNEL_TOKEN:-}"
USE_SYSTEM_TORCH="${USE_SYSTEM_TORCH:-auto}"
TORCH_CUDA_TAG="${TORCH_CUDA_TAG:-auto}"
PRE_DOWNLOAD_HPA_RMVPE="${PRE_DOWNLOAD_HPA_RMVPE:-1}"
PRE_DOWNLOAD_HIFIGAN="${PRE_DOWNLOAD_HIFIGAN:-1}"
AUTO_UPDATE_REPO="${AUTO_UPDATE_REPO:-0}"
FORCE_REINSTALL="${FORCE_REINSTALL:-0}"
MAX_RETRIES="${MAX_RETRIES:-3}"
RETRY_DELAY="${RETRY_DELAY:-5}"
START_RETRIES="${START_RETRIES:-2}"

if ! [[ "$MAX_RETRIES" =~ ^[0-9]+$ ]] || (( MAX_RETRIES < 1 )); then
  MAX_RETRIES=3
fi
if ! [[ "$RETRY_DELAY" =~ ^[0-9]+$ ]] || (( RETRY_DELAY < 1 )); then
  RETRY_DELAY=5
fi
if ! [[ "$START_RETRIES" =~ ^[0-9]+$ ]] || (( START_RETRIES < 1 )); then
  START_RETRIES=2
fi
STRICT_PIP_RETRIES=$(( MAX_RETRIES < 2 ? MAX_RETRIES : 2 ))

ACCESS_INFO_FILE="${ACCESS_INFO_FILE:-/workspace/access_info.txt}"
APPLIO_LOG="${APPLIO_LOG:-/workspace/applio.log}"
CF_LOG="${CF_LOG:-/workspace/cloudflared.log}"
APPLIO_PID_FILE="${APPLIO_PID_FILE:-/workspace/applio.pid}"
CF_PID_FILE="${CF_PID_FILE:-/workspace/cloudflared.pid}"

VENV_PY="$APPLIO_DIR/.venv/bin/python"
DEPLOY_MARKER="$APPLIO_DIR/.venv/.deploy_ready"
SMOKE_IMPORTS="import torch, torchaudio, onnxruntime, gradio, faiss, librosa, soundfile, transformers"

log() {
  printf '[start_panel] %s\n' "$*"
}

retry_cmd() {
  local max_attempts="$1"
  local base_delay="$2"
  local desc="$3"
  shift 3

  if ! [[ "$max_attempts" =~ ^[0-9]+$ ]] || (( max_attempts < 1 )); then
    max_attempts=1
  fi
  if ! [[ "$base_delay" =~ ^[0-9]+$ ]] || (( base_delay < 1 )); then
    base_delay=5
  fi

  local attempt=1
  local rc=0
  while true; do
    if "$@"; then
      return 0
    else
      rc=$?
    fi

    if (( attempt >= max_attempts )); then
      log "ERROR: ${desc} failed after ${attempt}/${max_attempts} attempts (exit code ${rc})."
      return "$rc"
    fi

    local sleep_sec=$(( base_delay * attempt ))
    if (( sleep_sec > 30 )); then
      sleep_sec=30
    fi
    log "Warning: ${desc} failed (attempt ${attempt}/${max_attempts}, exit code ${rc}); retrying in ${sleep_sec}s..."
    sleep "$sleep_sec"
    attempt=$(( attempt + 1 ))
  done
}

stop_pid_file() {
  local pid_file="$1"
  if [[ -f "$pid_file" ]]; then
    local old_pid
    old_pid="$(cat "$pid_file" 2>/dev/null || true)"
    if [[ -n "$old_pid" ]] && kill -0 "$old_pid" >/dev/null 2>&1; then
      kill "$old_pid" >/dev/null 2>&1 || true
      sleep 1
      kill -9 "$old_pid" >/dev/null 2>&1 || true
    fi
    rm -f "$pid_file"
  fi
}

compute_req_hash() {
  local req_stream=""
  if [[ -f "$APPLIO_DIR/requirements-engine.txt" ]]; then
    req_stream="$(cat "$APPLIO_DIR/requirements-engine.txt")"$'\n'
  fi
  if [[ -f "$APPLIO_DIR/requirements.txt" ]]; then
    req_stream="${req_stream}$(cat "$APPLIO_DIR/requirements.txt")"
  fi
  if command -v sha256sum >/dev/null 2>&1; then
    printf '%s' "$req_stream" | sha256sum | awk '{print $1}'
  elif command -v md5sum >/dev/null 2>&1; then
    printf '%s' "$req_stream" | md5sum | awk '{print $1}'
  else
    printf '%s' "$req_stream" | cksum | awk '{print $1 "-" $2}'
  fi
}

run_smoke_test() {
  "$VENV_PY" -c "
$SMOKE_IMPORTS
assert torch.cuda.is_available(), 'CUDA unavailable'
_ = torch.zeros(1, device='cuda')
gpu_name = torch.cuda.get_device_name(0)
print(f'[smoke_test] torch={torch.__version__}, onnxruntime={onnxruntime.__version__}, gradio={gradio.__version__}, cuda=True, gpu={gpu_name}')
"
}

read_deploy_marker() {
  DEPLOYED_CUDA_TAG=""
  DEPLOYED_USE_SYSTEM_TORCH=""
  DEPLOYED_TORCH_CUDA_TAG=""
  DEPLOYED_PRE_DOWNLOAD_HIFIGAN=""
  DEPLOYED_REQ_HASH=""
  local k v
  while IFS='=' read -r k v || [[ -n "$k" ]]; do
    v="${v%$'\r'}"
    case "$k" in
      CUDA_TAG) DEPLOYED_CUDA_TAG="$v" ;;
      USE_SYSTEM_TORCH) DEPLOYED_USE_SYSTEM_TORCH="$v" ;;
      TORCH_CUDA_TAG) DEPLOYED_TORCH_CUDA_TAG="$v" ;;
      PRE_DOWNLOAD_HIFIGAN) DEPLOYED_PRE_DOWNLOAD_HIFIGAN="$v" ;;
      REQ_HASH) DEPLOYED_REQ_HASH="$v" ;;
    esac
  done < "$DEPLOY_MARKER"
}

write_deploy_marker() {
  local req_hash
  req_hash="$(compute_req_hash)"
  {
    printf 'CUDA_TAG=%s\n' "$CUDA_TAG"
    printf 'USE_SYSTEM_TORCH=%s\n' "$USE_SYSTEM_TORCH"
    printf 'TORCH_CUDA_TAG=%s\n' "$TORCH_CUDA_TAG"
    printf 'PRE_DOWNLOAD_HIFIGAN=%s\n' "$PRE_DOWNLOAD_HIFIGAN"
    printf 'REQ_HASH=%s\n' "$req_hash"
  } > "$DEPLOY_MARKER"
}

update_repo_if_exists() {
  log "Updating repository in $APPLIO_DIR (branch: $APPLIO_BRANCH)..."
  if retry_cmd "$MAX_RETRIES" "$RETRY_DELAY" "git fetch origin/$APPLIO_BRANCH" \
    git -C "$APPLIO_DIR" fetch origin "$APPLIO_BRANCH" && \
    git -C "$APPLIO_DIR" checkout "$APPLIO_BRANCH"; then
    git -C "$APPLIO_DIR" pull --ff-only origin "$APPLIO_BRANCH" || \
      log "Warning: git pull --ff-only skipped (local modifications present)."
  else
    log "Warning: git fetch/checkout failed; continuing with existing local checkout."
  fi
}

check_existing_deployment() {
  DEPLOY_REASON=""
  if [[ "$FORCE_REINSTALL" == "1" ]]; then
    DEPLOY_REASON="FORCE_REINSTALL=1 requested"
    return 1
  fi
  if [[ ! -f "$DEPLOY_MARKER" ]]; then
    DEPLOY_REASON="Deployment marker not found ($DEPLOY_MARKER)"
    return 1
  fi
  if [[ ! -f "$APPLIO_DIR/app.py" || ! -x "$VENV_PY" ]]; then
    DEPLOY_REASON="Missing app.py or venv python ($VENV_PY)"
    return 1
  fi
  if ! command -v cloudflared >/dev/null 2>&1 || ! command -v ffmpeg >/dev/null 2>&1 || ! command -v g++ >/dev/null 2>&1; then
    DEPLOY_REASON="Missing cloudflared, ffmpeg, or g++ binary in PATH"
    return 1
  fi

  read_deploy_marker
  if [[ -z "$DEPLOYED_CUDA_TAG" ]]; then
    DEPLOY_REASON="Deployment marker missing CUDA_TAG"
    return 1
  fi
  if [[ "$DEPLOYED_USE_SYSTEM_TORCH" != "$USE_SYSTEM_TORCH" ]]; then
    DEPLOY_REASON="USE_SYSTEM_TORCH changed (${DEPLOYED_USE_SYSTEM_TORCH} -> ${USE_SYSTEM_TORCH})"
    return 1
  fi
  if [[ "$DEPLOYED_TORCH_CUDA_TAG" != "$TORCH_CUDA_TAG" ]]; then
    DEPLOY_REASON="TORCH_CUDA_TAG changed (${DEPLOYED_TORCH_CUDA_TAG} -> ${TORCH_CUDA_TAG})"
    return 1
  fi
  if [[ "$PRE_DOWNLOAD_HIFIGAN" == "1" ]]; then
    if [[ "$DEPLOYED_PRE_DOWNLOAD_HIFIGAN" != "1" || ! -s "$APPLIO_DIR/rvc/models/pretraineds/hifi-gan/f0G48k.pth" ]]; then
      DEPLOY_REASON="HiFi-GAN pretrained model missing or not previously downloaded"
      return 1
    fi
  fi
  if [[ ! -s "$APPLIO_DIR/rvc/models/predictors/rmvpe.pt" || ! -s "$APPLIO_DIR/rvc/models/embedders/contentvec/pytorch_model.bin" ]]; then
    DEPLOY_REASON="Core base models (rmvpe.pt / contentvec) missing"
    return 1
  fi
  if [[ "$PRE_DOWNLOAD_HPA_RMVPE" == "1" && ! -s "$APPLIO_DIR/rvc/models/predictors/hpa-v4.pt" ]]; then
    DEPLOY_REASON="hpa-v4.pt missing"
    return 1
  fi

  local current_req_hash
  current_req_hash="$(compute_req_hash)"
  if [[ "$DEPLOYED_REQ_HASH" != "$current_req_hash" ]]; then
    DEPLOY_REASON="Requirements changed since last deploy"
    FORCE_REINSTALL=1
    return 1
  fi

  if ! run_smoke_test; then
    DEPLOY_REASON="Existing Python/CUDA smoke test failed"
    return 1
  fi

  CUDA_TAG="$DEPLOYED_CUDA_TAG"
  return 0
}

# 1. Safety guard: enforce Gradio Basic Auth when using public Quick Tunnel
AUTH_AUTO_GENERATED=0
if [[ -z "$CF_TUNNEL_TOKEN" && -z "$APPLIO_AUTH" ]]; then
  AUTO_PASS="$(LC_ALL=C head -c 256 /dev/urandom | LC_ALL=C tr -dc 'A-Za-z0-9' | cut -c1-16)"
  APPLIO_AUTH="applio:${AUTO_PASS}"
  AUTH_AUTO_GENERATED=1
  log "No CF_TUNNEL_TOKEN or APPLIO_AUTH set; generated random Gradio password."
fi
export APPLIO_AUTH

REPO_UPDATED=0
if [[ "$AUTO_UPDATE_REPO" == "1" && -d "$APPLIO_DIR/.git" ]]; then
  update_repo_if_exists
  REPO_UPDATED=1
fi

CUDA_TAG=""
if check_existing_deployment; then
  cd "$APPLIO_DIR"
  log "Detected existing healthy deployment (CUDA_TAG=$CUDA_TAG); skipping setup and fast-starting..."
else
  log "Running full deployment check/setup (${DEPLOY_REASON})..."

# 2. Ensure required OS packages are installed
NEED_APT=0
for bin in git curl ffmpeg g++; do
  if ! command -v "$bin" >/dev/null 2>&1; then
    NEED_APT=1
  fi
done
for pkg in ca-certificates libportaudio2 libgl1 libglib2.0-0; do
  if ! dpkg -s "$pkg" >/dev/null 2>&1; then
    NEED_APT=1
  fi
done

if [[ "$NEED_APT" -eq 1 ]]; then
  log "Installing missing OS packages..."
  install_apt_packages() {
    apt-get -o Acquire::Retries=3 update -qq && \
    apt-get -o Acquire::Retries=3 install -y -qq --no-install-recommends \
      git curl ca-certificates ffmpeg g++ libportaudio2 libgl1 libglib2.0-0
  }
  retry_cmd "$MAX_RETRIES" "$RETRY_DELAY" "apt-get install OS packages" install_apt_packages
  rm -rf /var/lib/apt/lists/*
fi

# 3. Ensure uv is installed globally in /usr/local/bin
if ! command -v uv >/dev/null 2>&1; then
  log "Installing uv globally to /usr/local/bin..."
  install_uv() {
    local tmp_script rc=0
    tmp_script="$(mktemp)" || return 1
    if curl -fsSL --connect-timeout 15 --max-time 120 "https://astral.sh/uv/install.sh" -o "$tmp_script"; then
      UV_INSTALL_DIR="/usr/local/bin" UV_UNMANAGED_INSTALL="/usr/local/bin" sh "$tmp_script" || rc=$?
    else
      rc=$?
    fi
    rm -f "$tmp_script"
    return "$rc"
  }
  retry_cmd "$MAX_RETRIES" "$RETRY_DELAY" "install uv" install_uv
  if [[ ! -x /usr/local/bin/uv && -x "$HOME/.local/bin/uv" ]]; then
    ln -sf "$HOME/.local/bin/uv" /usr/local/bin/uv
  fi
fi

# 4. Ensure cloudflared is installed
if ! command -v cloudflared >/dev/null 2>&1; then
  log "Installing cloudflared..."
  install_cloudflared() {
    local tmp_bin="/usr/local/bin/cloudflared.tmp.$$"
    local rc=0
    if curl -fsSL --connect-timeout 15 --max-time 180 \
      "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64" \
      -o "$tmp_bin"; then
      chmod +x "$tmp_bin" && mv -f "$tmp_bin" /usr/local/bin/cloudflared || rc=$?
    else
      rc=$?
    fi
    rm -f "$tmp_bin"
    return "$rc"
  }
  retry_cmd "$MAX_RETRIES" "$RETRY_DELAY" "download cloudflared" install_cloudflared
fi

# 5. Clone or safely update Applio-custom repository
mkdir -p "$(dirname "$APPLIO_DIR")"
if [[ -d "$APPLIO_DIR/.git" ]]; then
  if [[ "$REPO_UPDATED" -eq 0 ]]; then
    update_repo_if_exists
  fi
else
  log "Cloning $APPLIO_REPO ($APPLIO_BRANCH) into $APPLIO_DIR..."
  clone_repo() {
    rm -rf "$APPLIO_DIR" && \
    git clone --depth 1 -b "$APPLIO_BRANCH" "$APPLIO_REPO" "$APPLIO_DIR"
  }
  retry_cmd "$MAX_RETRIES" "$RETRY_DELAY" "git clone $APPLIO_REPO" clone_repo
fi

cd "$APPLIO_DIR"

# 6. Probe container PyTorch & CUDA availability
find_system_python() {
  if [[ -x /opt/conda/bin/python ]]; then
    printf '%s' "/opt/conda/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    command -v python3
  elif command -v python >/dev/null 2>&1; then
    command -v python
  fi
}

probe_system_torch() {
  local py_bin="$1"
  "$py_bin" -c "
import importlib.metadata as m, sys, torch
assert sys.version_info >= (3, 10)
assert torch.cuda.is_available() and torch.version.cuda
_ = torch.zeros(1, device='cuda')
t_ver = m.version('torch')
ta_ver = ''
try:
    import torchaudio
    ta_ver = m.version('torchaudio')
except Exception:
    pass
tv_ver = ''
try:
    tv_ver = m.version('torchvision')
except Exception:
    pass
py_mm = f'{sys.version_info.major}.{sys.version_info.minor}'
print(f'{t_ver}|{torch.version.cuda}|{ta_ver}|{tv_ver}|{py_mm}')
" 2>/dev/null || true
}

build_filtered_requirements() {
  local out_file="$1"
  {
    if [[ -f requirements-engine.txt ]]; then
      cat requirements-engine.txt
      printf '\n'
    fi
    cat requirements.txt
  } | grep -Ev '^[[:space:]]*(-r[[:space:]]+requirements-engine\.txt|torch==|torchaudio==|torchvision==|#|$)' > "$out_file"
}

relax_numpy_pin() {
  local req_file="$1"
  sed -i -E 's/^numpy==.*/numpy>=1.26.4,<2.3/' "$req_file"
}

relax_exact_pins() {
  local req_file="$1"
  relax_numpy_pin "$req_file"
  sed -i -E 's/^([A-Za-z0-9_.-]+)==[^;[:space:]]+/\1/' "$req_file"
}

detect_cuda_tag() {
  if [[ "$TORCH_CUDA_TAG" != "auto" ]]; then
    printf '%s' "$TORCH_CUDA_TAG"
    return
  fi

  local cuda_ver=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    cuda_ver="$(nvidia-smi | sed -n 's/.*CUDA Version:[[:space:]]*\([0-9]\+\.[0-9]\+\).*/\1/p' | head -n 1 || true)"
  fi

  if [[ -z "$cuda_ver" ]]; then
    log "Warning: Could not detect CUDA version from nvidia-smi; defaulting to cu121."
    printf 'cu121'
    return
  fi

  local major="${cuda_ver%%.*}"
  local minor="${cuda_ver#*.}"
  minor="${minor%%.*}"

  if (( major > 12 || (major == 12 && minor >= 8) )); then
    printf 'cu128'
  elif (( major == 12 && minor >= 6 )); then
    printf 'cu126'
  else
    printf 'cu121'
  fi
}

USING_SYSTEM_TORCH=0
SYS_PY=""
SYS_PROBE=""
SYS_TORCH_VER=""
SYS_CUDA_VER=""
SYS_TORCHAUDIO_VER=""
SYS_TORCHVISION_VER=""
SYS_PY_MM=""
SYS_CUDA_TAG=""

if [[ "$USE_SYSTEM_TORCH" != "0" && "$TORCH_CUDA_TAG" == "auto" ]]; then
  SYS_PY="$(find_system_python || true)"
  if [[ -n "$SYS_PY" ]]; then
    SYS_PROBE="$(probe_system_torch "$SYS_PY")"
  fi
  if [[ -n "$SYS_PROBE" ]]; then
    IFS='|' read -r SYS_TORCH_VER SYS_CUDA_VER SYS_TORCHAUDIO_VER SYS_TORCHVISION_VER SYS_PY_MM <<< "$SYS_PROBE"
    SYS_CUDA_TAG="cu${SYS_CUDA_VER//./}"
    USING_SYSTEM_TORCH=1
  elif [[ "$USE_SYSTEM_TORCH" == "1" ]]; then
    log "Warning: USE_SYSTEM_TORCH=1 requested, but container PyTorch/CUDA check failed; falling back to standalone venv."
  fi
fi

# 7. Setup venv & install Python dependencies
if [[ "$USING_SYSTEM_TORCH" -eq 1 ]]; then
  CUDA_TAG="system-${SYS_CUDA_TAG}"
  MARKER_FILE="$APPLIO_DIR/.venv/.installed_${CUDA_TAG}"
  log "Reusing container PyTorch: python=${SYS_PY_MM} (${SYS_PY}), torch==${SYS_TORCH_VER}, cuda=${SYS_CUDA_TAG}"

  if [[ ! -x "$VENV_PY" || ! -f "$APPLIO_DIR/.venv/pyvenv.cfg" ]] || \
     ! grep -q 'include-system-site-packages = true' "$APPLIO_DIR/.venv/pyvenv.cfg"; then
    log "Creating venv inheriting container PyTorch ($SYS_PY, torch==$SYS_TORCH_VER, $SYS_CUDA_TAG)..."
    rm -rf "$APPLIO_DIR/.venv"
    uv venv .venv --python "$SYS_PY" --system-site-packages
  fi

  if [[ -f "$MARKER_FILE" ]] && ! "$VENV_PY" -c "$SMOKE_IMPORTS" >/dev/null 2>&1; then
    log "Core packages missing or broken in existing venv; forcing reinstall..."
    FORCE_REINSTALL=1
  fi

  if [[ "$FORCE_REINSTALL" == "1" || ! -f "$MARKER_FILE" ]]; then
    log "Installing remaining Python dependencies for $CUDA_TAG..."
    if [[ -z "$SYS_TORCHAUDIO_VER" ]]; then
      TORCH_BASE_VER="${SYS_TORCH_VER%%+*}"
      log "Container lacks torchaudio; installing torchaudio==${TORCH_BASE_VER} (--no-deps) from ${SYS_CUDA_TAG}..."
      retry_cmd "$MAX_RETRIES" "$RETRY_DELAY" "install torchaudio==${TORCH_BASE_VER}" \
        uv pip install "torchaudio==${TORCH_BASE_VER}" \
          --no-deps \
          --index-url "https://download.pytorch.org/whl/${SYS_CUDA_TAG}" \
          --python "$VENV_PY"
      SYS_TORCHAUDIO_VER="$("$VENV_PY" -c "import importlib.metadata as m; print(m.version('torchaudio'))")"
    fi

    TMP_DIR="$(mktemp -d)"
    CONSTRAINTS_FILE="$TMP_DIR/constraints.txt"
    FILTERED_REQ="$TMP_DIR/requirements-system.txt"

    {
      printf 'torch==%s\n' "$SYS_TORCH_VER"
      if [[ -n "$SYS_TORCHAUDIO_VER" ]]; then
        printf 'torchaudio==%s\n' "$SYS_TORCHAUDIO_VER"
      fi
      if [[ -n "$SYS_TORCHVISION_VER" ]]; then
        printf 'torchvision==%s\n' "$SYS_TORCHVISION_VER"
      fi
    } > "$CONSTRAINTS_FILE"

    build_filtered_requirements "$FILTERED_REQ"

    if [[ "$SYS_PY_MM" == "3.10" || "$SYS_PY_MM" == "3.11" ]]; then
      relax_numpy_pin "$FILTERED_REQ"
    fi

    if ! retry_cmd "$STRICT_PIP_RETRIES" "$RETRY_DELAY" "uv pip install (system torch strict pins)" \
      uv pip install -r "$FILTERED_REQ" -c "$CONSTRAINTS_FILE" \
        --extra-index-url "https://download.pytorch.org/whl/${SYS_CUDA_TAG}" \
        --index-strategy unsafe-best-match \
        --python "$VENV_PY"; then
      log "Strict pins conflicted with container environment; relaxing exact pins and retrying..."
      relax_exact_pins "$FILTERED_REQ"
      retry_cmd "$MAX_RETRIES" "$RETRY_DELAY" "uv pip install (system torch relaxed pins)" \
        uv pip install -r "$FILTERED_REQ" -c "$CONSTRAINTS_FILE" \
          --extra-index-url "https://download.pytorch.org/whl/${SYS_CUDA_TAG}" \
          --index-strategy unsafe-best-match \
          --python "$VENV_PY"
    fi

    rm -rf "$TMP_DIR"
    rm -f "$APPLIO_DIR/.venv/.installed_"*
    touch "$MARKER_FILE"
  else
    log "Dependencies verified for $CUDA_TAG (skipping install; set FORCE_REINSTALL=1 to reinstall)."
  fi
else
  CUDA_TAG="$(detect_cuda_tag)"
  MARKER_FILE="$APPLIO_DIR/.venv/.installed_${CUDA_TAG}"
  log "Selected standalone PyTorch CUDA wheel tag: $CUDA_TAG"

  if [[ ! -x "$VENV_PY" ]] || \
     { [[ -f "$APPLIO_DIR/.venv/pyvenv.cfg" ]] && grep -q 'include-system-site-packages = true' "$APPLIO_DIR/.venv/pyvenv.cfg"; }; then
    log "Creating standalone Python 3.12 virtual environment..."
    create_standalone_venv() {
      rm -rf "$APPLIO_DIR/.venv" && \
      uv venv .venv --python 3.12 --seed
    }
    retry_cmd "$MAX_RETRIES" "$RETRY_DELAY" "create standalone Python 3.12 venv" create_standalone_venv
  fi

  if [[ -f "$MARKER_FILE" ]] && ! "$VENV_PY" -c "$SMOKE_IMPORTS" >/dev/null 2>&1; then
    log "Core packages missing or broken in existing venv; forcing reinstall..."
    FORCE_REINSTALL=1
  fi

  if [[ "$FORCE_REINSTALL" == "1" || ! -f "$MARKER_FILE" ]]; then
    log "Installing Python dependencies for $CUDA_TAG..."
    if [[ "$CUDA_TAG" == "cu128" || "$CUDA_TAG" == "cu126" ]]; then
      retry_cmd "$MAX_RETRIES" "$RETRY_DELAY" "uv pip install ($CUDA_TAG)" \
        uv pip install -r requirements.txt \
          --extra-index-url "https://download.pytorch.org/whl/${CUDA_TAG}" \
          --index-strategy unsafe-best-match \
          --python "$VENV_PY"
    else
      # cu121 path (compatible with Max CUDA 12.2 / 30-series hosts)
      retry_cmd "$MAX_RETRIES" "$RETRY_DELAY" "uv pip install torch/torchaudio (cu121)" \
        uv pip install \
          "torch==2.5.1" "torchaudio==2.5.1" \
          --index-url "https://download.pytorch.org/whl/cu121" \
          --python "$VENV_PY"

      TMP_DIR="$(mktemp -d)"
      CONSTRAINTS_FILE="$TMP_DIR/constraints.txt"
      FILTERED_REQ="$TMP_DIR/requirements-cu121.txt"

      printf 'torch==2.5.1\ntorchaudio==2.5.1\n' > "$CONSTRAINTS_FILE"

      # Let uv handle PEP 508 markers (; sys_platform != "win32") natively
      build_filtered_requirements "$FILTERED_REQ"

      if ! retry_cmd "$STRICT_PIP_RETRIES" "$RETRY_DELAY" "uv pip install (cu121 strict pins)" \
        uv pip install -r "$FILTERED_REQ" -c "$CONSTRAINTS_FILE" \
          --extra-index-url "https://download.pytorch.org/whl/cu121" \
          --index-strategy unsafe-best-match \
          --python "$VENV_PY"; then
        log "Strict pins conflicted with torch==2.5.1; relaxing exact pins and retrying..."
        relax_exact_pins "$FILTERED_REQ"
        retry_cmd "$MAX_RETRIES" "$RETRY_DELAY" "uv pip install (cu121 relaxed pins)" \
          uv pip install -r "$FILTERED_REQ" -c "$CONSTRAINTS_FILE" \
            --extra-index-url "https://download.pytorch.org/whl/cu121" \
            --index-strategy unsafe-best-match \
            --python "$VENV_PY"
      fi

      rm -rf "$TMP_DIR"
    fi
    rm -f "$APPLIO_DIR/.venv/.installed_"*
    touch "$MARKER_FILE"
  else
    log "Dependencies verified for $CUDA_TAG (skipping install; set FORCE_REINSTALL=1 to reinstall)."
  fi
fi

# 9. Pre-launch Python & CUDA smoke test
log "Running pre-launch Python & CUDA smoke test..."
run_smoke_test

# 10. Download Applio base models & prerequisites
PREREQ_ARGS=("--models")
if [[ "$PRE_DOWNLOAD_HIFIGAN" == "1" ]]; then
  PREREQ_ARGS+=("--pretraineds-hifigan")
fi
log "Running Applio prerequisites (${PREREQ_ARGS[*]})..."
retry_cmd "$MAX_RETRIES" "$RETRY_DELAY" "download Applio prerequisites" \
  "$VENV_PY" core.py prerequisites "${PREREQ_ARGS[@]}"

if [[ "$PRE_DOWNLOAD_HPA_RMVPE" == "1" ]]; then
  HPA_PATH="$APPLIO_DIR/rvc/models/predictors/hpa-v4.pt"
  if [[ ! -s "$HPA_PATH" ]]; then
    log "Pre-downloading HPA-RMVPE v4 (hpa-v4.pt)..."
    download_hpa_rmvpe() {
      local target_path="$1"
      mkdir -p "$(dirname "$target_path")" && \
      "$VENV_PY" -c "from rvc.lib.predictors.f0 import ensure_hpa_rmvpe_model; ensure_hpa_rmvpe_model('hpa-v4.pt')" && \
      [[ -s "$target_path" ]]
    }
    retry_cmd "$MAX_RETRIES" "$RETRY_DELAY" "download HPA-RMVPE v4 (hpa-v4.pt)" \
      download_hpa_rmvpe "$HPA_PATH"
  else
    log "hpa-v4.pt already present, skipping download."
  fi
fi

write_deploy_marker
log "Deployment state saved to $DEPLOY_MARKER."
fi

# 11. Restart Applio WebUI and Cloudflare Tunnel safely (self-kill protected)
log "Stopping any previous Applio / cloudflared processes..."
stop_pid_file "$APPLIO_PID_FILE"
stop_pid_file "$CF_PID_FILE"
pkill -f 'app\.[p]y --server-name' >/dev/null 2>&1 || true
pkill -f '[c]loudflared tunnel' >/dev/null 2>&1 || true
sleep 1

READY=0
HTTP_CODE=""
APPLIO_PID=""
for (( start_attempt=1; start_attempt<=START_RETRIES; start_attempt++ )); do
  log "Starting Applio WebUI on ${APPLIO_SERVER_NAME}:${APPLIO_PORT} (attempt ${start_attempt}/${START_RETRIES})..."
  : > "$APPLIO_LOG"
  nohup "$VENV_PY" app.py --server-name "$APPLIO_SERVER_NAME" --port "$APPLIO_PORT" > "$APPLIO_LOG" 2>&1 &
  APPLIO_PID=$!
  echo "$APPLIO_PID" > "$APPLIO_PID_FILE"

  # Wait up to 90s for HTTP readiness (Gradio may return 200, 302, or 401 when auth is enabled)
  READY=0
  EXITED_EARLY=0
  for _ in $(seq 1 45); do
    if ! kill -0 "$APPLIO_PID" >/dev/null 2>&1; then
      EXITED_EARLY=1
      break
    fi
    HTTP_CODE="$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:${APPLIO_PORT}/" || true)"
    if [[ "$HTTP_CODE" == "200" || "$HTTP_CODE" == "302" || "$HTTP_CODE" == "401" ]]; then
      READY=1
      break
    fi
    sleep 2
  done

  if [[ "$EXITED_EARLY" -eq 1 ]]; then
    log "Tail of $APPLIO_LOG:"
    tail -n 30 "$APPLIO_LOG" || true
    rm -f "$APPLIO_PID_FILE"
    if (( start_attempt < START_RETRIES )); then
      log "Warning: Applio process exited early; retrying startup in ${RETRY_DELAY}s..."
      sleep "$RETRY_DELAY"
      continue
    fi
    log "ERROR: Applio process exited early after ${START_RETRIES} startup attempts."
    exit 1
  fi
  break
done
if [[ "$READY" -eq 1 ]]; then
  log "Applio WebUI is responding on port ${APPLIO_PORT} (HTTP ${HTTP_CODE})."
else
  log "Warning: Applio WebUI still initializing after 90s; check $APPLIO_LOG."
fi

TUNNEL_MODE=""
ACCESS_URL=""
if [[ -n "$CF_TUNNEL_TOKEN" ]]; then
  TUNNEL_MODE="Cloudflare Named Tunnel (CF_TUNNEL_TOKEN)"
  CF_STARTED=0
  for (( cf_attempt=1; cf_attempt<=MAX_RETRIES; cf_attempt++ )); do
    stop_pid_file "$CF_PID_FILE"
    log "Starting Cloudflare Named Tunnel (attempt ${cf_attempt}/${MAX_RETRIES})..."
    : > "$CF_LOG"
    nohup cloudflared tunnel --no-autoupdate run --token "$CF_TUNNEL_TOKEN" > "$CF_LOG" 2>&1 &
    CF_PID=$!
    echo "$CF_PID" > "$CF_PID_FILE"
    sleep 3
    if kill -0 "$CF_PID" >/dev/null 2>&1; then
      CF_STARTED=1
      break
    fi
    log "Warning: Cloudflare Named Tunnel exited early (attempt ${cf_attempt}/${MAX_RETRIES}). Tail of $CF_LOG:"
    tail -n 20 "$CF_LOG" || true
    rm -f "$CF_PID_FILE"
    if (( cf_attempt < MAX_RETRIES )); then
      cf_sleep=$(( RETRY_DELAY * cf_attempt ))
      if (( cf_sleep > 30 )); then
        cf_sleep=30
      fi
      log "Retrying Cloudflare Named Tunnel in ${cf_sleep}s..."
      sleep "$cf_sleep"
    fi
  done
  if [[ "$CF_STARTED" -eq 0 ]]; then
    log "Warning: Cloudflare Named Tunnel failed to stay running after ${MAX_RETRIES} attempts; check $CF_LOG."
  fi
  ACCESS_URL="Configured custom domain in Cloudflare Zero Trust Tunnel"
else
  TUNNEL_MODE="Cloudflare Quick Tunnel (trycloudflare.com)"
  for (( cf_attempt=1; cf_attempt<=MAX_RETRIES; cf_attempt++ )); do
    stop_pid_file "$CF_PID_FILE"
    log "Starting Cloudflare Quick Tunnel -> http://127.0.0.1:${APPLIO_PORT} (attempt ${cf_attempt}/${MAX_RETRIES})..."
    : > "$CF_LOG"
    nohup cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:${APPLIO_PORT}" > "$CF_LOG" 2>&1 &
    CF_PID=$!
    echo "$CF_PID" > "$CF_PID_FILE"
    for _ in $(seq 1 15); do
      ACCESS_URL="$(grep -Eo 'https://[a-zA-Z0-9.-]+\.trycloudflare\.com' "$CF_LOG" | head -n 1 || true)"
      if [[ -n "$ACCESS_URL" ]]; then
        break
      fi
      if ! kill -0 "$CF_PID" >/dev/null 2>&1; then
        log "Warning: cloudflared Quick Tunnel exited early (attempt ${cf_attempt}/${MAX_RETRIES})."
        break
      fi
      sleep 2
    done
    if [[ -n "$ACCESS_URL" ]]; then
      break
    fi
    if (( cf_attempt < MAX_RETRIES )); then
      cf_sleep=$(( RETRY_DELAY * cf_attempt ))
      if (( cf_sleep > 30 )); then
        cf_sleep=30
      fi
      log "Warning: Quick Tunnel URL not obtained (attempt ${cf_attempt}/${MAX_RETRIES}); retrying in ${cf_sleep}s..."
      stop_pid_file "$CF_PID_FILE"
      sleep "$cf_sleep"
    fi
  done
  if [[ -z "$ACCESS_URL" ]]; then
    ACCESS_URL="(Pending - inspect $CF_LOG)"
  fi
fi

# 12. Write and display access summary
{
  echo "============================================================"
  echo " Applio-custom Web Panel Ready"
  echo "============================================================"
  echo " Tunnel Mode : $TUNNEL_MODE"
  echo " Access URL  : $ACCESS_URL"
  if [[ "$ACCESS_URL" == https://* ]]; then
    echo " TensorBoard : ${ACCESS_URL}/tensorboard"
  else
    echo " TensorBoard : <Your-Tunnel-Domain>/tensorboard"
  fi
  if [[ -n "$APPLIO_AUTH" ]]; then
    if [[ "$AUTH_AUTO_GENERATED" -eq 1 ]]; then
      echo " Auth Login  : $APPLIO_AUTH  (auto-generated; change via APPLIO_AUTH)"
    else
      echo " Auth Login  : $APPLIO_AUTH"
    fi
  else
    echo " Auth Login  : Disabled (protected by Cloudflare Zero Trust)"
  fi
  echo " CUDA Wheel  : $CUDA_TAG"
  echo " Applio Log  : $APPLIO_LOG"
  echo " Tunnel Log  : $CF_LOG"
  echo "============================================================"
} > "$ACCESS_INFO_FILE"

cat "$ACCESS_INFO_FILE"
