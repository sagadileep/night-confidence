#!/bin/bash
# teaching inside Linux (WSL). Everything it says is also written to teach/log.txt
set -o pipefail
export PATH=$PATH:/usr/lib/wsl/lib
E=${NC_ENV:-/root/nc_env}; mkdir -p teach
main() {
  echo "--- $(date) $(. /etc/os-release; echo $PRETTY_NAME) $(python3 -V) memory $(free -g | awk '/Mem/{print $2}') GB"
  nvidia-smi -L || { echo "STOP: Linux does not see the NVIDIA card."; return 1; }
  if [ ! -f "$E/ok" ]; then
    echo "Installing the teaching tools, about 3 GB, only the first time ..."
    export DEBIAN_FRONTEND=noninteractive
    # new Ubuntu keeps /tmp in memory, too small for these files: use the disk instead
    export TMPDIR=/root/nc_tmp; mkdir -p "$TMPDIR"; df -h /tmp "$TMPDIR" | cat
    apt-get update -qq && apt-get install -y -qq python3-venv libgl1 >/dev/null || return 1
    apt-get install -y -qq libglib2.0-0t64 >/dev/null 2>&1 || apt-get install -y -qq libglib2.0-0 >/dev/null || return 1
    python3 -m venv "$E" && "$E/bin/pip" install --disable-pip-version-check --progress-bar off torch==2.9.1 torchvision==0.24.1 ultralytics==8.4.256 || return 1
    touch "$E/ok"
  fi
  PYTHONUNBUFFERED=1 "$E/bin/python" teacher/teach.py fog_night found test teacher/start.pt teach
}
main 2>&1 | tee -a teach/log.txt
