#!/bin/bash
# Night Confidence, the far-people run on the laptop, inside Linux for Windows (WSL). Everything it installs and loads goes into /root/nightconf
HERE="$(pwd)"; export NC_HOME=/root/nightconf HERE RES="$HERE/results" PYTHONNOUSERSITE=1 TMPDIR=/root/nightconf/tmp MPLBACKEND=Agg; B=$NC_HOME; P="$B/env/bin/python"; mkdir -p "$TMPDIR" "$RES"
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
if ! /usr/lib/wsl/lib/nvidia-smi -L; then echo "The graphics card is not visible here." | tee "$RES/log.txt"; echo 'Write "stopped" to Claude.'; exit 1; fi
install() {
  echo "First start: loading the tools (about 3 GB). This happens only once."
  if [ -x /root/ironrein/micromamba ]; then cp /root/ironrein/micromamba "$B/micromamba"; else
    python3 -c 'import sys,urllib.request as u; u.urlretrieve("https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64",sys.argv[1])' "$B/micromamba" || return 1; chmod +x "$B/micromamba"; fi
  "$B/micromamba" create -y -q -r "$B/root" -p "$B/env" --override-channels -c conda-forge python=3.13 pip || return 1
  I="$P -m pip install --disable-pip-version-check --root-user-action ignore"
  $I torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu126 || return 1
  $I -q numpy opencv-python-headless ultralytics onnx || return 1
  $I -q --force-reinstall --no-deps opencv-python-headless || return 1
  "$P" -c "import torch,torchvision,cv2,ultralytics; print('Tools ready:',torch.__version__,'graphics card:',torch.cuda.is_available())" || return 1
  touch "$B/ready_v1"
}
if [ ! -f "$B/ready_v1" ]; then install 2>&1 | tee "$RES/install_log.txt"; [ -f "$B/ready_v1" ] || { echo; echo 'The installation did not work. Write "stopped" to Claude, the reason is saved.'; exit 1; }; fi
export CAR="$HERE/../next_car"
if pgrep -f 'nightconf/code13/' >/dev/null; then L="$B/people11/log.txt"; { echo; echo "$(date +%H:%M) an earlier start is still there. What it was doing:"; ps -eo pid,stat,etimes,rss,wchan:24,args --sort=-rss | head -9 | cut -c1-150; free -m; timeout 20 /usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv || echo "the graphics card gives no answer"; dmesg | tail -12 | cut -c1-150; } 2>&1 | tee -a "$L"; fi
pkill -9 -f 'nightconf/code13/' 2>/dev/null; sleep 1      # an earlier, frozen start must not be in the way
mkdir -p "$B/code13"; cp "$HERE"/teach_far.py "$HERE"/far_run.py "$B/code13/"; cd "$B/code13" && exec "$P" -u "$B/code13/far_run.py"
