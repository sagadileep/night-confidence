#!/bin/bash
# The normal camera on the night pictures. Waits while Iron Rein or another of our runs is at work, then starts by itself
export HERE="$(pwd)" RES="$(pwd)/results" PYTHONNOUSERSITE=1 MPLBACKEND=Agg YOLO_VERBOSE=False YOLO_OFFLINE=True PYTHONWARNINGS=ignore; B=${B:-/root/nightconf}; export NC_HOME=$B TMPDIR=$B/tmp; P="${PY:-$B/env/bin/python}"; mkdir -p "$RES" "$TMPDIR" "$B/code16"
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH; L="$RES/log.txt"; say(){ echo "$(date +%H:%M) $*" | tee -a "$L"; }
exec 9>"$TMPDIR/camera.lock"; flock -n 9 || { echo "It is already open in another window."; exit 1; }
for f in camera_look.py ../daynight_results/daynight_results/yolov8s_daynight.pt ../lynred/LYNRED_multimodal_detection_V2.zip; do [ -f "$f" ] || { say "STOPPED, missing: $f. Write \"stopped\" to Claude."; exit 1; }; done
[ -x "$P" ] || { say "STOPPED, the tools are missing. Write \"stopped\" to Claude."; exit 1; }
busy(){ for p in /proc/[0-9]*/cmdline; do c=$(tr '\0' ' ' < "$p" 2>/dev/null); case "$c" in ${IRP:-/root/ironrein/}*|"bash night.sh"*|*nightconf/code1[345]/*) return 0;; esac; done; return 1; }
mkdir -p "$B/camera"; for m in yolo11l:53 yolo11x:114; do n=${m%%:*}; g="$B/camera/$n.pt"
  for i in 1 2 3; do [ -f "$g" ] && break; say "loading the public detector $n, about ${m##*:} MB"; "$P" -c "import sys,shutil,urllib.request as u; shutil.copyfileobj(u.urlopen(sys.argv[1],timeout=60),open(sys.argv[2],'wb'))" "https://github.com/ultralytics/assets/releases/download/v8.3.0/$n.pt" "$g.part" && [ $(stat -c%s "$g.part") -gt 30000000 ] && mv "$g.part" "$g"; done
  [ -f "$g" ] || { say "STOPPED, $n could not be loaded. Write \"stopped\" to Claude."; exit 1; }; done
w=0; while busy; do [ $((w%30)) = 0 ] && say "waiting for Iron Rein. When it is finished, this one starts by itself. Leave both windows open."; w=$((w+1)); sleep ${NAP:-60}; if ! busy; then sleep ${NAP2:-180}; fi; done
[ $w -gt 0 ] && say "Iron Rein is finished, now it is my turn."
cp camera_look.py "$B/code16/"
for n in l x night; do ok=0
  for i in 1 2 3 4; do say "$n looks at the night pictures"; timeout -k 30 ${MAX:-3600} "$P" -u "$B/code16/camera_look.py" $n 2>&1 | tee -a "$L"; if [ ${PIPESTATUS[0]} = 0 ]; then ok=1; break; fi; say "$n did not get through, again ($i)"; sleep ${NAP:-20}; done
  [ $ok = 1 ] || { say "STOPPED at $n. Write \"stopped\" to Claude."; exit 1; }
done
echo ok > "$RES/camera.done"; say 'FINISHED. Write "check" to Claude.'
