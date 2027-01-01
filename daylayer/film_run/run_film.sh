#!/bin/bash
# The night films. Waits while Iron Rein or another of our runs is at work, then starts by itself
export HERE="$(pwd)" RES="$(pwd)/results" PYTHONNOUSERSITE=1 MPLBACKEND=Agg YOLO_VERBOSE=False YOLO_OFFLINE=True PYTHONWARNINGS=ignore; B=${B:-/root/nightconf}; export TMPDIR=$B/tmp; P="${PY:-$B/env/bin/python}"; mkdir -p "$RES" "$TMPDIR" "$B/code15"
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH; L="$RES/log.txt"; say(){ echo "$(date +%H:%M) $*" | tee -a "$L"; }
exec 9>"$TMPDIR/film.lock"; flock -n 9 || { echo "It is already open in another window."; exit 1; }
for f in film_look.py ../night_run/results/private/all2.pt ../night_run/results/private/med1.pt ../big_run/start.pt ../lynred/LYNRED_stereovision_V2.zip; do [ -f "$f" ] || { say "STOPPED, missing: $f. Write \"stopped\" to Claude."; exit 1; }; done
[ -x "$P" ] || { say "STOPPED, the tools are missing. Write \"stopped\" to Claude."; exit 1; }
busy(){ for p in /proc/[0-9]*/cmdline; do c=$(tr '\0' ' ' < "$p" 2>/dev/null); case "$c" in ${IRP:-/root/ironrein/}*|"bash night.sh"*|*nightconf/code1[34]/*) return 0;; esac; done; return 1; }
w=0; while busy; do [ $((w%30)) = 0 ] && say "waiting for Iron Rein. When it is finished, this one starts by itself. Leave both windows open."; w=$((w+1)); sleep ${NAP:-60}; if ! busy; then sleep ${NAP2:-180}; fi; done
[ $w -gt 0 ] && say "Iron Rein is finished, now it is my turn."
cp film_look.py "$B/code15/"
for n in old all2 med1; do ok=0
  for i in 1 2 3 4; do say "$n looks at the three night films"; timeout -k 30 ${MAX:-3600} "$P" -u "$B/code15/film_look.py" $n 2>&1 | tee -a "$L"; if [ ${PIPESTATUS[0]} = 0 ]; then ok=1; break; fi; say "$n did not get through, again ($i)"; sleep ${NAP:-20}; done
  [ $ok = 1 ] || { say "STOPPED at $n. Write \"stopped\" to Claude."; exit 1; }
done
echo ok > "$RES/film.done"; say 'FINISHED. Write "check" to Claude.'
