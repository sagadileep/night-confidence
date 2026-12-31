#!/bin/bash
# The larger-input exam on the 8 night rides. Waits until the far-people run is finished, then starts by itself
FAR="$(pwd)/results"; export NC_HOME=/root/nightconf HERE="$(pwd)" RES="$(pwd)/results/big" PYTHONNOUSERSITE=1 TMPDIR=/root/nightconf/tmp MPLBACKEND=Agg YOLO_VERBOSE=False YOLO_OFFLINE=True; B=${B:-$NC_HOME}; P="${PY:-$B/env/bin/python}"; mkdir -p "$RES/rides" "$TMPDIR"
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH; L="$RES/log.txt"
say(){ echo "$(date +%H:%M) $*" | tee -a "$L"; }
exec 9>"$TMPDIR/big.lock"; flock -n 9 || { echo "It is already open in another window."; exit 1; }
for f in teach_far.py big_rides.py ../night_run/results/private/all2.pt ../night_run/results/private/med1.pt ../big_run/start.pt ../lynred/LYNRED_range_estimation_V2.zip; do [ -f "$f" ] || { say "STOPPED, missing: $f. Write \"stopped\" to Claude."; exit 1; }; done
[ -f "$FAR/far.done" ] || say "waiting for the far-people run. When it is finished, this one starts by itself. Leave both windows open."
while [ ! -f "$FAR/far.done" ]; do sleep ${NAP:-30}; done
sleep ${NAP:-30}; C="$B/code14"; mkdir -p "$C"; cp teach_far.py big_rides.py "$C/"
for n in old all2 med1 far1 fars; do ok=0
  for i in 1 2 3; do say "$n looks at the 8 night rides, about 5 minutes"; if timeout -k 30 2400 "$P" -u "$C/big_rides.py" $n 2>&1 | tee -a "$L"; [ ${PIPESTATUS[0]} = 0 ]; then ok=1; break; fi; say "$n did not get through, again ($i)"; sleep ${NAP:-20}; done
  [ $ok = 1 ] || { say "STOPPED at $n. Write \"stopped\" to Claude."; exit 1; }
done
echo ok > "$RES/big.done"; say 'FINISHED. Write "check" to Claude.'
