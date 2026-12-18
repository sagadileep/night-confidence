#!/bin/bash
# End-to-end test of ghrun.py with a local bare repo as "GitHub". Run: bash carla_sim/tests/test_ghrun.sh
set -e
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=push.negotiate GIT_CONFIG_VALUE_0=false   # quiet local-transport warning
SRC=$(cd "$(dirname "$0")/.." && pwd)
T=$(mktemp -d); cd $T
export GIT_AUTHOR_NAME=sagadileep GIT_AUTHOR_EMAIL=sagadileep@users.noreply.github.com GIT_COMMITTER_NAME=sagadileep GIT_COMMITTER_EMAIL=sagadileep@users.noreply.github.com
git init -q --bare -b main origin.git
git clone -q origin.git seed 2>/dev/null; mkdir -p seed/carla_sim; cp $SRC/ghrun.py seed/carla_sim/
(cd seed && git add . && git commit -qm init && git push -q origin main)

JOB='
import os, sys, json
REPO = os.environ.get("REPO", "."); sys.path.insert(0, os.path.join(REPO, "carla_sim")); import ghrun
gh = ghrun.Run("runT", repo_dir=REPO)
gh.auth("dummy-token")                       # file:// remote: no header needed, push check still runs
state = gh.start()
if state == "finished": sys.exit(0)
kill_after = int(os.environ.get("KILL_AFTER", "99"))
n = 0
for j in range(6):
    d = os.path.join(gh.dir, f"job{j}")
    if os.path.exists(os.path.join(d, "results.json")):
        print("  skip job", j, "(already in save point)"); continue
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "frames.csv.gz"), "wb").write(os.urandom(200_000))     # per-frame log (kept)
    open(os.path.join(d, "scratch.bin"), "wb").write(os.urandom(500_000))       # checkpoint-only file
    json.dump({"job": j}, open(os.path.join(d, "results.json"), "w"))
    gh.save(f"after job{j}"); n += 1
    if n >= kill_after: print("  KILLED (machine gone)"); os._exit(1)
json.dump({"jobs": 6}, open(os.path.join(gh.dir, "summary.json"), "w"))
gh.finish(["summary.json"] + [f"job{j}/{f}" for j in range(6) for f in ("results.json", "frames.csv.gz")])
'
echo "=== machine A: 3 jobs, then killed"
git clone -q origin.git A; (cd A && KILL_AFTER=3 python3 -c "$JOB") || true
echo "=== GitHub after A: commits on ckpt/runT = $(git --git-dir=origin.git rev-list --count ckpt/runT)  (after 3 saves)"

echo "=== machine B: fresh clone, run from a subfolder"
git clone -q origin.git B; (cd B/carla_sim && REPO=.. python3 -c "$JOB")
echo "=== GitHub after B"
echo "branches: $(git --git-dir=origin.git for-each-ref --format='%(refname:short)' refs/heads | tr '\n' ' ')"
echo "files on main: $(git --git-dir=origin.git ls-tree -r --name-only main carla_sim/results | wc -l)"
echo "scratch.bin ever in main history: $(git --git-dir=origin.git log main --all-match --name-only --format= | grep -c scratch.bin || true)"
echo "authors on main: $(git --git-dir=origin.git log main --format='%an <%ae>' | sort -u | tr '\n' ' ')"

echo "=== machine C: same run again -> must skip"
git clone -q origin.git C; (cd C && python3 -c "$JOB")

echo "=== broken save point must STOP loudly"
git clone -q origin.git D; cd D
mkdir -p carla_sim/results/runX; echo '{"run":"runX","saved":"x","files":{"job0/results.json":"abc"}}' > carla_sim/results/runX/ckpt_manifest.json
BLOB=$(git hash-object -w carla_sim/results/runX/ckpt_manifest.json)
T1=$(printf "100644 blob $BLOB\tckpt_manifest.json\n" | git mktree); T2=$(printf "040000 tree $T1\trunX\n" | git mktree)
T3=$(printf "040000 tree $T2\tresults\n" | git mktree); T4=$(printf "040000 tree $T3\tcarla_sim\n" | git mktree)
git push -q origin $(git commit-tree $T4 -m broken):refs/heads/ckpt/runX; rm -rf carla_sim/results/runX
python3 -c "
import sys; sys.path.insert(0,'carla_sim'); import ghrun
try: ghrun.Run('runX', repo_dir='.').start(); print('NO STOP - BAD')
except ghrun.Stop as e: print('stopped:', e)"
rm -rf $T

echo "=== token checks (GitHub answers simulated: this workspace's proxy logs in to github.com by itself)"
python3 - "$SRC" <<'PY'
import sys, io, json, urllib.request, urllib.error
sys.path.insert(0, sys.argv[1]); import ghrun
r = ghrun.Run.__new__(ghrun.Run)
def answer(code=None, push=None):
    def fake(req, timeout=0):
        assert req.full_url == 'https://api.github.com/repos/sagadileep/night-confidence'
        if code: raise urllib.error.HTTPError(req.full_url, code, 'x', {}, io.BytesIO(b''))
        return io.BytesIO(json.dumps({'permissions': {'push': push}}).encode())
    urllib.request.urlopen = fake
for name, kw in [('rejected token', dict(code=401)), ('read-only token', dict(push=False)), ('good token', dict(push=True))]:
    answer(**kw)
    try: r._api_check('ghp_x', 'https://github.com/sagadileep/night-confidence.git'); print(f'{name}: accepted')
    except ghrun.Stop as e: print(f'{name}: {e}')
PY
T=$(mktemp -d); cd $T; git init -q r; cd r; git remote add origin https://github.com/sagadileep/night-confidence.git
git config --local http.https://github.com/.extraheader "AUTHORIZATION: basic $(printf 'x-access-token:ghp_test' | base64)"
echo "token in remote URL: $(git remote get-url origin | grep -c ghp_ || true)   header in .git/config only: $(git config --local --get-regexp 'extraheader' | grep -c basic)"
rm -rf $T
