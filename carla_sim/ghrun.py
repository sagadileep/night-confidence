"""GitHub-only run state for Colab batches (no Google Drive).

* Finished runs live on main:   carla_sim/results/<run>/...   (skip check: RESULT_MARK exists in the clone)
* A run in progress lives on a temporary branch ckpt/<run>: ONE commit with no parent, replaced at every save
  (hash-object -> mktree -> commit-tree -> force-push). main and the working copy are never touched by saves.
* Token: Colab Secrets only (GITHUB_TOKEN), sent as an http extraheader, never in the URL, never printed.

Used from the notebook:
    import ghrun
    gh = ghrun.Run('run5', repo_dir='/content/night-confidence')
    gh.auth_from_colab()          # stops if the token cannot push
    done = gh.start()             # restores from ckpt/<run> if it exists (prints RESUMING), or None
    ...after each job: gh.save()  # all files under the run folder -> ckpt/<run>
    gh.finish()                   # result files -> main, delete ckpt/<run>
"""
import base64, hashlib, json, os, subprocess, time

NAME, EMAIL = 'sagadileep', 'sagadileep@users.noreply.github.com'
MANIFEST = 'ckpt_manifest.json'
RESULT_MARK = 'summary.json'


class Stop(RuntimeError):
    pass


def _env():
    e = dict(os.environ)
    e.update(GIT_AUTHOR_NAME=NAME, GIT_AUTHOR_EMAIL=EMAIL, GIT_COMMITTER_NAME=NAME, GIT_COMMITTER_EMAIL=EMAIL,
             GIT_TERMINAL_PROMPT='0')
    return e


class Run:
    def __init__(self, run, repo_dir, results_rel='carla_sim/results', remote='origin'):
        self.run, self.repo, self.remote = run, os.path.abspath(repo_dir), remote
        self.rel = f'{results_rel}/{run}'                  # path of the run folder inside the repo
        self.dir = os.path.join(self.repo, self.rel)
        self.branch = f'ckpt/{run}'
        os.makedirs(self.dir, exist_ok=True)

    # ---------- git helpers ----------
    NET = ('unable to access', 'Could not resolve', 'Failed to connect', 'Couldn\'t connect', 'RPC failed', 'hung up',
           'timed out', 'Connection reset', 'unexpected disconnect', 'early EOF', 'Operation too slow')

    def git(self, *a, input=None, check=True, quiet=False):
        tries = 7 if a and a[0] in ('ls-remote', 'fetch', 'push', 'pull') else 1
        for k in range(tries):                 # network commands: ride out short connection drops (about 7 minutes in all)
            r = subprocess.run(['git', '-C', self.repo, *a], input=input, capture_output=True, env=_env(),
                               text=not isinstance(input, bytes))
            err = r.stderr if isinstance(r.stderr, str) else r.stderr.decode(errors='replace')
            if r.returncode == 0 or k == tries - 1 or not any(w in err for w in self.NET): break
            print(f'GitHub connection problem during git {a[0]} (try {k + 1}/{tries}), waiting...', flush=True)
            time.sleep(min(10 * 2 ** k, 120))
        if check and r.returncode != 0:
            err = r.stderr if isinstance(r.stderr, str) else r.stderr.decode(errors='replace')
            raise Stop(f'git {a[0]} failed: {err.strip()[-400:]}')
        out = r.stdout if isinstance(r.stdout, str) else r.stdout.decode()
        return out.strip() if not quiet else r

    # ---------- auth ----------
    def auth_from_colab(self):
        from google.colab import userdata          # token only from Colab Secrets
        try:
            tok = userdata.get('GITHUB_TOKEN')
        except Exception:
            tok = None
        if not tok:
            raise Stop('No GITHUB_TOKEN in Colab Secrets (key icon on the left). Add it, enable notebook access, run again.')
        self.auth(tok)

    def auth(self, token):
        url = self.git('remote', 'get-url', self.remote)
        if url.startswith('https://'):
            host = url.split('/')[2]
            hdr = 'AUTHORIZATION: basic ' + base64.b64encode(f'x-access-token:{token}'.encode()).decode()
            self.git('config', '--local', f'http.https://{host}/.extraheader', hdr)
            if host == 'github.com': self._api_check(token, url)
        self.check_push()

    def _api_check(self, token, url):
        import urllib.request, urllib.error
        repo = url.split('github.com/')[1].removesuffix('.git')
        req = urllib.request.Request(f'https://api.github.com/repos/{repo}',
                                     headers={'Authorization': f'Bearer {token}', 'Accept': 'application/vnd.github+json'})
        try:
            perms = json.load(urllib.request.urlopen(req, timeout=20)).get('permissions') or {}
        except urllib.error.HTTPError as e:
            raise Stop(f'STOP: GitHub rejected the token (HTTP {e.code}). Check GITHUB_TOKEN in Colab Secrets.') from None
        if not perms.get('push'):
            raise Stop(f'STOP: the token can read but not push to {repo}. Needs Contents = Read and write.')

    def check_push(self):
        err = ''
        for k in range(6):                     # a connection hiccup is not a token problem: retry before deciding
            r = self.git('push', '--dry-run', self.remote, 'HEAD:refs/heads/_push_check_only', check=False, quiet=True)   # a new ref: never a non-fast-forward
            if r.returncode == 0: print('GitHub push access OK'); return
            err = (r.stderr or '').strip()
            if any(w in err for w in ('403', '401', 'Authentication failed', 'Permission', 'denied')):
                raise Stop('STOP: this GitHub token cannot push to the repo. Needs a fine-grained token with '
                           'Contents = Read and write for sagadileep/night-confidence.')
            print(f'GitHub connection problem (try {k + 1}/6): {err.splitlines()[-1][:200] if err else "no message"}', flush=True)
            time.sleep(min(10 * 2 ** k, 120))
        raise Stop('STOP: cannot reach GitHub right now (connection problem, not the token). Wait a few minutes and Run all again.')

    # ---------- state ----------
    def finished(self):
        return os.path.exists(os.path.join(self.dir, RESULT_MARK))

    def _remote_ckpt(self):
        out = self.git('ls-remote', '--heads', self.remote, self.branch)
        return out.split()[0] if out else None

    def start(self):
        """Returns 'finished', 'resumed' or 'new'. Stops loudly on a broken save point."""
        if self.finished():
            print(f'{self.run}: already finished on main, nothing to do'); return 'finished'
        local_ok = os.path.exists(os.path.join(self.dir, MANIFEST))
        sha = self._remote_ckpt()
        if not sha:
            print(f'{self.run}: no save point on GitHub, starting new'); return 'new'
        if local_ok:
            print(f'{self.run}: local save point present, RESUMING'); return 'resumed'
        self.git('fetch', '--no-tags', self.remote, f'+refs/heads/{self.branch}:refs/remotes/{self.remote}/{self.branch}')
        ref = f'refs/remotes/{self.remote}/{self.branch}'
        listing = self.git('ls-tree', '-r', '--full-tree', ref)
        entries = [l.split('\t', 1) for l in listing.splitlines() if l]
        files = {path: meta.split()[2] for meta, path in entries}
        mpath = f'{self.rel}/{MANIFEST}'
        if mpath not in files:
            raise Stop(f'STOP: {self.branch} exists on GitHub but has no {MANIFEST}. Not starting over. Inspect the branch.')
        manifest = json.loads(self.git('cat-file', 'blob', files[mpath]))
        missing = [p for p in manifest['files'] if f'{self.rel}/{p}' not in files]
        if missing:
            raise Stop(f'STOP: save point {self.branch} is incomplete, missing {missing[:5]}. Not starting over.')
        for p, h in manifest['files'].items():
            data = subprocess.run(['git', '-C', self.repo, 'cat-file', 'blob', files[f'{self.rel}/{p}']],
                                  capture_output=True, check=True).stdout
            if hashlib.sha256(data).hexdigest() != h:
                raise Stop(f'STOP: save point file {p} does not match its checksum. Not starting over.')
            dst = os.path.join(self.dir, p); os.makedirs(os.path.dirname(dst), exist_ok=True)
            open(dst, 'wb').write(data)
        open(os.path.join(self.dir, MANIFEST), 'w').write(json.dumps(manifest, indent=1))
        print(f'{self.run}: RESUMING from GitHub save point ({len(manifest["files"])} files, saved {manifest["saved"]})')
        return 'resumed'

    # ---------- save point: one parentless commit, force-pushed ----------
    def _files(self):
        out = []
        for root, _, fs in os.walk(self.dir):
            for f in fs:
                p = os.path.relpath(os.path.join(root, f), self.dir).replace(os.sep, '/')
                if p != MANIFEST: out.append(p)
        return sorted(out)

    def _mktree(self, node):
        lines = []
        for name, v in sorted(node.items()):
            if isinstance(v, dict): lines.append(f'040000 tree {self._mktree(v)}\t{name}')
            else: lines.append(f'100644 blob {v}\t{name}')
        return self.git('mktree', input='\n'.join(lines) + '\n')

    def save(self, note=''):
        files = self._files()
        manifest = dict(run=self.run, saved=time.strftime('%Y-%m-%d %H:%M:%S'), note=note,
                        files={p: hashlib.sha256(open(os.path.join(self.dir, p), 'rb').read()).hexdigest() for p in files})
        open(os.path.join(self.dir, MANIFEST), 'w').write(json.dumps(manifest, indent=1))
        tree = {}
        for p in files + [MANIFEST]:
            blob = self.git('hash-object', '-w', os.path.join(self.dir, p))
            node = tree
            for part in (self.rel + '/' + p).split('/')[:-1]: node = node.setdefault(part, {})
            node[p.split('/')[-1]] = blob
        commit = self.git('commit-tree', self._mktree(tree), '-m', f'save point {self.run} {note}'.strip())
        err = ''
        for k in range(8):                     # network hiccups happen: retry for about 6 minutes in all
            r = self.git('push', '--force', self.remote, f'{commit}:refs/heads/{self.branch}', check=False, quiet=True)
            if r.returncode == 0: print(f'saved {self.run} ({len(files)} files) -> {self.branch}'); return commit
            err = (r.stderr or '').strip().splitlines()[-1:] or ['']
            print(f'push of save point failed (try {k + 1}/8): {err[0][:200]}', flush=True)
            time.sleep(min(10 * 2 ** k, 120))
        raise Stop(f'STOP: could not push save point to {self.branch}: {err[0][:200]}. '
                   'Finished drives up to the last save are safe on GitHub: Run all again to continue.')

    # ---------- finish: results to main, delete the branch ----------
    def finish(self, result_files):
        """result_files: paths relative to the run folder that belong on main (small files only)."""
        if not os.path.exists(os.path.join(self.dir, RESULT_MARK)):
            raise Stop(f'finish() needs {RESULT_MARK} in the run folder')
        paths = [f'{self.rel}/{p}' for p in result_files]
        self.git('add', '-f', '--', *paths)          # detector files are on the ignore list
        self.git('commit', '-m', f'Results: {self.run}')
        for k in range(3):
            self.git('pull', '--rebase', self.remote, 'main', check=False, quiet=True)
            r = self.git('push', self.remote, 'HEAD:refs/heads/main', check=False, quiet=True)
            if r.returncode == 0: break
            time.sleep(5 * (k + 1))
        else:
            raise Stop('STOP: could not push results to main (the save point branch is kept)')
        self.git('push', self.remote, '--delete', self.branch, check=False, quiet=True)
        print(f'{self.run}: results on main, {self.branch} deleted')


if __name__ == '__main__':
    print(__doc__)
