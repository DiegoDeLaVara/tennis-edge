"""Hourly refresh on this PC, replacing the GitHub Actions loop (2026-12-24).

  .venv\\Scripts\\python.exe tools\\pc_refresh.py             # refresh, then publish
  .venv\\Scripts\\python.exe tools\\pc_refresh.py --no-publish # refresh ./pub only

The model runs here and Cloudflare (tools/host) only receives the finished page. The new address is in
work/host_live.txt; while that file exists GitHub gets no updates. Do not delete it or turn the Actions loop back on:
Actions is meant for building and testing software, not for running a scheduled data job.
The Cloudflare sign-in must be in ~/.wrangler, where Task Scheduler can see it.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUB, WORK = ROOT / "pub", ROOT / "work"
LOG, LOCK, STAMP = WORK / "pc_refresh.log", WORK / "pc_refresh.lock", WORK / "pc_refresh.last"
REPO = "https://github.com/DiegoDeLaVara/tennis-edge.git"
GH = "C:/TENNIS/tools/gh/bin/gh.exe"
KEY_FILE = Path("C:/TENNIS/trading_bot_V2/.env")
HOST = ROOT / "tools" / "host"
HOST_LIVE = WORK / "host_live.txt"                    # holds the new address; created after the first good upload
PAGE = ("index.html", "manifest.webmanifest", "board.json", "sportsbook.json")     # all the page ever loads
MIN_GAP = 55 * 60
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def log(msg):
    old = LOG.read_text(encoding="utf-8").splitlines()[-500:] if LOG.exists() else []
    LOG.write_text("\n".join(old + [f"{time.strftime('%F %T')} {msg}"]) + "\n", encoding="utf-8")
    if sys.stdout:
        print(msg)


def cmd(args, cwd=ROOT, timeout=180, env=None):
    r = subprocess.run([str(a) for a in args], cwd=cwd, timeout=timeout, env=env, creationflags=NOWIN,
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        raise RuntimeError(f"{Path(str(args[0])).name} {args[1]} failed: {(r.stderr or r.stdout)[-600:]}")
    return r.stdout


def git(*a, cwd=ROOT):
    # use the gh login for this repo only
    return cmd(["git", "-c", "credential.helper=", "-c", f"credential.helper=!{GH} auth git-credential", *a], cwd)


def first_copy():
    """Start from the last backup, or before the move to Cloudflare from the state published on gh-pages."""
    saved = sorted((WORK / "backups").glob("state-*.zip"))
    if saved:
        shutil.unpack_archive(saved[-1], PUB)
        return log(f"restored {saved[-1].name}")
    if HOST_LIVE.exists():
        raise RuntimeError("pub/ is missing and there is no backup; gh-pages only holds the moved notice now")
    git("fetch", "-q", "--depth=1", REPO, "gh-pages")
    tmp = ROOT / "pub.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    cmd(["git", "archive", "-o", tmp / "state.tar", "FETCH_HEAD"])
    shutil.unpack_archive(tmp / "state.tar", tmp, filter="data")
    (tmp / "state.tar").unlink()
    tmp.rename(PUB)
    log("copied the published state")


def refresh():
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    if not env.get("ODDS_API_KEY") and KEY_FILE.exists():
        for line in KEY_FILE.read_text(encoding="utf-8").splitlines():
            if line.startswith("ODDS_API_KEY="):
                env["ODDS_API_KEY"] = line.split("=", 1)[1].strip().strip("\"'")
    t = time.time()
    exe = Path(sys.executable).with_name("python.exe")
    cmd([exe, "-m", "edge.refresh", "--data", PUB], timeout=1500, env=env)
    board = PUB / "board.json"
    json.loads(board.read_text(encoding="utf-8"))
    if board.stat().st_mtime < t:
        raise RuntimeError("board.json was not updated")
    for f in ("index.html", "manifest.webmanifest"):
        shutil.copy(ROOT / "site" / f, PUB / f)
    (PUB / ".nojekyll").touch()
    log(f"refreshed in {time.time() - t:.0f}s")


def stage():
    """Copy only the files visitors need. Ratings and logs stay on this PC."""
    site = HOST / "site"
    site.mkdir(exist_ok=True)
    for f in PAGE:
        shutil.copy(PUB / f, site / f)


def upload():
    stage()
    cmd(["node", HOST / "node_modules" / "wrangler" / "bin" / "wrangler.js", "deploy"], cwd=HOST, timeout=300,
        env=dict(os.environ, CI="1"))


def backup():
    """The published copy used to double as a backup, so keep one zip a day here, three at most."""
    out = WORK / "backups"
    out.mkdir(exist_ok=True)
    name = out / f"state-{time.strftime('%Y-%m-%d')}"
    if not name.with_suffix(".zip").exists():
        shutil.make_archive(str(name), "zip", PUB)
    for old in sorted(out.glob("state-*.zip"))[:-3]:
        old.unlink()


def publish():
    last = float(STAMP.read_text()) if STAMP.exists() else 0
    if time.time() - last < MIN_GAP:
        return log("not published: the last one was under 55 minutes ago")
    if HOST_LIVE.exists():
        upload()
        STAMP.write_text(str(time.time()))
        return log("published to " + HOST_LIVE.read_text(encoding="utf-8").strip())
    STAMP.write_text(str(time.time()))          # before the push, so a failing push cannot retry in a tight loop
    if (PUB / ".git").exists():                 # one commit each time, so the branch never grows
        cmd(["cmd", "/c", "rmdir", "/s", "/q", PUB / ".git"])
    git("init", "-q", "-b", "gh-pages", cwd=PUB)
    git("add", "-A", cwd=PUB)
    git("-c", "user.name=tennis-edge bot", "-c", "user.email=actions@users.noreply.github.com",
        "commit", "-q", "-m", "board " + time.strftime("%FT%TZ", time.gmtime()), cwd=PUB)
    git("push", "-q", "-f", REPO, "gh-pages", cwd=PUB)
    log("published")


def main():
    WORK.mkdir(exist_ok=True)
    if LOCK.exists() and time.time() - LOCK.stat().st_mtime < 2400:
        return log("skipped: another refresh is running")
    LOCK.write_text(str(os.getpid()))
    try:
        if not (PUB / "board.json").exists():
            first_copy()
        refresh()
        backup()
        if "--no-publish" not in sys.argv:
            publish()
        return 0
    except Exception as e:
        log(f"ERROR {e!r}")
        return 1
    finally:
        LOCK.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
