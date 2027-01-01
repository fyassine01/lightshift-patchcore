"""Multi-process smoke test of API v2: several server processes sharing one calibration store.

    python scripts/smoke_multiworker.py --store "$RUNNER_TEMP/mw_store"                       # CI (Linux)
    python scripts/smoke_multiworker.py --store <dir> --topology processes                   # any OS

Topologies (mock model, synthetic images only, 127.0.0.1):
* ``workers`` (default, the deployment of docker/api.Dockerfile): ONE ``uvicorn app.api_v2:app --workers N``.
  Small bursts of parallel fresh-connection requests are sent until every requested worker has answered, or
  until ``--max-seconds``. A fixed number of requests sent one by one is not enough: a worker that starts
  a few seconds late, or that the kernel rarely picks when all are idle, would fail the test without any fault.
  On Windows, uvicorn 0.27.1 cannot share its listening socket between spawned workers
  (``OSError [WinError 10022]`` in ``sock.listen``): only one worker serves, and the test reports FAIL.
* ``processes``: N independent single-worker uvicorn servers on N ports, all on the same store directory.
  It checks the same property the design relies on (separate processes that coordinate only through the
  files of ``LIGHTSHIFT_STORE_DIR``) without uvicorn's socket sharing, so it also runs on Windows.

In both topologies the test calibrates once, then passes only if every process answers with the same
active calibration and the same adapted score for the same image. Every server process tree is stopped in
every case (``taskkill /T`` on Windows, a process group on POSIX), and server output goes to log files, not
pipes, so a surviving child can never block the test. Exit code 0 = PASS.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOKEN = "smoke-token-not-a-secret"
PRODUCT = "synthetic-texture"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def call(base, path, body=None, token=None, timeout=60):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, method="POST" if body is not None else "GET",
                                 headers={"Content-Type": "application/json", "Connection": "close",
                                          **({"X-API-Token": token} if token else {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read()), r.headers.get("X-Worker-Pid")


def start_server(port: int, workers: int, env: dict, log: Path) -> subprocess.Popen:
    out = open(log, "wb")
    kwargs = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    try:
        return subprocess.Popen([sys.executable, "-m", "uvicorn", "app.api_v2:app", "--host", "127.0.0.1",
                                 "--port", str(port), "--workers", str(workers)], cwd=ROOT, env=env,
                                stdout=out, stderr=subprocess.STDOUT, **kwargs)
    finally:
        out.close()                       # the child keeps its own handle


def stop_tree(proc: subprocess.Popen) -> None:
    """Stop the server and every process it started (the venv launcher, uvicorn, its workers)."""
    if proc.poll() is None:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        else:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        if os.name != "nt":
            os.killpg(proc.pid, signal.SIGKILL)
        proc.kill()
        proc.wait(timeout=20)


def wait_healthy(base: str, proc: subprocess.Popen, seconds: float = 120) -> None:
    deadline = time.time() + seconds
    while True:
        try:
            call(base, "/health")
            return
        except (urllib.error.URLError, ConnectionError, OSError):
            if time.time() > deadline or proc.poll() is not None:
                raise RuntimeError(f"server {base} did not start")
            time.sleep(0.5)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2, help="workers (topology workers) or servers (processes)")
    p.add_argument("--topology", choices=("workers", "processes"), default="workers")
    p.add_argument("--max-seconds", type=float, default=90, help="time allowed for every worker to answer")
    args = p.parse_args(argv)
    env = {**os.environ, "LIGHTSHIFT_STORE_DIR": str(args.store), "LIGHTSHIFT_API_TOKEN": TOKEN,
           "LIGHTSHIFT_MODEL": "toy", "LIGHTSHIFT_LOG_LEVEL": "WARNING",
           "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT), os.environ.get("PYTHONPATH", "")])}
    logs = Path(tempfile.mkdtemp(prefix="smoke_multiworker_logs_"))
    if args.topology == "workers":
        ports = [free_port()]
        servers = [start_server(ports[0], args.workers, env, logs / "server_0.log")]
    else:
        ports = [free_port() for _ in range(args.workers)]
        servers = [start_server(port, 1, env, logs / f"server_{i}.log") for i, port in enumerate(ports)]
    bases = [f"http://127.0.0.1:{port}" for port in ports]
    result = {"topology": args.topology, "workers_requested": args.workers, "platform": sys.platform,
              "status": "FAIL"}
    try:
        for base, proc in zip(bases, servers):
            wait_healthy(base, proc)
        images = call(bases[0], "/demo/calibration-set?lighting=brightness-2&n=20")[0]["images"]
        cal, _ = call(bases[0], "/calibrate", {"product": PRODUCT, "lighting": "brightness-2", "images": images,
                                               "confirmed_normal": True, "operator": "smoke"}, TOKEN)
        image = call(bases[0], "/demo/sample?lighting=brightness-2&index=7")[0]["image"]
        answers = {}                      # worker pid -> {(active calibration id, adapted score)}
        request = {"image": image, "product": PRODUCT, "lighting": "brightness-2"}
        burst = [bases[i % len(bases)] for i in range(4 * args.workers)]      # every base is asked in each burst
        sent, deadline = 0, time.monotonic() + args.max_seconds
        with ThreadPoolExecutor(len(burst)) as pool:
            while True:
                for body, pid in pool.map(lambda base: call(base, "/predict", request), burst):
                    answers.setdefault(pid, set()).add((body["adapted"]["calibration_id"],
                                                        round(body["adapted"]["score"], 9)))
                sent += len(burst)
                if len(answers) >= args.workers or time.monotonic() > deadline:
                    break
                time.sleep(0.2)
        distinct = set().union(*answers.values())
        result.update(calibration_id=cal["calibration_id"], worker_pids_seen=len(answers), requests=sent,
                      answers=sorted(map(list, distinct)))
        if len(answers) < max(2, args.workers):
            result["reason"] = (f"only {len(answers)} worker(s) answered in {args.max_seconds:g} s; "
                                "multi-worker behaviour not observed")
        elif len(distinct) != 1 or next(iter(distinct))[0] != cal["calibration_id"]:
            result["reason"] = "workers disagree on the active calibration or the score"
        else:
            result["status"] = "PASS"
    except Exception as error:  # noqa: BLE001 - reported, then the servers are stopped
        result["reason"] = f"{type(error).__name__}: {error}"
    finally:
        for proc in servers:
            stop_tree(proc)
        if result["status"] != "PASS":
            result["server_log_tails"] = {log.name: log.read_bytes().decode(errors="replace")[-1500:]
                                          for log in sorted(logs.glob("*.log"))}
            if os.environ.get("GITHUB_ACTIONS") == "true":      # shown on the run page, readable without the log
                print(f"::error title=Multi-worker smoke test::{result.get('reason')}".replace("\n", " "))
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
