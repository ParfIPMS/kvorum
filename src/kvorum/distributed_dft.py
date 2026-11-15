"""
Distributed Quantum ESPRESSO runner: local workstation + a PBS cluster reached through
restricted rsync keys.

Topology (no shell access to the cluster is needed from the workstation):

    workstation --(rsync, write-only key)--> cluster:~/al_inbox/<batch>/...   (inputs, cancel lists)
    cluster cron (bitp/bitp_cron.sh)       : moves batches to ~/sic_dft/b4c_al/<batch>/, qsub's frames,
                                             qdel's frames the workstation took over
    workstation <--(rsync, read-only key)-- cluster:~/sic_dft/b4c_al/<batch>/*/*.pwo

Scheduling
    * Frames are split between the workstation (one QE job at a time) and the cluster
      (``remote_slots`` concurrent PBS jobs) in proportion to their planned throughput,
      interleaved so both sides get every frame type.
    * Work stealing: when the workstation runs out of its own frames it takes the cluster's
      not-yet-finished frames from the end of the list (cancelling them on the cluster), so
      both sides finish together and an offline cluster only costs time, not frames.
    * Deadline: planned makespan x ``deadline_factor`` + ``queue_slack_h``. After it the
      workstation starts nothing new, the sync daemon does a final pull and exits, and the AL
      loop proceeds with what has finished (``min_success_rate`` in the dft config decides).

Use in al_config.yaml::

    dft:
      code: custom
      custom_runner: myhelper.mlp.al.distributed_dft.DistributedQERunner
      output_pattern: "*/*.pwo"
      min_success_rate: 0.3
      custom_params: {...}            # see DistributedQERunner.__init__

CLI (started by the runner, not by hand)::

    python -m myhelper.mlp.al.distributed_dft worker --plan <dft_dir>/plan.json
    python -m myhelper.mlp.al.distributed_dft sync   --plan <dft_dir>/plan.json
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ase import Atoms
from ase.io import write

from .dft_runner import DFTRunnerBase

DONE_MARK = "JOB DONE"


def _log(plan_dir: Path, msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(plan_dir / "distributed.log", "a") as f:
        f.write(line + "\n")


def _done(pwo: Path) -> bool:
    """Finished AND usable: JOB DONE at the end, SCF converged, forces + stress printed."""
    try:
        with open(pwo, "rb") as f:
            f.seek(max(0, pwo.stat().st_size - 4096))
            if DONE_MARK.encode() not in f.read():
                return False
            f.seek(0)
            txt = f.read()
        return (b"convergence NOT achieved" not in txt and b"!    total energy" in txt
                and b"Forces acting on atoms" in txt and b"total   stress" in txt)
    except OSError:
        return False


class DistributedQERunner(DFTRunnerBase):
    """QE SCF labels split between the local machine and a PBS cluster.

    Args (all from ``dft.custom_params``):
        pseudopotentials: {element: UPF file}
        pseudo_dir: local pseudopotential directory
        qe: &control/&system/&electrons overrides; defaults are SCF with forces + stress
        kpts: default k-grid (per-structure ``kpts`` from the sampler metadata wins)
        local: {np, nk, env: [shell lines], pw: path, rate_per_hour, steal (default true)}
        remote: {enabled, host, user, port, inbox_key, pull_key, inbox_root ("" = rrsync root),
                 results_subdir (relative to the read-only root, e.g. "b4c_al"),
                 pseudo_dir (absolute on the cluster), slots, rate_per_hour_per_slot}
        deadline_factor, queue_slack_h, sync_interval_min
    """

    def __init__(self, pseudopotentials: Dict[str, str], pseudo_dir: str, qe: Optional[Dict] = None,
                 kpts=(3, 3, 3), local: Optional[Dict] = None, remote: Optional[Dict] = None,
                 deadline_factor: float = 1.5, queue_slack_h: float = 1.0, sync_interval_min: float = 10.0,
                 **_):
        self.pseudopotentials = pseudopotentials
        self.pseudo_dir = pseudo_dir
        self.qe = qe or {}
        self.kpts = tuple(kpts)
        self.local = {"np": 12, "nk": 2, "env": [], "pw": "pw.x", "rate_per_hour": 1.0, **(local or {})}
        self.remote = {"enabled": False, "port": 22, "inbox_root": "", "results_subdir": "b4c_al",
                       "slots": 4, "rate_per_hour_per_slot": 0.9, **(remote or {})}
        self.deadline_factor = deadline_factor
        self.queue_slack_h = queue_slack_h
        self.sync_interval_min = sync_interval_min

    # ------------------------------------------------------------------ inputs
    def _input_data(self, pseudo_dir: str, outdir: str, prefix: str) -> Dict:
        data = {
            "control": {"calculation": "scf", "tstress": True, "tprnfor": True, "disk_io": "none",
                        "pseudo_dir": pseudo_dir, "outdir": outdir, "prefix": prefix},
            "system": {"ecutwfc": 100, "ecutrho": 400, "occupations": "smearing", "smearing": "gauss",
                       "degauss": 5e-5},
            "electrons": {"conv_thr": 1e-6, "mixing_beta": 0.7},
        }
        for sec, vals in self.qe.items():
            data.setdefault(sec, {}).update(vals)
        return data

    def generate_inputs(self, structures: List[Atoms], structure_ids: List[str], output_dir: Path,
                        metadata: Optional[List[Dict]] = None, **kwargs) -> bool:
        output_dir = Path(output_dir)
        for i, (atoms, sid) in enumerate(zip(structures, structure_ids)):
            d = output_dir / sid
            d.mkdir(parents=True, exist_ok=True)
            md = (metadata or [{}] * len(structures))[i] or {}
            kpts = tuple(md.get("kpts") or self.kpts)
            a = atoms.copy()
            a.calc = None
            data = self._input_data(self.pseudo_dir, "./tmp", sid)
            if md.get("ecutwfc"):
                data["system"]["ecutwfc"] = float(md["ecutwfc"])
            write(d / "pw.in", a, format="espresso-in", input_data=data,
                  pseudopotentials=self.pseudopotentials, kpts=kpts)
        return True

    # ---------------------------------------------------------------- schedule
    def run_calculations(self, output_dir: Path, **kwargs) -> List[subprocess.Popen]:
        output_dir = Path(output_dir)
        frames = sorted(p.parent.name for p in output_dir.glob("*/pw.in") if not p.parent.name.startswith("_"))
        todo = [f for f in frames if not _done(output_dir / f / f"{f}.pwo")]
        rl = float(self.local["rate_per_hour"])
        use_remote = bool(self.remote.get("enabled")) and len(todo) > 1
        rr = float(self.remote["slots"]) * float(self.remote["rate_per_hour_per_slot"]) if use_remote else 0.0
        n_remote = int(round(len(todo) * rr / (rl + rr))) if use_remote else 0
        # interleave: every k-th frame goes remote, so both sides see every frame type
        remote, local = [], []
        acc = 0.0
        for f in todo:
            acc += n_remote / max(1, len(todo))
            if acc >= 1.0 - 1e-9 and len(remote) < n_remote:
                remote.append(f); acc -= 1.0
            else:
                local.append(f)
        hours = max(len(local) / rl if rl else 0.0, len(remote) / rr if rr else 0.0)
        deadline = time.time() + 3600.0 * (hours * self.deadline_factor + self.queue_slack_h)
        batch_id = f"{output_dir.parent.parent.name}_{output_dir.parent.name}_{output_dir.name}_{int(time.time())}"
        plan = {"dft_dir": str(output_dir), "local": local, "remote": remote, "batch_id": batch_id,
                "deadline": deadline, "planned_hours": hours, "local_cfg": self.local,
                "remote_cfg": self.remote if use_remote else None, "sync_interval_min": self.sync_interval_min}
        (output_dir / "plan.json").write_text(json.dumps(plan, indent=1))
        _log(output_dir, f"plan: {len(local)} local, {len(remote)} remote, planned {hours:.1f} h, "
                         f"deadline {time.strftime('%Y-%m-%d %H:%M', time.localtime(deadline))}")
        if remote:
            self._push_batch(output_dir, plan)
        procs = []
        # children must import THIS myhelper (the package root of this file), not another install
        env = dict(os.environ)
        root = str(Path(__file__).resolve().parents[3])
        env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        for role in (["worker", "sync"] if remote else ["worker"]):
            log = open(output_dir / f"_{role}.log", "a")
            procs.append(subprocess.Popen(
                [sys.executable, "-m", "myhelper.mlp.al.distributed_dft", role, "--plan", str(output_dir / "plan.json")],
                cwd=output_dir, stdout=log, stderr=subprocess.STDOUT, env=env))
        return procs

    def _push_batch(self, output_dir: Path, plan: Dict) -> None:
        rc = self.remote
        stage = output_dir / "_remote_stage" / plan["batch_id"]
        stage.mkdir(parents=True, exist_ok=True)
        for f in plan["remote"]:
            d = stage / f
            d.mkdir(exist_ok=True)
            txt = (output_dir / f / "pw.in").read_text()
            txt = txt.replace(f"'{self.pseudo_dir}'", f"'{rc['pseudo_dir']}'")
            (d / "pw.in").write_text(txt)
        (stage / "manifest.txt").write_text("\n".join(plan["remote"]) + "\n")
        _rsync_push(rc, stage, f"{plan['batch_id']}/")
        (stage / "READY").write_text("ready\n")       # pushed last: the cron only takes complete batches
        _rsync_push(rc, stage / "READY", f"{plan['batch_id']}/READY")
        _log(output_dir, f"pushed {len(plan['remote'])} frames to the cluster inbox as {plan['batch_id']}")

    def check_completion(self, output_dir: Path, n_expected: int) -> Tuple[int, int]:
        output_dir = Path(output_dir)
        n_ok = n_fail = 0
        for d in output_dir.iterdir():
            if not d.is_dir() or d.name.startswith("_"):
                continue
            pwo = d / f"{d.name}.pwo"
            if _done(pwo):
                n_ok += 1
            elif (d / "failed").exists():
                n_fail += 1
        return n_ok, n_fail

    def get_output_pattern(self) -> str:
        return "*/*.pwo"


# ---------------------------------------------------------------------- rsync
def _ssh(rc: Dict, key: str) -> str:
    return (f"ssh -p {rc.get('port', 22)} -i {os.path.expanduser(key)} -o BatchMode=yes "
            f"-o ConnectTimeout=20 -o ServerAliveInterval=30")


def _rsync_push(rc: Dict, src: Path, dest_rel: str) -> bool:
    src_s = str(src) + ("/" if Path(src).is_dir() else "")
    cmd = ["rsync", "-a", "--timeout=120", "-e", _ssh(rc, rc["inbox_key"]), src_s,
           f"{rc['user']}@{rc['host']}:{rc.get('inbox_root', '')}{dest_rel}"]
    return subprocess.run(cmd, capture_output=True, text=True).returncode == 0


def _rsync_pull(rc: Dict, batch_id: str, dest: Path) -> bool:
    dest.mkdir(parents=True, exist_ok=True)
    cmd = ["rsync", "-a", "--timeout=300", "--include=*/", "--include=*.pwo", "--include=done",
           "--include=failed", "--exclude=*", "-e", _ssh(rc, rc["pull_key"]),
           f"{rc['user']}@{rc['host']}:{rc['results_subdir']}/{batch_id}/", str(dest) + "/"]
    return subprocess.run(cmd, capture_output=True, text=True).returncode == 0


# --------------------------------------------------------------------- worker
def _run_local(plan: Dict, frame: str) -> bool:
    dft_dir = Path(plan["dft_dir"])
    d = dft_dir / frame
    lc = plan["local_cfg"]
    script = "\n".join(list(lc.get("env", [])) + [
        "export OMP_NUM_THREADS=1", "ulimit -s unlimited", "unset DISPLAY", f"cd {d}",
        f"mpirun -np {lc['np']} --bind-to none {lc['pw']} -nk {lc['nk']} -i pw.in > {frame}.pwo.part 2>&1",
        f"mv {frame}.pwo.part {frame}.pwo", "rm -rf tmp"])
    subprocess.run(["bash", "-c", script])
    ok = _done(d / f"{frame}.pwo")
    if not ok:
        (d / "failed").write_text("local run without JOB DONE\n")
    return ok


def _cancel_remote(plan: Dict, frames: List[str]) -> None:
    rc = plan.get("remote_cfg")
    if not rc or not frames:
        return
    dft_dir = Path(plan["dft_dir"])
    cdir = dft_dir / "_remote_stage" / "cancel"
    cdir.mkdir(parents=True, exist_ok=True)
    f = cdir / f"{plan['batch_id']}.txt"
    old = set(f.read_text().split()) if f.exists() else set()
    f.write_text("\n".join(sorted(old | set(frames))) + "\n")
    _rsync_push(rc, f, f"cancel/{plan['batch_id']}.txt")


def worker(plan_path: Path) -> None:
    plan = json.loads(plan_path.read_text())
    dft_dir = Path(plan["dft_dir"])
    is_done = lambda f: _done(dft_dir / f / f"{f}.pwo")
    steal = plan["local_cfg"].get("steal", True)
    queue = list(plan["local"]) + (list(reversed(plan["remote"])) if steal else [])   # own frames, then steal from the tail
    stolen = []
    for f in queue:
        if time.time() > plan["deadline"]:
            _log(dft_dir, "worker: deadline reached, not starting new frames")
            break
        if is_done(f) or (dft_dir / f / "failed").exists():
            continue
        if f in plan["remote"]:
            stolen.append(f)
            _cancel_remote(plan, stolen)
            _log(dft_dir, f"worker: stealing {f} from the cluster")
        t = time.time()
        ok = _run_local(plan, f)
        _log(dft_dir, f"worker: {f} {'done' if ok else 'FAILED'} in {(time.time() - t) / 60:.0f} min")
    _log(dft_dir, "worker: exiting")


# ----------------------------------------------------------------------- sync
def sync(plan_path: Path) -> None:
    plan = json.loads(plan_path.read_text())
    dft_dir = Path(plan["dft_dir"])
    rc = plan["remote_cfg"]
    pull = dft_dir / "_remote_pull"
    remote = list(plan["remote"])
    fails = 0
    while True:
        ok = _rsync_pull(rc, plan["batch_id"], pull)
        fails = 0 if ok else fails + 1
        got = []
        for f in remote:
            src = pull / f / f"{f}.pwo"
            dst = dft_dir / f / f"{f}.pwo"
            if _done(src) and not _done(dst):
                shutil.copy2(src, dst)
                got.append(f)
            elif not _done(dst) and not (dft_dir / f / "failed").exists() and (
                    (pull / f / "failed").exists() or ((pull / f / "done").exists() and src.exists())):
                # cluster run ended without a usable result (crash / unconverged SCF)
                if src.exists():
                    shutil.copy2(src, dft_dir / f / f"{f}.pwo.cluster_failed")
                (dft_dir / f / "failed").write_text("cluster run without a usable result\n")
                _log(dft_dir, f"sync: {f} FAILED on the cluster")
        left = [f for f in remote
                if not _done(dft_dir / f / f"{f}.pwo") and not (dft_dir / f / "failed").exists()]
        if got:
            _log(dft_dir, f"sync: received {len(got)} ({', '.join(got)}); {len(left)} cluster frames outstanding")
        if fails and fails % 3 == 0:
            _log(dft_dir, f"sync: WARNING {fails} consecutive failed pulls (cluster offline?)")
        if not left:
            _log(dft_dir, "sync: all cluster frames present, exiting")
            return
        if time.time() > plan["deadline"]:
            _cancel_remote(plan, left)
            _log(dft_dir, f"sync: deadline reached with {len(left)} cluster frames missing; cancelled, exiting")
            return
        time.sleep(60 * float(plan.get("sync_interval_min", 10)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("role", choices=["worker", "sync"])
    ap.add_argument("--plan", required=True, type=Path)
    a = ap.parse_args()
    (worker if a.role == "worker" else sync)(a.plan)


if __name__ == "__main__":
    main()
