"""Linux CPU accounting for a local streaming client and its warmed workers."""
from contextlib import contextmanager
import os
from pathlib import Path
from time import perf_counter_ns


def _tree(root):
    """Walk every thread's children, counting each process exactly once."""
    pending = [root]
    processes = set()
    cpus = set()
    while pending:
        pid = pending.pop()
        if pid in processes:
            continue
        processes.add(pid)
        for task in Path(f"/proc/{pid}/task").iterdir():
            try:
                pending.extend(map(int, (task / "children").read_bytes().split()))
                cpus.update(os.sched_getaffinity(int(task.name)))
            except (FileNotFoundError, ProcessLookupError):
                # A thread can finish while its thread group is still live.
                continue
    return processes, cpus


def _counters(stat):
    # comm may contain spaces and parentheses. The suffix begins at field 3.
    fields = stat.rsplit(b") ", 1)[1].split()
    # Field 22 disambiguates reused PIDs. Fields 14–17 include the CPU
    # ticks of any short-lived children already waited for by this process.
    return int(fields[19]), sum(map(int, fields[11:15]))


def _snapshot(pids):
    return {pid: _counters(Path(f"/proc/{pid}/stat").read_bytes()) for pid in pids}


@contextmanager
def host_cpu(report, enabled):
    """Take two process-level readings per pass without polling during delivery."""
    if not enabled:
        yield
        return
    root = os.getpid()
    hz = os.sysconf("SC_CLK_TCK")
    pids, cpus = _tree(root)
    start = perf_counter_ns()
    before = _snapshot(pids)
    yield
    after = _snapshot(pids)
    span = (perf_counter_ns() - start) / 1e9
    if _tree(root) != (pids, cpus):
        raise RuntimeError("worker processes or CPU affinity changed during delivery")
    ticks = {}
    for pid, (stamp, total) in after.items():
        previous, initial = before[pid]
        if previous != stamp or total < initial:
            raise RuntimeError("inconsistent process CPU counters")
        ticks[pid] = total - initial
    report.setdefault("host_cpu", []).append(dict(
        processes=len(pids), allowed_cpus=len(cpus), ticks_per_second=hz,
        ticks=sum(ticks.values()), root_ticks=ticks[root], span_seconds=span))
