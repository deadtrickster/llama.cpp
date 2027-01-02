#!/usr/bin/env python3
"""Once a second: /proc/vmstat compaction and fault counters, free pages by order (buddyinfo Normal), the memory PSI
of the server's cgroup and of the whole box, the server's faults and read bytes, and the threads that spent system
time in that second. One JSON line per second.
usage: compact-sampler.py <out.jsonl> <port>"""
import json, os, re, subprocess, sys, time

out, port = sys.argv[1], sys.argv[2]
VM = ("compact_stall", "compact_fail", "compact_success", "compact_daemon_wake", "compact_migrate_scanned",
      "compact_free_scanned", "compact_isolated", "pgmigrate_success", "pgfault", "pgmajfault", "pgpgin", "pgpgout",
      "allocstall_normal", "allocstall_movable", "pgscan_direct", "pgsteal_direct", "pgscan_kswapd",
      "workingset_refault_file", "thp_fault_alloc", "thp_fault_fallback", "nr_free_pages", "nr_file_pages",
      "nr_anon_pages", "nr_unevictable", "nr_mlock")


def pid_of():
    o = subprocess.run(["ss", "-ltnpH", f"sport = :{port}"], capture_output=True, text=True).stdout
    m = re.search(r"pid=(\d+)", o)
    return int(m.group(1)) if m else None


def vmstat():
    d = {}
    for l in open("/proc/vmstat"):
        k, v = l.split()
        if k in VM:
            d[k] = int(v)
    return d


def psi(path):
    try:
        for l in open(path):
            if l.startswith("some"):
                return int(l.split("total=")[1])
    except OSError:
        return None


def threads(pid):
    t = {}
    try:
        for tid in os.listdir(f"/proc/{pid}/task"):
            try:
                s = open(f"/proc/{pid}/task/{tid}/stat").read()
                comm = s[s.index("(") + 1:s.rindex(")")]
                f = s[s.rindex(")") + 2:].split()
                t[tid] = (comm, int(f[11]), int(f[12]), int(f[7]), int(f[9]))  # utime stime minflt majflt
            except (OSError, ValueError):
                pass
    except OSError:
        pass
    return t


def main():
    pid = None
    while pid is None:
        pid = pid_of()
        if pid is None:
            time.sleep(2)
    cg = open(f"/proc/{pid}/cgroup").read().strip().split("::")[-1]
    cgp = f"/sys/fs/cgroup{cg}/memory.pressure"
    pv, pt, pc, pb = vmstat(), threads(pid), psi(cgp), psi("/proc/pressure/memory")
    pio = None
    with open(out, "a") as fo:
        while os.path.exists(f"/proc/{pid}"):
            time.sleep(1)
            v, t, c, b = vmstat(), threads(pid), psi(cgp), psi("/proc/pressure/memory")
            try:
                io = dict(l.split(": ") for l in open(f"/proc/{pid}/io").read().splitlines())
                io = {k: int(x) for k, x in io.items()}
            except OSError:
                io = None
            buddy = None
            for l in open("/proc/buddyinfo"):
                if "Normal" in l:
                    buddy = [int(x) for x in l.split()[4:]]
            rec = {"t": round(time.time(), 3)}
            for k in VM:
                if k.startswith("nr_"):
                    rec[k] = v.get(k)
                else:
                    rec["d_" + k] = v.get(k, 0) - pv.get(k, 0)
            rec["buddy"] = buddy
            rec["psi_cg_us"] = (c - pc) if c is not None and pc is not None else None
            rec["psi_box_us"] = (b - pb) if b is not None and pb is not None else None
            if io and pio:
                rec["rd_bytes"] = io["read_bytes"] - pio["read_bytes"]
                rec["rchar"] = io["rchar"] - pio["rchar"]
                rec["wr_bytes"] = io["write_bytes"] - pio["write_bytes"]
            sys_t = []
            for tid, (comm, ut, st, mi, ma) in t.items():
                if tid in pt:
                    ds, dmi, dma = st - pt[tid][2], mi - pt[tid][3], ma - pt[tid][4]
                    if ds > 0 or dma > 0:
                        sys_t.append((ds, comm, int(tid), dmi, dma))
            sys_t.sort(reverse=True)
            rec["thr_sys"] = [list(x) for x in sys_t[:6]]
            rec["minflt"] = sum(x[3] - pt[k][3] for k, x in t.items() if k in pt)
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            pv, pt, pc, pb, pio = v, t, c, b, io


if __name__ == "__main__":
    main()
