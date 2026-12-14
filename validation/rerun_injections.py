"""Rerun the injection-recovery grid in parallel (one process per exposure/width).
    python validation/rerun_injections.py OUTDIR [NPROC]"""
import os, sys, warnings, multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
D = os.path.abspath(os.path.join(HERE, "..", ".."))
TASKS = [(f"{D}/{s}.h5", e, sig) for s, es in [("20240302v008", [1]), ("20240302v021", [1]), ("20240304v020", [1, 2, 3])]
         for e in es for sig in (1.0, 4.0)]

def work(i):
    warnings.simplefilter("ignore")
    from injection_recovery import run_tasks
    path, e, sig = TASKS[i]
    run_tasks([TASKS[i]], f"{OUT}/inj_{os.path.basename(path)[:-3]}_e{e}_s{int(sig)}.csv", seed=100 + i, partial=True)
    return i

if __name__ == "__main__":
    OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
    with mp.Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as pool:
        for i in pool.imap_unordered(work, range(len(TASKS))):
            print("done", TASKS[i], flush=True)
