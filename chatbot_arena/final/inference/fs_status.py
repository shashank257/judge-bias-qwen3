# Progress per block log: requests with a verdict, invalid (2 attempts, no verdict), error lines, truncated thinking.
import glob, json, os
for f in sorted(glob.glob(os.path.expanduser("~/fs/api/full_remote/*_log.jsonl"))):
    by, err, trunc = {}, 0, 0
    for l in open(f):
        x = json.loads(l)
        if x.get("error"): err += 1; continue
        by.setdefault(x["request_id"], []).append(x); trunc += bool(x.get("truncated_thinking"))
    done = sum(any(a["verdict"] for a in v) for v in by.values())
    inv = sum(len(v) >= 2 and not any(a["verdict"] for a in v) for v in by.values())
    print(f"{os.path.basename(f)[:-10]:22s} verdicts={done} invalid={inv} errors={err} truncated={trunc} mtime={os.path.getmtime(f):.0f}")
