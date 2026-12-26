import json
import sys
from decimal import Decimal
from pathlib import Path

THRESHOLD = 8


def medians(root, label):
    results = {}
    for path in root.rglob(f"{label}/estimates.json"):
        name = json.loads(path.with_name("benchmark.json").read_text())["full_id"]
        estimates = json.loads(path.read_text(), parse_float=Decimal)
        results[name] = estimates["median"]["point_estimate"]
    return results


root = Path(sys.argv[1])
base = medians(root, "base")
head = medians(root, "head")
if not base.keys() & head.keys():
    sys.exit("No matching Criterion benchmarks to compare")

print(f"## Criterion medians (regression threshold: >{THRESHOLD}%)\n")
print("| Benchmark | Base (ns) | Head (ns) | Change |")
print("| --- | ---: | ---: | ---: |")
regressions = []
for name in sorted(base.keys() | head.keys()):
    if name not in base or name not in head:
        status = "Added" if name in head else "Removed"
        print(f"| `{name}` | — | — | {status} |")
        continue

    before, after = base[name], head[name]
    change = (after - before) * 100 / before
    status = f"{change:+.2f}%"
    if change > THRESHOLD:
        regressions.append(name)
        status = f"**{status} regression**"
    print(f"| `{name}` | {before:.2f} | {after:.2f} | {status} |")

if regressions:
    sys.exit("Benchmark regressions: " + ", ".join(regressions))
