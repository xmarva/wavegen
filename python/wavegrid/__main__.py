"""Command line: python -m wavegrid data.csv --x lon --y lat --z pressure --geo -o grid.csv"""
import argparse, csv, sys
import numpy as np
from . import fit

a = argparse.ArgumentParser(prog="wavegrid", description="Scattered measurements in a CSV -> regular grid with standard deviations.")
a.add_argument("csv")
a.add_argument("--x", required=True)
a.add_argument("--y", required=True)
a.add_argument("--z", help="value column (scalar field)")
a.add_argument("--u", help="first vector component (east)")
a.add_argument("--v", help="second vector component (north)")
a.add_argument("--err", help="column with standard errors")
a.add_argument("--geo", action="store_true", help="x and y are longitude and latitude")
a.add_argument("--kernel", default="auto", choices=["auto", "m32", "m52", "se"])
a.add_argument("--n", type=int, default=80, help="grid nodes along the longer side")
a.add_argument("-o", "--out", default="-")
o = a.parse_args()
if bool(o.z) == bool(o.u and o.v):
    a.error("give either --z, or both --u and --v")

names = [c for c in (o.x, o.y, o.z, o.u, o.v, o.err) if c]
with open(o.csv, newline="", encoding="utf-8-sig") as f:
    rows = []
    for r in csv.DictReader(f):
        try:
            rows.append([float(r[c]) for c in names])
        except ValueError:
            continue
d = dict(zip(names, np.array(rows).T))
field = fit(d[o.x], d[o.y], d[o.z] if o.z else None, u=d.get(o.u), v=d.get(o.v), err=d.get(o.err), geographic=o.geo, kernel=o.kernel)
x, y = d[o.x], d[o.y]
step = max(np.ptp(x), np.ptp(y)) / (o.n - 1)
X, Y = np.meshgrid(np.arange(x.min(), x.max() + step / 2, step), np.arange(y.min(), y.max() + step / 2, step))
ops = ["f", "fx", "fy"] if o.z else ["u", "v", "div", "curl"]
cols, head = [X, Y], [o.x, o.y]
for op in ops:
    m, s = field.predict(X, Y, op)
    if o.geo and op == "u":
        m, north = field.east_north(X, Y)
    if o.geo and op == "v":
        m = north
    cols += [m, s]
    head += [op, op + "_sd"]
out = sys.stdout if o.out == "-" else open(o.out, "w", newline="")
w = csv.writer(out)
w.writerow(head)
w.writerows([f"{v:.6g}" for v in r] for r in np.stack([c.ravel() for c in cols], 1))
cv = field.cross_validate("block")
r = field.report
print(f"{field.n} points, {r['waves']} waves, noise {r['noise']:.3g}; held-out blocks: RMSE {cv['rmse']:.3g}, 90% intervals cover {cv['cover90']:.0%}", file=sys.stderr)
