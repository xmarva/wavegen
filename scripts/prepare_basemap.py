"""Natural Earth 1:50m land and borders (public domain) -> compact app/basemap.js.

    python scripts/prepare_basemap.py RAW_DIR   # holds ne_50m_land.geojson, ne_50m_admin_0_boundary_lines_land.geojson
"""
import json, math, os, sys

raw, root = sys.argv[1], os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOL, SCALE = 0.02, 50  # degrees; stored to 1/50 degree


def simplify(p):  # Douglas-Peucker, iterative
    keep, stack = {0, len(p) - 1}, [(0, len(p) - 1)]
    while stack:
        a, b = stack.pop()
        (x0, y0), (x1, y1) = p[a], p[b]
        L, best, at = math.hypot(x1 - x0, y1 - y0), 0, None
        for i in range(a + 1, b):
            x, y = p[i]
            d = abs((x1 - x0) * (y0 - y) - (x0 - x) * (y1 - y0)) / L if L else math.hypot(x - x0, y - y0)
            if d > best:
                best, at = d, i
        if best > TOL:
            keep.add(at)
            stack += [(a, at), (at, b)]
    return [p[i] for i in sorted(keep)]


def encode(p):  # polyline encoding: zigzag varint deltas in printable characters
    out, px, py = [], 0, 0
    for x, y in p:
        x, y = round(x * SCALE), round(y * SCALE)
        for d in (x - px, y - py):
            v = d * 2 if d >= 0 else -d * 2 - 1
            while v >= 32:
                out.append(chr((v & 31 | 32) + 63))
                v >>= 5
            out.append(chr(v + 63))
        px, py = x, y
    return "".join(out)


def lines(path):
    with open(os.path.join(raw, path)) as f:
        for ft in json.load(f)["features"]:
            g = ft["geometry"]
            t, c = g["type"], g["coordinates"]
            yield from {"Polygon": lambda: c, "MultiPolygon": lambda: [r for q in c for r in q], "LineString": lambda: [c], "MultiLineString": lambda: c}[t]()


land = [encode(s) for s in (simplify([q[:2] for q in r]) for r in lines("ne_50m_land.geojson")) if len(s) > 3]
borders = [encode(simplify([q[:2] for q in r])) for r in lines("ne_50m_admin_0_boundary_lines_land.geojson")]
with open(os.path.join(root, "app", "basemap.js"), "w") as f:
    f.write("// Natural Earth 1:50m, public domain. Built by scripts/prepare_basemap.py\n")
    f.write("const WG_LAND = " + json.dumps(land, indent=0) + ";\nconst WG_BORDERS = " + json.dumps(borders, indent=0) + ";\n")
print(len(land), "rings", len(borders), "borders")
