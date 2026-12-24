"""Turn the three raw public downloads into the small CSV files in data/ and app/data.js.

    python scripts/prepare_data.py RAW_DIR

RAW_DIR holds: asos_*.csv (Iowa Environmental Mesonet, METAR reports 2023-11-02 05:30-06:30 UTC),
alps-gps-velocity.csv.xz (doi:10.5281/zenodo.5879163), bushveld-gravity.csv.xz (doi:10.5281/zenodo.6511942).
Standard library only.
"""
import csv, glob, io, json, lzma, math, os, sys
from datetime import datetime

raw, root = sys.argv[1], os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def write(name, header, rows):
    with open(os.path.join(root, "data", name + ".csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    print(f"{name}: {len(rows)} rows")


# Storm Ciaran: the report closest to 06:00 UTC from every airport
t0, best = datetime(2023, 11, 2, 6), {}
for path in sorted(glob.glob(os.path.join(raw, "asos_*.csv"))):
    for r in csv.DictReader(open(path)):
        dt = abs((datetime.strptime(r["valid"], "%Y-%m-%d %H:%M") - t0).total_seconds())
        lon, lat = float(r["lon"]), float(r["lat"])
        if not (-11 <= lon <= 14 and 42.5 <= lat <= 60.5) or not r["elevation"] or float(r["elevation"]) > 500:
            continue  # sea-level reduction is unreliable at mountain airfields
        if r["station"] not in best or dt < best[r["station"]][0]:
            best[r["station"]] = (dt, r)
obs = [b[1] for _, b in sorted(best.items())]
write("storm_pressure", ["station", "lon", "lat", "pressure_hPa"],
      [[r["station"], r["lon"], r["lat"], f"{float(r['alti']) * 33.863886:.1f}"] for r in obs if r["alti"]])
wind = []
for r in obs:
    if not r["sknt"] or not r["drct"]:
        continue  # calm or variable direction gives no vector
    s, d = float(r["sknt"]) * 0.514444, math.radians(float(r["drct"]))
    wind.append([r["station"], r["lon"], r["lat"], f"{-s * math.sin(d):.2f}", f"{-s * math.cos(d):.2f}"])
write("storm_wind", ["station", "lon", "lat", "u_ms", "v_ms"], wind)


def xz(name):
    return list(csv.DictReader(io.TextIOWrapper(lzma.open(os.path.join(raw, name)))))


write("alps_gps", ["station", "lon", "lat", "ve_mm_yr", "vn_mm_yr", "ve_err", "vn_err"],
      [[r["station_id"], f"{float(r['longitude']):.4f}", f"{float(r['latitude']):.4f}", r["velocity_east_mmyr"],
        r["velocity_north_mmyr"], r["velocity_east_error_mmyr"], r["velocity_north_error_mmyr"]] for r in xz("alps-gps-velocity.csv.xz")])
write("bushveld_gravity", ["lon", "lat", "bouguer_mGal"],
      [[f"{float(r['longitude']):.4f}", f"{float(r['latitude']):.4f}", f"{float(r['gravity_bouguer_mgal']):.2f}"] for r in xz("bushveld-gravity.csv.xz")])

files = {n: open(os.path.join(root, "data", n + ".csv")).read() for n in ["storm_wind", "storm_pressure", "alps_gps", "bushveld_gravity"]}
with open(os.path.join(root, "app", "data.js"), "w") as f:
    f.write("// Built by scripts/prepare_data.py from data/*.csv. Sources and licences: README.\nconst WG_DATA = " + json.dumps(files, indent=0) + ";\n")
