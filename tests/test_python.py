"""The Python package and app/engine.js must give the same numbers. Run: python tests/test_python.py"""
import csv, json, os, subprocess, sys, unittest
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
import wavegrid as wg

JS = r"""
const E=require(process.argv[1]+'/app/engine.js'),fs=require('fs'),[,,name,ops]=process.argv;
const T=E.parseTable(fs.readFileSync(process.argv[1]+'/data/'+name+'.csv','utf8')),c=E.guessColumns(T),{data,proj}=E.toPlane(E.readColumns(T,c).table,true);
const M=E.fit(data),X=[],Y=[];for(let i=0;i<40;i++){const r=data.x.length*i/40|0;const q=proj.inv(data.x[r]+20,data.y[r]-15);X.push(q[0]);Y.push(q[1])}
const P=X.map((x,i)=>proj.fwd(x,Y[i])),out={X,Y,report:M.report,cv:{}};
for(const o of ops.split(',')){const r=E.predict(M,o,P.map(p=>p[0]),P.map(p=>p[1]));out[o]=[Array.from(r.mean),Array.from(r.sd)]}
for(const s of ['random','block']){const v=E.crossValidate(M,data,s);out.cv[s]=[v.rmse.wavegrid,v.cover90]}
console.log(JSON.stringify(out));
"""


def columns(name):
    with open(os.path.join(ROOT, "data", name + ".csv")) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k != "station"}


class Parity(unittest.TestCase):
    def check(self, name, ops, field, cv=("random", "block")):
        js = json.loads(subprocess.run(["node", "-e", JS, ROOT, name, ",".join(ops)], capture_output=True, text=True, check=True).stdout)
        for k in ("signal", "noise"):
            self.assertAlmostEqual(field.report[k] / js["report"][k], 1, 5)
        self.assertEqual(field.report["kernel"], js["report"]["kernel"])
        self.assertEqual(field.report["waves"], js["report"]["waves"])
        for op in ops:
            m, s = field.predict(js["X"], js["Y"], op)
            scale = np.ptp(js[op][0])
            np.testing.assert_allclose(m, js[op][0], atol=1e-5 * scale, rtol=0)
            np.testing.assert_allclose(s, js[op][1], rtol=1e-4)
        for s in cv:
            r = field.cross_validate(s)
            self.assertAlmostEqual(r["rmse"] / js["cv"][s][0], 1, 4)
            self.assertAlmostEqual(r["cover90"], js["cv"][s][1], 2)

    def test_pressure(self):
        d = columns("storm_pressure")
        self.check("storm_pressure", ["f", "fx", "fy"], wg.fit(d["lon"], d["lat"], d["pressure_hPa"], geographic=True))

    def test_wind(self):
        d = columns("storm_wind")
        f = wg.fit(d["lon"], d["lat"], u=d["u_ms"], v=d["v_ms"], geographic=True)
        self.check("storm_wind", ["u", "v", "div", "curl", "exy"], f)
        e, n = f.east_north(d["lon"], d["lat"])
        self.assertLess(np.sqrt(np.mean((e - d["u_ms"]) ** 2)), 2.5)
        self.assertLess(np.sqrt(np.mean((n - d["v_ms"]) ** 2)), 2.5)

    def test_gps_with_errors(self):
        d = columns("alps_gps")
        self.check("alps_gps", ["u", "div"], wg.fit(d["lon"], d["lat"], u=d["ve_mm_yr"], v=d["vn_mm_yr"], err=d["ve_err"], err_v=d["vn_err"], geographic=True))


if __name__ == "__main__":
    unittest.main()
