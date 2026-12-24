// Built by scripts/make_presets.js
const WG_PRESETS = {
 "storm_wind": {
  "lpsi": 0.4850817461662871,
  "lphi": 0.431442356092414,
  "share": 0.2592711073226622,
  "rho": 0.1202285443347454,
  "kernel": "m52",
  "sf2": 0.9406851929644603,
  "nll": 1117.7478236944235,
  "mode": "helmholtz",
  "exact": false,
  "tried": [
   {
    "kernel": "m52",
    "f": 1127.094370275462
   },
   {
    "kernel": "se",
    "f": 1283.9757937024644
   }
  ]
 },
 "storm_pressure": {
  "lx": 0.6274148792312466,
  "ly": 0.6264416684311177,
  "rho": 0.0019316001523329905,
  "kernel": "m32",
  "sf2": 0.6247266233706078,
  "nll": -397.0936954975805,
  "mode": "scalar",
  "exact": true,
  "tried": [
   {
    "kernel": "m32",
    "f": -395.2500414565515
   },
   {
    "kernel": "m52",
    "f": -377.25138285361345
   },
   {
    "kernel": "se",
    "f": -319.21154128869176
   }
  ]
 },
 "alps_gps": {
  "lpsi": 0.28953007421639243,
  "lphi": 0.5477492982031754,
  "share": 0.40136275341372696,
  "rho": 0.35139372454177054,
  "kernel": "m52",
  "sf2": 1.0926297039708994,
  "nll": 368.90701791353536,
  "mode": "helmholtz",
  "exact": true,
  "tried": [
   {
    "kernel": "m52",
    "f": 390.70644132070083
   },
   {
    "kernel": "se",
    "f": 417.03010667309843
   }
  ]
 },
 "bushveld_gravity": {
  "lx": 0.1324983902831258,
  "ly": 0.14148181146897992,
  "rho": 0.014921435698206304,
  "kernel": "m32",
  "sf2": 1.5692285886624313,
  "nll": 444.7300395457253,
  "mode": "scalar",
  "exact": false,
  "tried": [
   {
    "kernel": "m32",
    "f": 544.1948231937934
   },
   {
    "kernel": "m52",
    "f": 604.3852150678745
   },
   {
    "kernel": "se",
    "f": 678.6050786531521
   }
  ]
 }
};
if (typeof module !== "undefined") module.exports = WG_PRESETS;
