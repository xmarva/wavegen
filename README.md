# Wavegrid

**A map of the whole field from scattered measurements, with an uncertainty at every point.** Weather stations, GPS, gravity, soil samples, ocean drifters: a table with coordinates becomes a continuous field, its exact derivatives, a check on held-out points, and advice on where to measure next.

![Animated wind field of Storm Ciarán over Europe, reconstructed from 353 airports](docs/storm-wind.webp)

*Storm Ciarán, 2 November 2023, 06:00 UTC. The dots are 353 airports, and everything between them is computed. The map goes dark where the data say nothing.*

| | |
|:--:|:--:|
| ![Curl of the wind](docs/curl.jpg) | ![Sea-level pressure with isobars](docs/pressure.jpg) |
| **Curl of the wind.** Red turns counter-clockwise, blue clockwise. Values that cannot be told from zero stay pale. | **Sea-level pressure** from 351 airports, with isobars in hPa. |
| ![Gravity gradient of the Bushveld region](docs/gravity-gradient.jpg) | ![Uncertainty of GPS velocities around the Alps](docs/gps-uncertainty.jpg) |
| **Gravity gradient, Bushveld, South Africa.** 3877 ground measurements. Bright is steep. | **Uncertainty of crustal motion** from 186 GPS stations around the Alps. Bright is well known, dark is unknown. |

## Run it

Download [`wavegrid.html`](wavegrid.html) (on GitHub, use the "Download raw file" button) and open it with a double click. It is a single file you can simply send to a colleague. There is nothing to install, no server, and your data stay on your computer. Four real datasets are included; load your own from a CSV or paste from Excel.

![The Wavegrid page: map, model summary and check on held-out points](docs/app.jpg)

For notebooks and scripts there is a Python package that needs only numpy. From a clone of this repository:

```bash
pip install ./python
```

```python
import wavegrid as wg

field = wg.fit(lon, lat, pressure, geographic=True)
mean, sd = field.predict(lon_new, lat_new)           # value and standard deviation
gx, gx_sd = field.predict(lon_new, lat_new, "fx")    # exact derivative, per km
print(field.cross_validate("block"))                 # whole tiles held out

wind = wg.fit(lon, lat, u=u, v=v, geographic=True)   # vector field
curl, curl_sd = wind.predict(lon_new, lat_new, "curl")
```

From the command line, once installed:

```bash
python -m wavegrid data/storm_wind.csv --x lon --y lat --u u_ms --v v_ms --geo -o grid.csv
```

## What it does

- **Uncertainty everywhere.** Where there are no data the map fades instead of inventing a value.
- **Derivatives from formulas.** Gradient, curl, divergence and strain rate; the first three come with their own uncertainty. Curl and divergence that cannot be told from zero turn pale.
- **Vector fields with physics.** Wind, currents and crustal motion are split into rotational and divergent parts (Helmholtz). Incompressible flow has its own mode.
- **A check on held-out points** next to a thin-plate spline, inverse distance and nearest neighbour. If a simple method is more accurate, the page says so.
- **Where to measure next:** the five places that would cut the uncertainty of the whole map the most.
- **Suspicious measurements:** points that disagree with their neighbours by more than 3σ.
- **Resolution limit:** the size of detail the data can still tell apart.
- **For the paper:** a methods paragraph with your numbers, BibTeX, Python code, a PNG figure and a CSV grid.

## How accurate it is

Root-mean-square error with whole tiles of the map held out, the strictest of the available checks. The last column is the share of held-out points that fell inside the 90% interval.

| Data | Points | Wavegrid | Spline | Inverse distance | Nearest neighbour | 90% interval covered |
|---|--:|--:|--:|--:|--:|--:|
| Wind, m/s | 353 | **3.44** | 4.17 | 3.99 | 4.20 | 90% |
| Pressure, hPa | 351 | 2.14 | **1.94** | 3.34 | 3.98 | 87% |
| Alpine motion, mm/yr | 186 | 0.428 | 0.540 | **0.410** | 0.502 | 90% |
| Gravity, mGal | 3877 | 19.6 | **17.6** | 20.9 | 22.0 | 91% |

Wavegrid does not win everywhere. It is first or second each time, while the best simple method changes from dataset to dataset and you cannot know which in advance. Of these four, only Wavegrid reports an uncertainty.

## Built from waves

![The Bushveld gravity field assembled from long waves to short ones](docs/wave-by-wave.webp)

*The gravity field put together from its longest waves to its shortest. The slider on the page does the same with your data.*

This repository began as WaveGen, an experiment that drew MNIST digits out of sine waves: low frequencies give the shape, high ones the detail. It trained a network to do that, and the training was unstable. That code is kept in [`original/`](original/).

Wavegrid applies the same idea where it is exact. The field is a sum of sines, its covariance sets the prior strength of each wave, and the solution comes from linear algebra in seconds, with no training and no randomness.

## Method

- Gaussian process in a Hilbert-space basis: [Solin and Särkkä 2020](https://doi.org/10.1007/s11222-019-09886-w), with practical settings from [Riutort-Mayol et al. 2023](https://doi.org/10.1007/s11222-022-10167-2).
- Vector fields through a Helmholtz decomposition: [Berlinghieri et al. 2023](https://arxiv.org/abs/2302.10364).
- Correlation length, noise and smoothness are chosen by marginal likelihood: exact up to 500 observations, pooled over six blocks of the data beyond that.
- The number of waves is set so that what is left out is small against the noise. When the cap is reached, the remainder is added to the uncertainty.
- Geographic coordinates are mapped to a stereographic plane centred on the data.

## Limits

- The model expects the field to behave alike everywhere. It blurs sharp fronts, faults and coastlines.
- There is no time: all points are treated as simultaneous.
- Map scale is distorted by about 1% at 1300 km from the centre.
- Intervals do not include uncertainty in the hyperparameters themselves. With 30 points or fewer they are too narrow.
- Variance is underestimated near the edge of the area, by up to 3% in the corners.
- Noise is assumed Gaussian. A single gross outlier inflates its estimate: from 0.1 to 0.42 in a test with 200 points. The app lists such points, so remove the faulty ones and rebuild the field.
- Up to 50,000 points for values and 6,000 for vectors. In large sets fine detail is limited by a cap of 1500 waves, 1000 for vectors. At the limit the map takes about 10 seconds and all checks up to 30.
- In the CSV grid values are exact; for sets of up to about 1700 observations the standard deviations are interpolated, within 2%.

## Tests

```bash
node --test tests/
```

```bash
python tests/test_python.py
```

The tests compare the wave basis with the exact covariance, derivatives with finite differences, fast cross-validation with direct refitting, and the Python version with the browser version. Accuracy and interval coverage are checked on all four datasets.

The page source is in `app/`. After changing it, rebuild the single file:

```bash
node scripts/build.js
```

## Data

| File | Source | Terms |
|---|---|---|
| `storm_wind`, `storm_pressure` | METAR, 2 November 2023, 06:00 UTC, [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/) | credit the source |
| `alps_gps` | [Sánchez et al. 2018](https://doi.org/10.1594/PANGAEA.886889), prepared by [Fatiando](https://doi.org/10.5281/zenodo.5879163) | CC BY |
| `bushveld_gravity` | NOAA NCEI, prepared by [Fatiando](https://doi.org/10.5281/zenodo.6511942) | CC BY |
| `app/basemap.js` | [Natural Earth](https://www.naturalearthdata.com/) | public domain |

Airports above 500 m are left out, because reduction to sea level is unreliable there. The files are built by the scripts in `scripts/`.
