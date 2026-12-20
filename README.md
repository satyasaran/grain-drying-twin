# Digital twin of rice-grain drying

A web app that predicts the internal **temperature** and **moisture** fields of a rice kernel during convective
drying, for any grain size, drying-air condition and initial moisture distribution inside the trained range.
The core is a data-free hybrid physics-informed DeepONet (PI-DeepONet): an analytic reference computed for each
input plus a neural correction trained only on the residuals of the coupled heat and mass transfer equations.

![screenshot](docs/screenshot.png)

## What the app does

| Inputs (sidebar) | Range |
|---|---|
| Grain semi-axes a, b | 2.50–3.75 mm, 0.90–1.40 mm (b < a) |
| Drying-air temperature | 40–80 °C |
| Air velocity | 0.5–3.0 m/s |
| Relative humidity of the drying air | 5–40 % |
| Mean initial moisture | 0.25–0.45 kg/kg dry basis |
| Spatial initial moisture | uniform, Gaussian random field (std ≤ 0.03), or 81 uploaded sensor values |

Outputs: drying curves (mean moisture, mean temperature, drying rate), temperature and moisture maps at any time
from 0 to 20 min, profiles along both axes, time to reach a storage target, share of the cross-section still wetter
than the target, steepest internal moisture gradient, CSV/NPZ downloads, and an optional comparison with the finite
element (FEM) reference solution for the same inputs.

The **Energy & carbon footprint** tab has two parts:

1. *Drying energy and CO₂ of the process*: water removed, heat taken up by the grain (evaporation plus heating),
   heat supplied by the dryer for a chosen thermal efficiency, CO₂ for a chosen heat source and emission factor, and
   specific energy per kg of water, for a batch of wet paddy treated as a thin layer.
2. *Computing footprint*: one-off training energy and CO₂ (from the model metadata) against the energy of each twin
   prediction and each FEM solution, measured on the server, with the break-even number of predictions.

## Repository layout

```
app.py                     Streamlit user interface
twin/prediction.py         model architecture, closures, analytic reference, prediction
twin/reference.py          FEM reference solver (same equations, same mesh)
model/*.eqx, *_meta.json   trained weights and metadata (tag T1200_hybrid_twin8)
assets/                    overview figure and the panels cropped from it
requirements.txt           pinned dependencies (tested with Python 3.13)
.streamlit/config.toml     theme and server settings
```

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. The first prediction compiles the network (a few seconds); later ones take
well under a second on a laptop CPU.

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository and push this folder to it:
   ```bash
   git init && git add . && git commit -m "Grain drying digital twin"
   git branch -M main
   git remote add origin https://github.com/<your-account>/grain-drying-twin.git
   git push -u origin main
   ```
2. Go to https://share.streamlit.io, sign in with GitHub and click **Create app** → **Deploy a public app from
   GitHub** (wording may differ slightly).
3. Choose the repository, branch `main` and main file `app.py`.
4. Under **Advanced settings**, select **Python 3.13** (the version the pinned requirements were tested with).
5. Click **Deploy**. The first build installs JAX and takes a few minutes.

The weights file is small (≈400 kB), so it is committed with the code; no Git LFS is needed.

## Updating the model

Copy a new `pideeponet_twin_<TAG>.eqx` and its `_meta.json` into `model/` and set `MODEL_TAG` in `app.py`.
`prediction.load` checks that the trunk features and the parameter count match the saved model. The slider ranges
are read from the metadata, so a model trained on a wider box widens the sliders automatically.

## Validity and limits

- Two-dimensional elliptical cross-section, constant drying conditions, uniform initial temperature of 27 °C,
  no shrinkage, drying time 0–20 min.
- Closures and material properties follow Liu et al. (2026), Int. J. Heat Fluid Flow 119, 110276.
- Against FEM, errors are typically below 0.5 % of the heating range for temperature and about 2–3 % of the drying
  range for moisture inside the box; they grow towards its corners (small grains with hot, dry air; cool or humid
  air). Use the *Check against FEM* tab to verify any input.
- The wet-area and gradient indicators are model outputs, not food-safety or quality certifications.

## Citation

