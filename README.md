# Browser demo

A single page that runs the frozen model client-side. No server, no API key, nothing uploaded.

```bash
python -m http.server 8000      # from this directory, then open http://localhost:8000
```

`index.html` is the page. `models.json`, `pipeline.json` and `labels.json` are generated from the
frozen artifacts by `build_web_model.py`:

```bash
python build_web_model.py ../models/04_frozen ../models/04_frozen <permit-export.csv> .
```

Nothing in the export is rounded. LightGBM uses split thresholds as small as 1e-35, and rounding
those to a fixed number of decimals collapses them to zero, which silently changes which branch a
row takes — predictions drifted by 0.13 days before this was caught.

Verified against the Python originals: the tree walker agrees with LightGBM to 8.9e-16 over 1,500
predictions, the text pipeline agrees with scikit-learn to 1.1e-16, and the JavaScript reproduces
the Python exactly. `models/04_frozen/port_check_X.npy` and `port_check_z.csv` are the fixtures
for that check — 500 training rows and the model's output on them, drawn from training so the
test window stays untouched.
