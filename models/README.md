# Trained model

`v21_champion_train2001_2019.joblib` (26 MB) is the deployment bundle, trained on 2001–2019.

| Key | Contents |
|---|---|
| `champion`, `label` | `random_forest`: the cross-validation champion |
| `models` | Random Forest members (3 seeds) |
| `xgboost` | XGBoost members (5 seeds): cross-check model, used for SHAP in the dashboard |
| `lin_base` | Stage-1 per-crop ridge coefficients (two-stage design) |
| `features` | The 36 feature names, in order |
| `te_maps`, `te_gmean` | Target encodings fitted on 2001–2019 |
| `conformal_q_scaled` | Per-crop 90% conformal quantiles (interval = prediction ± q × unit spread) |
| `tag` | Pipeline version `8e7a2607` |

```python
import joblib, sys
sys.path.insert(0, "src")
from v2_common import predict_bundle

bundle = joblib.load("models/v21_champion_train2001_2019.joblib")
yhat = predict_bundle(bundle, frame)   # frame: rows with the feature columns (see examples/quickstart.py)
```

The published **test scores** come from the same pipeline trained on 2001–2015 only. Rebuild that bundle
with `python src/v2_experiments.py`.

The deep-learning model (GRU + embeddings) is not shipped. Retrain it with
`python src/v2_deep_learning.py 30` (needs PyTorch; a CUDA GPU is recommended).
