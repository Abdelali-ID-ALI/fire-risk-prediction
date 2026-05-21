# 🔥 Fire Risk Prediction Using Satellite Time Series

> **Binary classification of wildfire risk 1 day ahead using multi-source satellite and weather data.**  
> Architecture: Multi-source Data Fusion → Hybrid TCN + Bi-LSTM with Focal Loss

---

## Overview

This project builds an end-to-end deep learning pipeline to predict wildfire occurrence
using three real-world data sources fused at a 0.1° spatial grid resolution.

```
NASA FIRMS ──┐
NOAA NCEI  ──┼──► Data Fusion ──► Feature Engineering ──► Hybrid Model ──► Evaluation
MODIS NDVI ──┘
```

**Results (Morocco, 2022–2023):**
| Metric | Value |
|--------|-------|
| ROC-AUC | 0.789 |
| Average Precision | 0.092 |
| Best Fire F1 | 0.207 @ thresh=0.43 |
| Fire Recall | 0.26 |

---

## Data Sources

| Source | What | API |
|--------|------|-----|
| [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/api/) | Active fire detections (FRP, brightness, confidence) | Free key |
| [NOAA NCEI](https://www.ncdc.noaa.gov/cdo-web/token) | Daily weather (Tmax, Tmin, precip, wind, humidity) | Free token |
| [Google Earth Engine](https://signup.earthengine.google.com/) | MODIS MOD13A2 NDVI/EVI (16-day → daily) | Free (research) |

---

## Architecture

```
Input (B, 30 days, 35 features)
        │
   ┌────▼────┐
   │  TCN    │  Dilated causal convolutions
   │ Stack   │  Receptive field: 1, 2, 4, 8 days
   └────┬────┘
        │
   ┌────▼────┐
   │ Bi-LSTM │  2 layers, bidirectional
   │ + Attn  │  Temporal attention pooling
   └────┬────┘
        │
   LayerNorm
        │
   ┌────▼────┐
   │  Head   │  Linear(192→64→16→1)
   └────┬────┘
        │
    Raw Logit → sigmoid → Fire Probability
```

**Why Hybrid TCN + Bi-LSTM?**
- TCN: captures local weather patterns (3–14 day windows) in parallel (fast)
- Bi-LSTM: models long-range seasonal dependencies and drought cycles
- Focal Loss: handles 144:1 class imbalance without saturating logits

---

## Repository Structure

```
fire-risk-prediction/
│
├── fire_risk_prediction.ipynb   # Main Colab notebook (all sections)
├── README.md
├── requirements.txt
└── outputs/                     # Generated at runtime
    ├── best_model.pt
    ├── fire_model_v4_checkpoint.pt
    ├── scaler.pkl
    └── error_analysis_v4.png
```

---

## Quick Start

### 1. Get API Keys
- **NASA FIRMS**: https://firms.modaps.eosdis.nasa.gov/api/  
- **NOAA NCEI**: https://www.ncdc.noaa.gov/cdo-web/token  
- **Google Earth Engine**: https://signup.earthengine.google.com/

### 2. Open in Colab
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/fire-risk-prediction/blob/main/fire_risk_prediction.ipynb)

### 3. Configure credentials
In **Section 1** of the notebook:
```python
FIRMS_MAP_KEY = "your_firms_key"
NOAA_TOKEN    = "your_noaa_token"
GEE_PROJECT   = "your-gee-project-id"
```

### 4. Run all cells (Runtime → Run all)

---

## Feature Engineering

| Feature | Description |
|---------|-------------|
| `fire_rolling_3/7/14d` | Rolling mean of fire detections |
| `frp_rolling_7d` | Rolling mean of Fire Radiative Power |
| `drought_idx` | 14-day precip deficit + temperature |
| `dryness_idx` | VPD × (1 − NDVI) — fuel moisture proxy |
| `wind_vpd_interaction` | Wind speed × VPD — fire spread potential |
| `ndvi_trend_7d` | 7-day NDVI slope — vegetation drying signal |
| `doy_sin/cos` | Cyclical day-of-year encoding |
| `*_lag1/7/14` | Lagged features (past only — no leakage) |

---

## Leakage Prevention

- **Geographic split**: train/val/test use disjoint location IDs
- **Forward-fill only**: no `bfill` on features (no future data)
- **Target shift**: `fire_detected` shifted by `-1` day (predict tomorrow)
- **Augmentation**: Gaussian noise on training sequences only

---

## Requirements

```
torch>=2.0.0
earthengine-api
pandas numpy scikit-learn
matplotlib seaborn
requests tqdm joblib
```

---

## Limitations

- Fire ratio 144:1 inherent to Morocco 2022–2023 data (low fire density region)
- AP=0.092 reflects data scarcity, not a model bug
- Extending to Maghreb region or 4+ years would improve minority class signal

---

## References

- Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017
- Bai et al., "An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling", 2018
- NASA FIRMS VIIRS SNPP Standard Processing (SP) — 375m resolution
