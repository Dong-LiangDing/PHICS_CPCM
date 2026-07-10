# Deploy Guide

This folder is a self-contained deployment bundle for the PHICS web demo.

## Included

- Frontend pages
- Backend API server
- Forward model package in `forward_model`
- Local model weights in `forward_model/enhanced_models_output`
- Prediction-vs-actual CSV files
- A 16:9 backup page

## Main Files

- `index.html`: main page
- `index_16x9_backup.html`: 16:9 backup page
- `app.js`: frontend logic
- `styles.css`: main stylesheet
- `styles_16x9.css`: 16:9 stylesheet
- `server.py`: backend server
- `forward_model/`: forward model code and trained weights
- `inverse_design/`: inverse design logic

## Verified System And Versions

Verified on:

- Windows 10 10.0.19041
- CPython 3.7.6
- 64-bit

Dependency files included in this bundle:

- `requirements.txt`: minimal deployment dependencies
- `requirements_full_freeze.txt`: full exported environment snapshot
- `python_environment.txt`: Python and OS snapshot
- `SYSTEM_REQUIREMENTS.md`: deployment baseline and verified versions

Install minimal dependencies with:

```powershell
pip install -r requirements.txt
```

If you want to reproduce the current machine more closely, use `requirements_full_freeze.txt` selectively.

Create a conda environment with:

```powershell
conda env create -f environment.yml
conda activate phics-web-demo
```
## Start Locally

Open a terminal in this folder and run:

```powershell
cd e:\ddl-0817\new0219\interactive_prediction_web\deploy_bundle
python server.py
```

Then open:

```text
http://localhost:8000
```

## Windows Quick Start

You can also double-click:

- `start_local.bat`

## What Works In This Bundle

- Forward prediction
- Inverse design with NSGA-II
- Model summary
- Prediction-vs-actual charts
- 16:9 backup page

## Important Notes

- This bundle still requires the Python environment to have the needed packages installed.
- Typical required packages include `numpy`, `pandas`, `scikit-learn`, `joblib`, and `scipy`.
- Optional packages like `xgboost` or `lightgbm` are only needed if your current model stack expects them at runtime.

## Pages

Main page:

```text
http://localhost:8000
```

16:9 backup page:

```text
http://localhost:8000/index_16x9_backup.html
```

## Deploy Tips

- If deploying to another machine, copy this entire folder as-is.
- Keep the folder structure unchanged, especially `forward_model/enhanced_models_output`, `inverse_design`, and the CSV files.
- If you deploy behind a reverse proxy, preserve the local API routes under the same origin.

## Troubleshooting

### Server starts but prediction fails

Check that these exist inside this folder:

- `forward_model`
- `forward_model/enhanced_models_output`
- `inverse_design`
- `TC_pred_vs_actual.csv`
- `EC_pred_vs_actual.csv`
- `ITRm_pred_vs_actual.csv`
- `ITRf_pred_vs_actual.csv`
- `deltaH_pred_vs_actual.csv`

### Module import errors

Install the missing Python package in the environment used to launch `server.py`.

### Port 8000 is busy

Stop the conflicting process or edit `server.py` to change the port.




