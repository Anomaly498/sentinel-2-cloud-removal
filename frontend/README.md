# Sentinel-2 Cloud Removal and Reconstruction

A work-in-progress research project exploring cloud removal and reconstruction in Sentinel-2 satellite imagery using the pretrained **DSen2-CR no-SAR** model.

The project combines a Python inference and evaluation pipeline with a React dashboard hosted through Streamlit and a FastAPI backend.

> **Status: Development Preview**
>
> The local application supports the current inference and evaluation workflow. Visual reconstruction quality, geospatial visualization, deployment and other parts of the system still require further validation and development. This is not a finished scientific product.

## Current capabilities

- **13-band Sentinel-2 input:** Accepts 13 separate, ordered single-band GeoTIFF files.
- **Preprocessing:** Validates inputs, checks spatial alignment and prepares data for the DSen2-CR model.
- **Pretrained inference:** Runs the no-SAR DSen2-CR checkpoint through a PyTorch adapter.
- **Patch reconstruction:** Stitches predicted patches into a reconstructed image.
- **Geospatial output:** Supports writing reconstructed imagery as a GeoTIFF.
- **Evaluation:** Calculates image-quality metrics, including MAE, RMSE, PSNR and SSIM, with optional reference imagery and cloud masks.
- **Interactive interface:** Provides a React-based dashboard hosted through Streamlit.
- **API integration:** Uses FastAPI to expose the existing Python services to the frontend.

## Technology stack

| Layer | Technologies |
|---|---|
| Model inference | Python, PyTorch, h5py |
| Geospatial processing | Rasterio, NumPy |
| Backend API | FastAPI, Uvicorn |
| Frontend | React, Vite, JavaScript |
| Application host | Streamlit |
| Testing | pytest, httpx, Node.js tests |

## Project structure

```text
Sentinel2-Cloud-Removal/
├── app.py
├── checkpoints/
├── data/
├── docs/
├── frontend/
├── outputs/
├── scripts/
├── src/
│   ├── api/
│   ├── app_services/
│   ├── data/
│   ├── evaluation/
│   ├── inference/
│   ├── models/
│   ├── preprocessing/
│   └── utils/
├── static/
│   └── sentinel_dashboard/
├── tests/
├── requirements.txt
└── README.md
```

## Model and input requirements

The current inference adapter uses the pretrained DSen2-CR no-SAR model.

The expected optical band order is:

`B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12`

The preprocessing transform clips input values to `[0, 10000]`, converts them to `float32`, and divides by `2000`.

The default local checkpoint path is:

```text
checkpoints/model_noSARcarl.hdf5
```

**Model weights are not included in this repository.** You must obtain a compatible checkpoint and place it at the expected path, or configure the application to use another supported checkpoint.

The application also expects appropriately prepared and spatially aligned input rasters. Dataset files and local evaluation samples are not included.

## Local setup

### 1. Create and activate a Python environment

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Install frontend dependencies

```powershell
cd frontend
npm install
npm run build:streamlit
cd ..
```

The build generates the React bundle, CSS, bootstrap, fonts and licenses directly under `sentinel_2_cloud_removal/frontend/`. These package assets are discovered and served by Streamlit Components v2; the standalone Vite build remains separate.

### 3. Start the FastAPI backend

From the project root, open a terminal and run:

```powershell
$env:DSEN2_FRONTEND_ORIGIN = "http://localhost:8502,http://127.0.0.1:8502"
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

### 4. Start the Streamlit application

Open another terminal from the project root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502
```

Open:

```text
http://localhost:8502
```

The Streamlit application expects the FastAPI backend to be available at `http://127.0.0.1:8000/` by default.

## Testing

Run the Python test suite:

```powershell
python -m pytest -q
```

Run the frontend tests:

```powershell
cd frontend
npm test
```

## Current limitations and next steps

- The pretrained model checkpoint must be obtained separately.
- The project does not include the original dataset or local evaluation samples.
- The current application requires 13 separate, ordered single-band GeoTIFF inputs.
- Reconstruction visualization and scientific display settings still need further validation.
- The map overlay does not yet support every source CRS.
- The FastAPI service currently has no authentication or authorization. It is intended for local development and should not be exposed publicly as-is.
- Streamlit and FastAPI are separate services. A public deployment requires hosting and configuring the API independently, along with appropriate security and data-retention controls.
- Model performance requires further evaluation across more representative scenes and reliable reference data.

## Project direction

The goal is to develop a reproducible workflow for Sentinel-2 cloud removal, combining pretrained deep-learning inference, geospatial processing and quantitative evaluation in an accessible interface.

This repository is an evolving development project. Its results and limitations should be interpreted accordingly.
