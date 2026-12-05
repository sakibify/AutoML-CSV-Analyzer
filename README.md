# AutoML CSV Analyzer

A full-stack **Automated Machine Learning (AutoML)** web application. Upload a single `.csv` file in the browser and the backend server automatically detects whether the problem is **Classification** or **Regression**, runs a leak-free `scikit-learn` preprocessing pipeline, trains and cross-validates multiple ML models (including XGBoost and LightGBM), tunes the top 2 candidates with `RandomizedSearchCV`, and renders an interactive leaderboard, charts, diagnostics, and feature importances.

> **Strict Server-Side Training:** The browser never trains models. The React frontend only previews CSV headers/rows, submits jobs, polls progress every 2 seconds, and renders results. All data preprocessing, cross-validation, and model training run on the FastAPI Python server.

---

## Architecture

```text
 Browser (React + Vite + TypeScript + Tailwind + Recharts + react-hook-form)
 +-------------------------------------------------------------------------+
 |  CSV Upload -> 5-Row Preview -> Progress -> Results -> Live Predict Form |
 +-------------------------------------------------------------------------+
        | 1. POST /api/jobs            ^ 4. GET /api/jobs/{id} (2s)   | 5. POST /api/jobs/{id}/predict
        v                              |                              v
 Backend Server (Python, FastAPI + Uvicorn)
 +-----------------------------------------------------------------------------------------+
 |  API Endpoints -> validates CSV & returns job_id immediately (202)                      |
 |        |                                                                                |
 |        v  2. Background Worker (ThreadPool, Celery-ready interface)                     |
 |  +-----------------------------------------------------------------------------------+  |
 |  | ML Pipeline (scikit-learn, XGBoost, LightGBM)                                     |  |
 |  |  a. Load CSV, sanitize filename, resolve target & detect problem type             |  |
 |  |  b. Stratified/random 80/20 split -> fit ColumnTransformer on train split only    |  |
 |  |  c. Train models + CV -> RandomizedSearchCV (n_iter=15) on top 2 -> evaluate      |  |
 |  |  d. Bundle unified Pipeline(preprocessor + model) without refitting on all data   |  |
 |  +-----------------------------------------------------------------------------------+  |
 |        |                                                                                |
 |        v  3. Persist status.json, result.json, model.joblib, schema.json, meta.json     |
 |              in data/jobs/<job_id>/ (signed with server HMAC)                           |
 |                                                                                         |
 |  Prediction Service: UUID4 check -> IP rate limit (60/min) -> LRU cache (8) / disk     |
 |                      -> schema.json validation -> 1-row DataFrame inference             |
 +-----------------------------------------------------------------------------------------+
```

---

## Project Structure

```text
AutoML-CSV-Analyzer/
├── backend/
│   ├── app/
│   │   ├── main.py                # FastAPI app factory, lifespan & CORS
│   │   ├── api/routes.py          # /api/jobs, /api/jobs/{id}, /api/health
│   │   ├── core/config.py         # Environment-driven limits & settings
│   │   └── services/
│   │       ├── detect.py          # CSV validation, target & problem type detection
│   │       ├── preprocess.py      # 80/20 split + leak-free ColumnTransformer pipeline
│   │       ├── train.py           # Modular model registry, CV, tuning & evaluation
│   │       ├── predict.py         # LRU-cached inference, schema validation & rate limiter
│   │       └── jobs.py            # Background JobManager, artifact signing & 24h cleanup
│   ├── tests/                     # Pytest unit, consistency, reload & security tests
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/                      # Vite + React + TypeScript + Tailwind + Recharts
│   ├── src/
│   │   ├── api/client.ts
│   │   ├── components/            # UploadPanel, ProgressPanel, ResultDashboard, PredictSection
│   │   ├── test/                  # Vitest component & UI copy/emoji audit tests
│   │   ├── types/automl.ts
│   │   └── utils/csvPreview.ts
│   ├── e2e/                       # Playwright real-browser E2E tests
│   ├── nginx.conf
│   └── Dockerfile
├── sample_data/
│   ├── iris_classification.csv    # 150-row multiclass classification dataset
│   └── diabetes_regression.csv    # 442-row continuous regression dataset
├── docker-compose.yml
└── README.md
```

---

## Quick Start

### Option 1: Run with Docker Compose (Recommended)

```bash
docker compose up --build
```

- **Frontend UI:** `http://localhost:5173`
- **Backend API & Docs:** `http://localhost:8000/docs`

### Option 2: Run Locally (Without Docker)

#### 1. Start the Backend (Python 3.11+)

**Windows (PowerShell):**
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

**macOS / Linux:**
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

#### 2. Start the Frontend (Node.js 20+)

```bash
cd frontend
npm install
npm run dev
```

Open **`http://127.0.0.1:5173`** in your browser. Vite automatically proxies `/api/*` requests to `http://127.0.0.1:8000`.

#### 3. Run Tests

```bash
# Backend (unit, schema, 20-row consistency, reload, traversal & rate-limit tests)
cd backend
pytest -v

# Frontend (Vitest component tests + zero-emoji/copy audit)
cd frontend
npm test

# Frontend real-browser E2E (Playwright)
npm run test:e2e
```

---

## API Documentation

### `POST /api/jobs`
Accepts a `multipart/form-data` upload, validates CSV structure immediately, queues background training, and returns HTTP `202 Accepted`.

- **Form fields:**
  - `file` *(required)*: `.csv` file up to `20 MB`, `>= 30` rows, `>= 2` columns.
  - `target_column` *(optional)*: Explicit target column name (defaults to auto-detect).
  - `f1_average` *(optional)*: `"weighted"` (default) or `"macro"` for classification ranking.
- **Response (`202`):**
  ```json
  { "job_id": "9f8c2b14-..." }
  ```

### `GET /api/jobs/{job_id}`
Polls job execution state (`queued`, `running`, `done`, `failed`), live progress message, and final result payload.

- **Response (`200`):**
  ```json
  {
    "job_id": "9f8c2b14-...",
    "status": "done",
    "progress": "Completed! Best model: Random Forest.",
    "error": null,
    "result": {
      "problem_type": "classification",
      "target_column": "species",
      "reasoning": "Target 'species' (auto-detected by matching common target name 'species') is non-numeric...",
      "dataset_info": {
        "rows": 150,
        "columns": 5,
        "analyzed_rows": 150,
        "feature_count_after_encoding": 4,
        "dropped_columns": []
      },
      "preprocessing_report": ["..."],
      "best_model": {
        "name": "Random Forest",
        "tuned": true,
        "metrics": { "accuracy": 0.9667, "f1": 0.9666, "precision": 0.9697, "recall": 0.9667, "roc_auc": 0.9967 }
      },
      "leaderboard": [
        {
          "model": "Random Forest",
          "metrics": { "accuracy": 0.9667, "f1": 0.9666 },
          "cv_score": 0.9583,
          "train_seconds": 1.42,
          "status": "ok",
          "tuned": true
        }
      ],
      "feature_importance": [{ "feature": "petal_length", "importance": 0.4412 }],
      "confusion_matrix": { "labels": ["setosa", "versicolor", "virginica"], "matrix": [[10,0,0],[0,9,1],[0,0,10]] },
      "predictions_sample": null,
      "warnings": []
    }
  }
  ```

### `GET /api/jobs/{job_id}/schema`
Returns the input feature schema (`schema.json`) generated from the training split for the completed job.

### `POST /api/jobs/{job_id}/predict`
Validates raw input feature values against `schema.json`, builds a single-row DataFrame in training column order, and runs inference through the persisted `model.joblib` pipeline (LRU-cached in memory, lazy-loaded from disk).

- **Request (`application/json`):**
  ```json
  {
    "values": {
      "sepal_length": 5.1,
      "sepal_width": 3.5,
      "petal_length": 1.4,
      "petal_width": 0.2
    }
  }
  ```
- **Classification Response (`200`):**
  ```json
  {
    "problem_type": "classification",
    "prediction": "setosa",
    "confidence": 0.992,
    "probabilities": [
      { "label": "setosa", "p": 0.992 },
      { "label": "versicolor", "p": 0.008 },
      { "label": "virginica", "p": 0.0 }
    ],
    "warnings": []
  }
  ```
- **Regression Response (`200`):**
  ```json
  {
    "problem_type": "regression",
    "prediction": 152.3841,
    "warnings": []
  }
  ```
- **Error Responses:** `404` (`JOB_NOT_FOUND` / `JOB_EXPIRED`), `409` (`JOB_NOT_READY`), `422` (`{"errors": {"Age": "Enter a number"}}`), `429` (`RATE_LIMITED`).

### `DELETE /api/jobs/{job_id}`
Cancels a queued or running job and marks it `failed` with `"Job was cancelled by user."`.

### `GET /api/health`
Returns service health and availability of optional gradient-boosting packages (`xgboost`, `lightgbm`).

---

## Configuration (Environment Variables)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173,...` | Comma-separated allowed frontend origins (`*` supported) |
| `MAX_UPLOAD_MB` | `20` | Maximum allowed CSV file size in MB |
| `MIN_ROWS` / `MIN_COLS` | `30` / `2` | Minimum dataset dimensions |
| `MAX_ROWS_SAMPLE` | `50000` | Stratified/random row sampling cap for large CSVs |
| `JOB_TIMEOUT_SECONDS` | `300` | Overall wall-clock timeout per job (5 minutes) |
| `MODEL_TIMEOUT_SECONDS` | `60` | Per-model timeout; exceeded models record `timed_out` |
| `JOB_RETENTION_HOURS` | `24` | Automatic deletion age for `data/jobs/<job_id>/` |
| `MODEL_CACHE_SIZE` | `8` | Max number of trained pipelines kept in the in-memory LRU cache |
| `PREDICT_RATE_LIMIT_PER_MINUTE` | `60` | Per-IP sliding-window `/predict` request limit per minute |
| `VITE_API_BASE_URL` | `""` | Frontend env var pointing to remote backend URL in production |

---

## How to Extend Models

Candidate models are registered in modular dictionaries in `backend/app/services/train.py` (`_build_classification_registry()` and `_build_regression_registry()`). To add a new estimator, add one `ModelSpec` entry:

```python
from sklearn.naive_bayes import GaussianNB

registry["Gaussian Naive Bayes"] = ModelSpec(
    name="Gaussian Naive Bayes",
    builder=lambda _ctx: GaussianNB(),
    param_distributions=lambda _ctx: {
        "var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6],
    },
)
```

It will automatically participate in cross-validation, timeout protection, top-2 `RandomizedSearchCV` tuning, test evaluation, feature importance extraction (falling back to permutation importance), and leaderboard ranking.

---

## Deployment Notes

- **Frontend (Vercel / Netlify):**
  - Deploy the `frontend/` directory with build command `npm run build` and output directory `dist`.
  - Set `VITE_API_BASE_URL=https://your-backend-service.onrender.com`.
- **Backend (Render / Railway / Fly.io / VPS):**
  - Deploy `backend/` using `backend/Dockerfile` or `uvicorn app.main:app --host 0.0.0.0 --port $PORT`.
  - Set `CORS_ORIGINS=https://your-frontend-domain.vercel.app`.
- **Resource & Free-Tier Considerations:**
  - Multi-model training (especially Random Forest, Extra Trees, XGBoost, LightGBM, and `RandomizedSearchCV`) is CPU- and RAM-intensive. Provision at least **2 GB RAM** on the backend instance for datasets near 50,000 rows.
  - Free container tiers on Render/Railway often **sleep after 15 minutes of inactivity**, throttle shared CPUs (making initial runs slower), and wipe ephemeral local storage (`data/jobs/`) on container restarts. For high-concurrency production workloads, attach a persistent volume and swap `ThreadPoolTaskBackend` in `backend/app/services/jobs.py` with a Celery + Redis worker implementation.
