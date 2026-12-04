# Antigravity master prompt: AutoML CSV Analyzer website

Copy everything below the line and paste it into Antigravity.

---

## Role
You are a senior full-stack and ML engineer. Build a complete, runnable web application called **AutoML CSV Analyzer**. Work in a new project folder. Plan first (create an implementation plan and task list), then build, then run and test everything yourself before finishing.

## Product goal
A user uploads one CSV file in the browser. The system must:
1. Detect whether the dataset is a **classification** or **regression** problem.
2. Preprocess the data automatically.
3. Split into train and test sets.
4. Train several suitable ML models.
5. Pick the best model by test performance.
6. Show on the website: the detected problem type, the target column used, the best model name, its metric values, and a leaderboard of all models tried.

## Architecture diagram (follow this exactly)
```
 Browser (React frontend, runs only in the user's browser)
 +----------------------------------+
 |  CSV upload box  ->  Result page |
 +----------------------------------+
        | 1. POST /api/jobs (CSV)          ^ 4. GET /api/jobs/{id} (poll every 2s)
        v                                  |
 Backend server (Python, FastAPI + Uvicorn)
 +-----------------------------------------------------------------------+
 |  API endpoints  ->  returns job_id immediately                        |
 |        |                                                              |
 |        v  2. background worker (thread/process pool, Celery-ready)    |
 |  +-----------------------------------------------------------------+  |
 |  | ML pipeline (scikit-learn, XGBoost, LightGBM)                   |  |
 |  |  a. Load CSV and detect target column                           |  |
 |  |  b. Detect problem type: classification or regression           |  |
 |  |  c. Train/test split (80/20)                                    |  |
 |  |  d. Preprocess (fit on train only)                              |  |
 |  |  e. Train all models for that problem type                      |  |
 |  |  f. Evaluate on test set, rank, select best model               |  |
 |  +-----------------------------------------------------------------+  |
 |        |                                                              |
 |        v  3. save result.json in data/jobs/<job_id>/                  |
 +-----------------------------------------------------------------------+
 Result shown to user: problem type, best model name, metric value,
 leaderboard, feature importance.
```

Mermaid version of the same flow:
```mermaid
flowchart LR
  U[Browser: CSV upload] -->|POST /api/jobs| A[FastAPI endpoint]
  A -->|job_id| U
  A --> W[Background worker]
  W --> P[ML pipeline: detect type, split, preprocess, train, evaluate]
  P --> R[(result.json)]
  U -->|poll GET /api/jobs/id| A
  A -->|status and result| U
```

Important: the browser never trains models. All preprocessing and training happen on the backend server, not in Google Colab and not in the frontend.

## Architecture (strict)
- **Frontend**: React + Vite + TypeScript, Tailwind CSS. Runs in the browser only. It never trains models; it only uploads the file and renders results.
- **Backend**: Python 3.11, FastAPI, Uvicorn. All preprocessing, training and evaluation run here, on the server, using scikit-learn (plus XGBoost and LightGBM if they install cleanly; otherwise skip them gracefully).
- **Long jobs**: training must not block the request. Use a job model: `POST /api/jobs` accepts the CSV and returns `job_id` immediately; training runs in a background worker (FastAPI BackgroundTasks or a ThreadPool/ProcessPool is enough for v1, structured so Celery/Redis can replace it later); `GET /api/jobs/{job_id}` returns status (`queued`, `running`, `done`, `failed`), progress message and, when done, the result. The frontend polls every 2 seconds.
- Store uploaded files and results in a local `data/jobs/<job_id>/` folder. Delete jobs older than 24 hours.
- Docker: provide a `Dockerfile` for the backend and a `docker-compose.yml` that runs backend and frontend together.
- Add CORS config via environment variable.

## Limits and safety
- Max upload size 20 MB (configurable). Accept only `.csv`. Reject empty files, files with fewer than 30 rows or fewer than 2 columns, with a clear error message.
- Cap training time: overall job timeout 5 minutes, per-model timeout 60 seconds. If a model times out, skip it and record it in the leaderboard as `timed_out`.
- If the dataset has more than 50,000 rows, train on a stratified/random sample of 50,000 and tell the user.
- Never execute any content from the CSV. Sanitize the filename. Do not log raw data.

## Target column and problem type detection
1. Ask the user optionally to pick the target column in the UI after upload (dropdown with all columns). Default: auto-detect.
2. Auto-detect rule: use the last column as target unless a column is named like `target`, `label`, `class`, `y`, `output`, `price`, `salary`, `survived`, etc. (case-insensitive); in that case use it.
3. Problem type rule on the target column:
   - non-numeric (object/bool/category) -> classification
   - numeric with integer-like values and unique count <= 20 AND unique ratio < 5% of rows -> classification
   - otherwise numeric -> regression
4. Return the reasoning text (for example: "Target 'Survived' has 2 unique integer values, so classification") and show it in the UI.
5. Drop rows where target is missing. Drop ID-like columns (unique value for every row, or name like `id`, `index`, `uuid`).

## Preprocessing (use sklearn Pipeline + ColumnTransformer, fit on train only to avoid leakage)
- Split data **before** fitting any imputer, scaler or encoder.
- Numeric columns: median imputation, StandardScaler.
- Low-cardinality categorical (<= 15 unique): most-frequent imputation, OneHotEncoder(handle_unknown="ignore").
- High-cardinality categorical (> 15 unique): OrdinalEncoder with unknown handling, or frequency encoding.
- Datetime-like columns: parse and extract year, month, day, weekday; drop the original.
- Drop columns with more than 60% missing values. Drop constant columns.
- Handle infinite values. Cap outliers with IQR winsorizing for regression only.
- Classification: encode target with LabelEncoder; if class imbalance is strong (minority < 10%), use `class_weight="balanced"` where supported and report it.
- Record a preprocessing report (columns dropped and why, imputations done, encodings used) and return it in the result.

## Train/test split
- 80/20 split, `random_state=42`.
- Classification: stratified split (fall back to non-stratified if a class has fewer than 2 samples).
- Also run 5-fold cross-validation on the training set for the leaderboard (3-fold if rows < 1000).

## Models
Classification: Logistic Regression, Random Forest, Gradient Boosting, Extra Trees, KNN, Decision Tree, Linear SVM (or SVC on small data), XGBoost, LightGBM (optional).
Regression: Linear Regression, Ridge, Lasso, Random Forest Regressor, Gradient Boosting Regressor, Extra Trees Regressor, KNN Regressor, Decision Tree Regressor, XGBoost, LightGBM (optional).
Run each model with sensible default hyperparameters. After ranking, run a small `RandomizedSearchCV` (n_iter 15) on only the top 2 models and re-evaluate. Keep the code modular so models are registered in a dict and easy to extend.

## Metrics and best model selection
- Classification: accuracy, weighted F1, precision, recall, ROC-AUC (when applicable). **Rank by weighted F1** (macro F1 if the user chose it).
- Regression: R2, RMSE, MAE. **Rank by R2** (tie-break by lower RMSE).
- Report metrics on the **test set**, plus mean CV score and training time per model.
- Best model = top of the ranking. Also return feature importances (top 10) when the model supports it, and a confusion matrix (classification) or predicted-vs-actual sample (regression).
- Warn the user if the best score looks suspiciously perfect (>0.99), since this often means target leakage.

## API contract
- `POST /api/jobs` (multipart: `file`, optional `target_column`) -> `{ "job_id": "..." }`
- `GET /api/jobs/{job_id}` -> `{ "status": "...", "progress": "...", "result": {...} | null, "error": "..." | null }`
- `GET /api/health`
- Result JSON shape:
```json
{
  "problem_type": "classification",
  "target_column": "Survived",
  "reasoning": "...",
  "dataset_info": {"rows": 891, "columns": 12, "dropped_columns": []},
  "preprocessing_report": ["..."],
  "best_model": {"name": "Random Forest", "metrics": {"accuracy": 0.83, "f1": 0.82}},
  "leaderboard": [{"model": "...", "metrics": {}, "cv_score": 0.0, "train_seconds": 0.0, "status": "ok"}],
  "feature_importance": [{"feature": "...", "importance": 0.0}],
  "warnings": []
}
```

## Frontend requirements
- Clean, modern, responsive single page. Drag-and-drop CSV upload box with file name, size and a short data preview (first 5 rows) shown before submission.
- Optional target column dropdown.
- A progress state with the live progress message while the job runs; a cancel/reset button.
- Result view: a prominent card for problem type (badge: Classification or Regression), a prominent card for best model name and its main metric value, a leaderboard table (sortable), a bar chart comparing models (Recharts), feature importance chart, and the preprocessing report in a collapsible section.
- Friendly error states (bad file, timeout, server error). Dark mode support.

## Project structure
```
automl-analyzer/
  backend/
    app/main.py, api/, core/config.py, services/(detect.py, preprocess.py, train.py, jobs.py)
    tests/
    requirements.txt, Dockerfile
  frontend/ (Vite React TS app)
  docker-compose.yml
  README.md
  sample_data/ (iris classification csv, a regression csv such as diabetes/housing)
```

## Testing and verification (required before you say you are done)
1. Write pytest tests for: problem type detection (binary, multiclass, regression, numeric-coded classes, missing target), preprocessing with missing values and categoricals, and an end-to-end job on both sample CSVs.
2. Start the backend and frontend, upload both sample CSVs through the real UI in the browser, and confirm the result page shows the correct problem type, best model and metrics. Take screenshots as artifacts.
3. Test error cases: empty file, non-CSV, one-column CSV, file over the size limit.
4. Fix every failure you find, then re-run.

## Deliverables
- Working app runnable with `docker compose up` and also with documented local commands.
- README with architecture diagram (text), setup, API docs, how to extend models, and deployment notes (frontend on Vercel/Netlify, backend on Render/Railway/VPS; mention that heavy training needs a server with enough RAM and that free tiers can be slow or sleep).
- A short final summary of what was built, what was tested, and known limitations.

## Working rules
- Do not use fake or hard-coded results anywhere; all numbers must come from real training.
- Keep code typed, commented where non-obvious, and free of unused files.
- Ask me only if something is truly blocking; otherwise make a reasonable choice and note it in the README.
