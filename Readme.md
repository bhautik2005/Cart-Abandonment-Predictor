# Cart Abandonment Predictor

End-to-end, modular machine learning pipeline that predicts the likelihood that a shopping session will be abandoned (items added to cart but never purchased). Built on the Kaggle **ecommerce-behavior-data-from-multi-category-store** clickstream dataset, featuring a FastAPI real-time backend and an interactive Streamlit customer retention dashboard.

---

## 🖥️ Dashboard Interface

Here are the screenshots of the Customer Retention Dashboard and predictions:

### 1. Main Dashboard View
![Dashboard Main View](app_img/Screenshot%202026-06-18%20173544.png)

### 2. Predictions & Simulation View
![Dashboard Predictions](app_img/Screenshot%202026-06-18%20173602.png)

### 3. Active Session Analysis
![Active Session Analysis](app_img/Screenshot%202026-06-18%20173615.png)

### 4. Overridden Sessions & Retention Triggers
![Interventions Stream](app_img/Screenshot%202026-06-18%20173748.png)

---

## 🔄 Project Workflow
The system is divided into modular stages orchestrating the data processing, model training, and web serving:

```mermaid
graph TD
    A[Raw CSV Ingestion] --> B[Data Cleaning & Deduplication]
    B --> C[Session-Aware Split]
    C --> D[Feature Engineering]
    D --> E[Model Grid Search & Comparison]
    E --> F[Export Best Model]
    F --> G[FastAPI Serving App]
    G --> H[Streamlit Dashboard Interface]
```

1. **Data Pipeline**: Chunked, memory-efficient loading of multi-GB CSVs with custom pandas configurations to disable PyArrow string storage (avoiding allocator OOMs and slow shuffles).
2. **Baseline EDA & Cleaning**: Auto-calculates data shape, duplicate rows, and column cardinality. Drops exact event duplicates, drops missing sessions, fills missing values with `'unknown'`, and validates event types.
3. **Session-Aware Split**: Splitting is done strictly on unique `user_session` IDs (not random rows) to prevent data leakage between train/test splits.
4. **Feature Engineering**: Aggregates row-level events into one row per session (views, carts, duration, engagement ratios, price statistics, one-hot encoded categories).
5. **Model Training**: Evaluates Random Forest and XGBoost with random hyperparameter searches under cross-validation.
6. **Web API**: Exposes FastAPI endpoints for health checks and real-time predictions.
7. **Streamlit Dashboard**: A dashboard to monitor live sessions, simulate metrics manually, and apply manual discount overrides on high-risk sessions.

---

## 📊 Dataset & Cleaning
- **Dataset**: E-commerce events clickstream (Oct 2019 data is ~5.67 GB containing over 42 million rows). Includes: `event_time`, `event_type` (`view`, `cart`, `purchase`, `remove_from_cart`), `product_id`, `category_id`, `category_code`, `brand`, `price`, `user_id`, and `user_session`.
- **Cleaning Steps**:
  1. Removes exact duplicates using chunked row hashing to save memory.
  2. Drops rows missing critical fields (`user_session`, `event_type`, `event_time`).
  3. Fills missing categories/brands with `'unknown'`.
  4. Cascades categorical values into coarse parent categories (`category_l1`) and one-hot encodes.

---

## 📈 Model Performance & Accuracy
Trained on a 500,000 row sample of the raw dataset under 3-fold cross-validation, the model selection results are as follows:

| Model | Accuracy | Precision | Recall | F1-Score | ROC AUC |
|---|---|---|---|---|---|
| **XGBoost (Selected)** | **96.93%** | **96.96%** | **96.12%** | **96.54%** | **99.61%** |
| RandomForest | 88.95% | 87.05% | 88.36% | 87.70% | 95.30% |

- **XGBoost Classifier** was selected as the best-performing model due to its high F1-Score of **96.54%** on held-out test data.

---

## 📂 Project Structure

```
cart_abandonment_predictor/
├── main.py                  # Orchestrates the full pipeline end-to-end
├── requirements.txt
├── app_dashboard_mockup.png # Dashboard screenshot
├── src/
│   ├── compat.py             # Pandas configuration shim (disables PyArrow string storage)
│   ├── logger.py             # Centralized logging -> logs/system.log
│   ├── data_pipeline.py      # Chunked loading, memory-efficient cleaning & EDA
│   ├── features.py           # Session aggregation & encoding
│   ├── inference.py          # Real-time payload builder & model loader
│   └── train.py              # Models hyperparameter search & evaluation
├── app/
│   ├── __init__.py           # Package init exposing app FastAPI instance
│   ├── app.py                # FastAPI server serving predictions
│   ├── dashboard.py          # Streamlit visualization & simulation client
│   └── config.toml           # Streamlit dark theme settings
├── data/
│   ├── raw/                  # Place the raw Kaggle CSV here
│   └── processed/            # Generated train/test feature sets
├── logs/
│   └── system.log            # All pipeline execution logs
└── models/
    ├── best_model.pkl        # Serialized winning model + feature column list
    └── training_metadata.json # Hyperparameters and comparison metrics
```

---

## 🚀 Setup & Execution

### 1. Requirements Setup
```bash
pip install -r requirements.txt
```

### 2. Run the Machine Learning Pipeline
Place `2019-Oct.csv` in `data/raw/` and execute the pipeline:
```bash
python main.py --data data/raw/2019-Oct.csv
```
For a fast local test run:
```bash
python main.py --data data/raw/2019-Oct.csv --nrows 500000 --chunksize 200000
```

### 3. Run the Backend API
Start the FastAPI server from the root directory:
```bash
uvicorn app:app --reload --port 8000
```

### 4. Start the Dashboard
In a separate terminal, run the Streamlit dashboard:
```bash
streamlit run app/dashboard.py
```
Visit the local dashboard URL shown in the terminal (defaults to `http://localhost:8501`).