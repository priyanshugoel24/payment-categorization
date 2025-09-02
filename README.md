**Payments Categorization ML**

This project trains a simple machine learning model to categorize financial transactions using transaction description text (TF‑IDF) and the numeric amount. It includes a synthetic data generator so you can run it end‑to‑end without external data.

**Setup**
- Python: 3.9+ recommended
- Install dependencies: `pip install -r requirements.txt`

**Files**
- `train.py`: Trains a model using TF‑IDF text features + amount and saves artifacts.
- `predict.py`: Predicts categories for new transactions from a CSV or single CLI input.
- `data_generator.py`: Generates synthetic transactions CSV.
- `sample_transactions.csv`: Ten example transactions.
- `requirements.txt`: Pinned versions.

**Train**
- Using provided sample: `python train.py --input sample_transactions.csv`
- Or auto-generate (fallback if input missing): `python train.py`
- Outputs:
  - `model.pkl`: Trained pipeline (ColumnTransformer + LogisticRegression)
  - `metrics.json`: Accuracy, weighted F1, label list, counts
  - `confusion_matrix.png`: Confusion matrix plot

**Predict**
- From CSV: `python predict.py --csv sample_transactions.csv`
  - Saves `predictions.csv` with predicted category and per-class probabilities.
- Single item: `python predict.py --cli --amount 24.99 --description "coffee shop latte"`

**CSV Format**
- Expected columns: `date`, `amount`, `description`, `category` (for training)
- For prediction CSV: only `amount` and `description` are required; other columns are preserved in output.

**Generate Synthetic Data**
- Create a dataset: `python data_generator.py --rows 1000 --output my_transactions.csv`

**Notes**
- Text preprocessing: lowercasing, punctuation removal, TF‑IDF ngrams (1–2).
- Numeric preprocessing: `StandardScaler(with_mean=False)` on `amount`.
- Classifier: `LogisticRegression(max_iter=1000)` with probability outputs.
