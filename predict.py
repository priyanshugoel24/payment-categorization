import argparse
import json
from typing import List

import joblib
import numpy as np
import pandas as pd


def load_model(path: str):
    return joblib.load(path)


def predict_from_csv(model, csv_path: str, output_path: str = "predictions.csv") -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "description" not in df.columns or "amount" not in df.columns:
        raise ValueError("Input CSV must contain 'description' and 'amount' columns")

    X = df[["description", "amount"]].copy()
    preds = model.predict(X)
    proba = model.predict_proba(X)
    classes: List[str] = list(model.named_steps["clf"].classes_)

    out = df.copy()
    out["predicted_category"] = preds
    # Add probability columns for each class
    for i, c in enumerate(classes):
        out[f"proba_{c}"] = proba[:, i]

    out.to_csv(output_path, index=False)
    print(f"Saved predictions to {output_path}")
    return out


def predict_single(model, amount: float, description: str) -> None:
    X = pd.DataFrame({"description": [description], "amount": [amount]})
    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    classes: List[str] = list(model.named_steps["clf"].classes_)
    probs = {c: float(p) for c, p in zip(classes, proba)}
    result = {"predicted_category": pred, "probabilities": probs}
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Predict payment categories from transactions")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--csv", type=str, help="Path to CSV with transactions")
    group.add_argument("--cli", action="store_true", help="Use CLI arguments for a single prediction")
    parser.add_argument("--amount", type=float, help="Transaction amount for CLI mode")
    parser.add_argument("--description", type=str, help="Transaction description for CLI mode")
    parser.add_argument("--model", type=str, default="model.pkl", help="Path to saved model.pkl")
    parser.add_argument("--output", type=str, default="predictions.csv", help="Output CSV path for --csv mode")
    args = parser.parse_args()

    model = load_model(args.model)

    if args.csv:
        predict_from_csv(model, args.csv, args.output)
    else:
        if args.amount is None or args.description is None:
            raise SystemExit("--cli mode requires both --amount and --description")
        predict_single(model, args.amount, args.description)


if __name__ == "__main__":
    main()

