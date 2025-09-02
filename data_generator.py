import argparse
import random
from datetime import datetime, timedelta
from typing import List

import numpy as np
import pandas as pd


CATEGORIES = [
    "groceries",
    "utilities",
    "restaurants",
    "transport",
    "salary",
    "rent",
    "entertainment",
    "healthcare",
    "travel",
    "shopping",
]

DESCRIPTION_TEMPLATES = {
    "groceries": [
        "purchase at supermarket",
        "grocery store checkout",
        "bought fruits and vegetables",
        "organic market total",
        "mini mart groceries",
    ],
    "utilities": [
        "electric bill payment",
        "monthly water bill",
        "gas utility charge",
        "internet service provider",
        "phone plan auto pay",
    ],
    "restaurants": [
        "dinner at restaurant",
        "fast food burger",
        "coffee shop latte",
        "pizza place order",
        "sushi bar bill",
    ],
    "transport": [
        "ride share trip",
        "train ticket",
        "fuel gas station",
        "parking garage fee",
        "bus fare",
    ],
    "salary": [
        "monthly salary",
        "payroll deposit",
        "company bonus",
        "contractor payment",
        "direct deposit wages",
    ],
    "rent": [
        "apartment rent",
        "monthly rent",
        "landlord transfer",
        "housing lease payment",
        "rent for flat",
    ],
    "entertainment": [
        "movie theater",
        "streaming subscription",
        "concert tickets",
        "video game purchase",
        "theme park entry",
    ],
    "healthcare": [
        "pharmacy purchase",
        "doctor appointment copay",
        "medical clinic bill",
        "dental cleaning",
        "health insurance premium",
    ],
    "travel": [
        "flight booking",
        "hotel reservation",
        "rental car",
        "airport taxi",
        "travel package",
    ],
    "shopping": [
        "online marketplace",
        "department store",
        "electronics purchase",
        "clothing store",
        "home goods shop",
    ],
}


def _random_dates(n: int, days_back: int = 365) -> List[str]:
    today = datetime.now()
    return [
        (today - timedelta(days=random.randint(0, days_back))).strftime("%Y-%m-%d")
        for _ in range(n)
    ]


def _amount_for_category(cat: str, rng: np.random.Generator) -> float:
    # Simple heuristics for amount ranges by category
    if cat == "salary":
        return float(rng.normal(3500, 500))
    if cat == "rent":
        return float(rng.normal(1500, 200))
    if cat == "travel":
        return float(rng.normal(300, 120))
    if cat == "utilities":
        return float(rng.normal(120, 40))
    if cat == "groceries":
        return float(rng.normal(80, 30))
    if cat == "restaurants":
        return float(rng.normal(45, 20))
    if cat == "transport":
        return float(rng.normal(25, 15))
    if cat == "entertainment":
        return float(rng.normal(60, 30))
    if cat == "healthcare":
        return float(rng.normal(200, 100))
    if cat == "shopping":
        return float(rng.normal(150, 100))
    return float(rng.normal(50, 25))


def generate_transactions(n: int = 1000, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    cats = rng.choice(CATEGORIES, size=n, replace=True)
    dates = _random_dates(n)
    amounts = [max(1.0, round(_amount_for_category(c, rng), 2)) for c in cats]
    descriptions = [
        rng.choice(DESCRIPTION_TEMPLATES[c]).item() if hasattr(rng.choice(DESCRIPTION_TEMPLATES[c]), 'item') else rng.choice(DESCRIPTION_TEMPLATES[c])
        for c in cats
    ]

    df = pd.DataFrame(
        {
            "date": dates,
            "amount": amounts,
            "description": descriptions,
            "category": cats,
        }
    )

    # Light noise in descriptions to make text less trivial
    noise_tokens = ["promo", "bill", "order", "fee", "service", "ref"]
    mask = rng.random(n) < 0.3
    noisy = df.loc[mask, "description"].astype(str) + " " + rng.choice(noise_tokens, size=mask.sum())
    df.loc[mask, "description"] = noisy.values

    return df


def main():
    parser = argparse.ArgumentParser(description="Generate a synthetic transactions dataset.")
    parser.add_argument("--output", type=str, default="sample_transactions.csv", help="Output CSV path")
    parser.add_argument("--rows", type=int, default=1000, help="Number of rows to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    df = generate_transactions(n=args.rows, random_state=args.seed)
    df.to_csv(args.output, index=False)
    print(f"Wrote {len(df)} rows to {args.output}")


if __name__ == "__main__":
    main()

