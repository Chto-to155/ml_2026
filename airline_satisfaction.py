import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent

SUBMISSION_TARGET_COLUMN = "Datisfaction"
TARGET = "Satisfaction"
RANDOM_STATE = 42

CLASS_ORDER = {"eco": 0, "eco plus": 1, "business": 2}


def load_csv(path):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df = df.drop(columns=[c for c in df.columns if c.lower().startswith("unnamed")])
    return df


def find_id_column(df):
    for c in df.columns:
        if c.strip().lower() == "id":
            return c
    return None


def encode_target(y):
    if pd.api.types.is_numeric_dtype(y):
        return y.astype(int).to_numpy()
    s = y.astype(str).str.strip().str.lower()
    return (s == "satisfied").astype(int).to_numpy()


def preprocess(df):
    X = df.copy()

    if "Gender" in X and not pd.api.types.is_numeric_dtype(X["Gender"]):
        X["Gender"] = X["Gender"].astype(str).str.strip().str.lower().map(
            {"male": 1, "man": 1, "m": 1, "female": 0, "woman": 0, "f": 0}
        )

    if "Class" in X:
        X["Class"] = X["Class"].astype(str).str.strip().str.lower().map(CLASS_ORDER)

    if "Arrival Delay in Minutes" in X and "Departure Delay in Minutes" in X:
        X["Arrival Delay in Minutes"] = X["Arrival Delay in Minutes"].fillna(
            X["Departure Delay in Minutes"]
        )
        X["Delay Diff"] = X["Arrival Delay in Minutes"] - X["Departure Delay in Minutes"]
        X["Total Delay"] = X["Arrival Delay in Minutes"] + X["Departure Delay in Minutes"]

    service_cols = [
        c for c in X.columns
        if pd.api.types.is_numeric_dtype(X[c]) and c not in (
            "Gender", "Age", "Class", "Flight Distance", "Departure Delay in Minutes",
            "Arrival Delay in Minutes", "Delay Diff", "Total Delay"
        )
    ]
    if service_cols:
        X["Mean Service Score"] = X[service_cols].mean(axis=1)

    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    X = pd.get_dummies(X, columns=cat_cols, dtype=int)

    # Заполняем оставшиеся NaN в числовых колонках медианой
    num_cols = X.select_dtypes(include=[np.number]).columns
    X[num_cols] = X[num_cols].fillna(X[num_cols].median()).fillna(0)

    return X


def main(train_path, test_path, out_path):
    train = load_csv(train_path)
    test = load_csv(test_path)

    y = encode_target(train[TARGET])
    train_id = find_id_column(train)
    test_id = find_id_column(test)
    ids = test[test_id].to_numpy() if test_id else np.arange(len(test))

    X_train = train.drop(columns=[c for c in (TARGET, train_id) if c])
    X_test = test.drop(columns=[c for c in (TARGET, test_id) if c and c in test.columns])

    both = preprocess(pd.concat([X_train, X_test], keys=["train", "test"]))
    X_train = both.loc["train"].reset_index(drop=True)
    X_test = both.loc["test"].reset_index(drop=True)

    # Дополнительная страховка от NaN (медиана по train)
    medians = X_train.median(numeric_only=True)
    X_train = X_train.fillna(medians).fillna(0)
    X_test = X_test.fillna(medians).fillna(0)

    print(f"train: {X_train.shape}, test: {X_test.shape}, доля класса 1: {y.mean():.3f}")
    print(f"NaN в X_train: {X_train.isna().sum().sum()}, NaN в X_test: {X_test.isna().sum().sum()}")

    models = {
        "LogisticRegression": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=1000)
        ),
        "RandomForest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE)
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            learning_rate=0.1, max_iter=300, random_state=RANDOM_STATE
        ),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = {}
    for name, model in models.items():
        s = cross_val_score(model, X_train, y, cv=cv, scoring="f1_micro", n_jobs=1)
        scores[name] = s.mean()
        print(f"{name:<22} F1-micro (CV 5 фолдов): {s.mean():.4f} ± {s.std():.4f}")

    best_name = max(scores, key=scores.get)
    best_model = models[best_name]
    print(f"\nЛучшая модель: {best_name}")

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    best_model.fit(X_tr, y_tr)
    print(f"F1-micro на отложенной выборке: "
          f"{f1_score(y_val, best_model.predict(X_val), average='micro'):.4f}")

    best_model.fit(X_train, y)
    pred = best_model.predict(X_test).astype(int)

    submission = pd.DataFrame({"ID": ids, SUBMISSION_TARGET_COLUMN: pred})
    submission.to_csv(out_path, index=False)
    print(f"\nСохранено: {out_path} ({len(submission)} строк)")
    print(submission.head())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default=str(BASE_DIR / "train.csv"))
    parser.add_argument("--test", default=str(BASE_DIR / "test.csv"))
    parser.add_argument("--out", default=str(BASE_DIR / "submission.csv"))
    args = parser.parse_args()
    main(args.train, args.test, args.out)
