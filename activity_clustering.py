import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

RANDOM_STATE = 42


def load_data(path):
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]

    lower = {c: c.lower() for c in df.columns}
    index_col = next((c for c in df.columns if lower[c] in ("index", "id")), None)
    if index_col is None:
        index_col = next((c for c in df.columns if lower[c].startswith("unnamed")), None)
    time_col = next((c for c in df.columns if lower[c].startswith("time")), None)

    index = df[index_col].to_numpy() if index_col else None

    drop = {c for c in (index_col, time_col) if c}
    drop |= {c for c in df.columns if lower[c] in ("activityid", "activity_id", "label")}
    drop |= {c for c in df.columns if "orient" in lower[c]}
    features = df[[c for c in df.columns
                   if c not in drop and pd.api.types.is_numeric_dtype(df[c])]].copy()

    features = features.loc[:, features.nunique(dropna=True) > 1]

    time = df[time_col] if time_col else None
    return features, index, time


def fill_missing(X, time):
    if X.isna().any().any():
        if time is not None and time.is_monotonic_increasing:
            X = X.interpolate(method="linear", limit_direction="both")
        X = X.fillna(X.median())
    return X


def smooth(X, window):
    if window <= 1:
        return X
    return X.rolling(window=window, center=True, min_periods=1).mean()


def make_kmeans(k, use_sklearn=False):
    if not use_sklearn:
        try:
            from dz10_kmeans import KMeans as OwnKMeans
            return OwnKMeans(n_clusters=k, init="k-means++", n_init=5, random_state=RANDOM_STATE)
        except ImportError:
            print("dz10_kmeans.py не найден — использую sklearn.KMeans")
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=k, n_init=5, random_state=RANDOM_STATE)


def choose_k(Z, k_min, k_max, use_sklearn):
    rng = np.random.default_rng(RANDOM_STATE)
    sample = rng.choice(len(Z), size=min(len(Z), 5000), replace=False)
    best_k, best_s = None, -1.0
    print(f"{'k':>3} {'inertia':>14} {'silhouette':>11}")
    for k in range(k_min, k_max + 1):
        km = make_kmeans(k, use_sklearn).fit(Z)
        labels = km.labels_ if hasattr(km, "labels_") else km.predict(Z)
        s = silhouette_score(Z[sample], labels[sample])
        print(f"{k:>3} {km.inertia_:>14.1f} {s:>11.4f}")
        if s > best_s:
            best_k, best_s = k, s
    print(f"Выбрано k={best_k} (максимальный силуэт {best_s:.4f})")
    return best_k


def relabel_by_first_appearance(labels):
    codes, _ = pd.factorize(pd.Series(labels))
    return codes + 1


def main(args):
    X, index, time = load_data(args.data)
    print(f"Признаков: {X.shape[1]}, объектов: {len(X)}")

    if index is not None:
        order = np.argsort(index, kind="stable")
        X = X.iloc[order].reset_index(drop=True)
        index = index[order]
        time = time.iloc[order].reset_index(drop=True) if time is not None else None
    else:
        index = np.arange(args.index_start, args.index_start + len(X))

    X = smooth(fill_missing(X, time), args.window)

    Z = StandardScaler().fit_transform(X)
    if args.pca > 0:
        Z = PCA(n_components=args.pca, random_state=RANDOM_STATE).fit_transform(Z)
        print(f"После PCA ({args.pca:.0%} дисперсии): {Z.shape[1]} компонент")

    k = args.k or choose_k(Z, args.k_min, args.k_max, args.sklearn)

    km = make_kmeans(k, args.sklearn).fit(Z)
    labels = km.labels_ if hasattr(km, "labels_") else km.predict(Z)
    print(f"KMeans k={k}: inertia={km.inertia_:.1f}, размеры кластеров={np.bincount(labels).tolist()}")

    activity = relabel_by_first_appearance(labels)
    submission = pd.DataFrame({"Index": index, "activityID": activity})
    submission.to_csv(args.out, index=False)
    print(f"Сохранено: {args.out} ({len(submission)} строк)")
    print(submission.head(10))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data",
        default=str(BASE_DIR / "Physical_Activity_Monitoring_unlabeled.csv")
    )
    p.add_argument("--out", default=str(BASE_DIR / "submission.csv"))
    p.add_argument("--k", type=int, default=None, help="число кластеров (если не задано — подбор по силуэту)")
    p.add_argument("--k-min", type=int, default=2)
    p.add_argument("--k-max", type=int, default=15)
    p.add_argument("--window", type=int, default=1, help="окно сглаживания (1 — без сглаживания)")
    p.add_argument("--pca", type=float, default=0.95, help="доля сохраняемой дисперсии PCA (0 — без PCA)")
    p.add_argument("--index-start", type=int, default=0, help="с какого числа нумеровать Index, если в файле его нет")
    p.add_argument("--sklearn", action="store_true", help="использовать KMeans из sklearn вместо своего")
    main(p.parse_args())