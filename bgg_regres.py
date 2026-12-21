import re
import warnings
import numpy as np
import pandas as pd
from numpy.polynomial import legendre
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore")

DATA_DIR = "."
TARGET = "Rating Average"
N_FOLDS = 5
SEED = 42
TOP_MECHANICS = 30
DEGREES = [2, 3, 4, 5, 6, 8, 10, 12] 
L2 = 1e-4                       
GD_ITERS = 20000              

NUM_COLS = ["Year Published", "Min Players", "Max Players", "Play Time", "Min Age",
            "Users Rated", "BGG Rank", "Complexity Average", "Owned Users"]


def read(path):
    try:
        df = pd.read_csv(path, sep=';', decimal=',', encoding="utf-8-sig")
        if df.shape[1] == 1:  
            df = pd.read_csv(path, sep=',', decimal='.', encoding="utf-8-sig")
    except Exception:
        df = pd.read_csv(path, sep=',', decimal='.', encoding="utf-8-sig")
    
    df.columns = df.columns.str.strip()
    
    for c in NUM_COLS + [TARGET]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ".", regex=False), errors="coerce")
    return df


train = read(f"{DATA_DIR}/train_data.csv")
test = read(f"{DATA_DIR}/test_data.csv")
train = train.dropna(subset=[TARGET]).reset_index(drop=True)
y = train[TARGET].values
n_train = len(train)
full = pd.concat([train.drop(columns=[TARGET]), test], ignore_index=True)
print("train:", train.shape, "test:", test.shape)


def split_list(s):
    if pd.isna(s):
        return []
    return [t.strip() for t in str(s).split(",") if t.strip()]


for c in ["Year Published", "Play Time", "Complexity Average", "Min Players", "Max Players"]:
    full.loc[full[c] == 0, c] = np.nan

base = pd.DataFrame(index=full.index)
for c in ["Year Published", "Complexity Average", "Min Age", "Min Players"]:
    if full[c].isna().any():
        base[c + "_isna"] = full[c].isna().astype(float)
    base[c] = full[c].fillna(full[c].median())
base["Max Players"] = full["Max Players"].fillna(full["Max Players"].median()).clip(upper=20)
base["log_play_time"] = np.log1p(full["Play Time"].fillna(full["Play Time"].median()).clip(upper=600))
base["log_users_rated"] = np.log1p(full["Users Rated"].fillna(1))
base["log_owned"] = np.log1p(full["Owned Users"].fillna(0))
base["owned_per_rated"] = (full["Owned Users"].fillna(0) / (full["Users Rated"].fillna(0) + 1)).clip(upper=20)

mech = full["Mechanics"].apply(split_list)
dom = full["Domains"].apply(split_list)
base["n_mechanics"] = mech.str.len()
base["n_domains"] = dom.str.len()
for m in pd.Series([x for l in mech for x in l]).value_counts().head(TOP_MECHANICS).index:
    base["mech_" + re.sub(r"\W", "_", m)] = mech.apply(lambda l, m=m: float(m in l))
for d in sorted({x for l in dom for x in l}):
    base["dom_" + re.sub(r"\W", "_", d)] = dom.apply(lambda l, d=d: float(d in l))

rank = full["BGG Rank"].fillna(full["BGG Rank"].max()).values.astype(float)
n_users = full["Users Rated"].fillna(1).values.astype(float).clip(min=1)
t = np.log(rank)
t = 2 * (t - t.min()) / (t.max() - t.min()) - 1     
inv_n = 1.0 / n_users


def build_features(deg):
    P = legendre.legvander(t, deg)[:, 1:]    
    block = np.hstack([P, P * inv_n[:, None], inv_n[:, None]])
    X = np.hstack([block, base.values.astype(float)])
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd             


def fit_closed_form(X, y, l2=L2):
    n, d = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    R = l2 * np.eye(d + 1)
    R[0, 0] = 0
    w = np.linalg.solve(Xb.T @ Xb / n + R, Xb.T @ y / n)
    return w[0], w[1:]


class LinearRegressionGD:

    def __init__(self, n_iter=GD_ITERS, l2=L2, tol=1e-10):
        self.n_iter, self.l2, self.tol = n_iter, l2, tol

    def fit(self, X, y):
        n, d = X.shape
        lam_max = np.linalg.eigvalsh(X.T @ X / n).max() + self.l2
        lr = 1.0 / lam_max
        w, b = np.zeros(d), y.mean()
        for i in range(self.n_iter):
            err = X @ w + b - y
            gw = X.T @ err / n + self.l2 * w
            gb = err.mean()
            w -= lr * gw
            b -= lr * gb
            if max(np.abs(gw).max(), abs(gb)) < self.tol:
                break
        self.w, self.b, self.n_steps = w, b, i + 1
        return self

    def predict(self, X):
        return X @ self.w + self.b


def cv_score(X, fit_predict):
    oof = np.zeros(n_train)
    for tr, va in KFold(N_FOLDS, shuffle=True, random_state=SEED).split(X[:n_train]):
        oof[va] = fit_predict(X[:n_train][tr], y[tr], X[:n_train][va])
    return mean_squared_error(y, np.clip(oof, 1, 10))


def closed_fp(Xtr, ytr, Xva):
    b, w = fit_closed_form(Xtr, ytr)
    return Xva @ w + b


print("\nБейзлайн (среднее): MSE =", round(mean_squared_error(y, np.full_like(y, y.mean())), 4))

print("\nCV MSE линейной регрессии (аналитическое решение) по степени полинома от log(rank):")
scores = {}
for deg in DEGREES:
    scores[deg] = cv_score(build_features(deg), closed_fp)
    print(f"  степень {deg}: {scores[deg]:.5f}")
best_deg = min(scores, key=scores.get)
print("Лучшая степень:", best_deg)

X_all = build_features(best_deg)
X_tr, X_te = X_all[:n_train], X_all[n_train:]


def gd_fp(Xtr, ytr, Xva):
    return LinearRegressionGD().fit(Xtr, ytr).predict(Xva)


print(f"\nCV MSE градиентного спуска ({GD_ITERS} шагов max): {cv_score(X_all, gd_fp):.5f}")

model = LinearRegressionGD().fit(X_tr, y)
b_cf, w_cf = fit_closed_form(X_tr, y)
print(f"GD сделал {model.n_steps} шагов; train MSE (GD) = "
      f"{mean_squared_error(y, model.predict(X_tr)):.5f}, "
      f"train MSE (аналитика) = {mean_squared_error(y, X_tr @ w_cf + b_cf):.5f}")
print("Если эти два числа заметно различаются — GD не дошёл до минимума: увеличь GD_ITERS.")

test_pred = np.clip(model.predict(X_te), 1, 10)
sample = read(f"{DATA_DIR}/sample_submission.csv")
print("Колонки sample_submission:", list(sample.columns))
assert len(sample) == len(test_pred), "sample_submission и test разной длины"
test_pred = np.where(np.isnan(test_pred), np.nanmedian(test_pred), test_pred)
sub = pd.DataFrame({"ID": sample.iloc[:, 0].values, TARGET: test_pred})
assert not sub.isna().any().any(), "в сабмите остались пропуски"
sub.to_csv("submission_linreg.csv", index=False)
print("Сохранено: submission_linreg.csv", sub.shape)