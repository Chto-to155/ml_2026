from abc import ABC, abstractmethod

import numpy as np

from dz7_decision_tree_forest import DecisionTreeRegressor, accuracy_score, r2_score


class Loss(ABC):

    @abstractmethod
    def init_value(self, y):
        """Оптимальная константа F_0."""

    @abstractmethod
    def gradient(self, y, F):
        """Градиент dL/dF для каждого объекта."""

    @abstractmethod
    def value(self, y, F):
        """Среднее значение потерь (для мониторинга обучения)."""


class MSELoss(Loss):

    def init_value(self, y):
        return float(np.mean(y))

    def gradient(self, y, F):
        return F - y

    def value(self, y, F):
        return float(np.mean(0.5 * (y - F) ** 2))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


class LogLoss(Loss):

    def init_value(self, y):
        p = np.clip(np.mean(y), 1e-6, 1 - 1e-6)
        return float(np.log(p / (1 - p)))

    def gradient(self, y, F):
        return _sigmoid(F) - y

    def value(self, y, F):
        p = np.clip(_sigmoid(F), 1e-12, 1 - 1e-12)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class BaseGradientBoosting(ABC):

    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3,
                 min_samples_split=2, min_samples_leaf=1, subsample=1.0,
                 random_state=None):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.random_state = random_state

    @abstractmethod
    def _make_loss(self) -> Loss: ...

    @abstractmethod
    def _prepare_target(self, y):
        """Привести y к числам, с которыми работает функция потерь."""

    def _fit_boosting(self, X, y):
        X = np.asarray(X, dtype=float)
        y = self._prepare_target(np.asarray(y))
        n = len(X)
        rng = np.random.default_rng(self.random_state)

        self.loss_ = self._make_loss()
        self.init_ = self.loss_.init_value(y)           
        F = np.full(n, self.init_)                      
        self.estimators_ = []
        self.train_loss_ = [self.loss_.value(y, F)]     

        for _ in range(self.n_estimators):
            residuals = -self.loss_.gradient(y, F)   

            if self.subsample < 1.0:
                idx = rng.choice(n, size=max(1, int(self.subsample * n)), replace=False)
            else:
                idx = np.arange(n)

            tree = DecisionTreeRegressor(
                max_depth=self.max_depth, min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                random_state=int(rng.integers(0, 2 ** 31 - 1)))
            tree.fit(X[idx], residuals[idx])            

            F += self.learning_rate * tree.predict(X)   
            self.estimators_.append(tree)
            self.train_loss_.append(self.loss_.value(y, F))
        return self

    def _check_fitted(self):
        if not hasattr(self, "estimators_"):
            raise RuntimeError("Модель не обучена: сначала вызовите fit()")

    def _raw_predict(self, X):
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        F = np.full(len(X), self.init_)
        for tree in self.estimators_:
            F += self.learning_rate * tree.predict(X)
        return F

    def _staged_raw_predict(self, X):
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        F = np.full(len(X), self.init_)
        for tree in self.estimators_:
            F = F + self.learning_rate * tree.predict(X)
            yield F.copy()


class GradientBoostingRegressor(BaseGradientBoosting):

    def _make_loss(self):
        return MSELoss()

    def _prepare_target(self, y):
        return y.astype(float)

    def fit(self, X, y):
        return self._fit_boosting(X, y)

    def predict(self, X):
        return self._raw_predict(X)

    def staged_predict(self, X):
        yield from self._staged_raw_predict(X)

    def score(self, X, y):
        return r2_score(y, self.predict(X))


class GradientBoostingClassifier(BaseGradientBoosting):

    def _make_loss(self):
        return LogLoss()

    def _prepare_target(self, y):
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("Реализована только бинарная классификация (2 класса)")
        return (y == self.classes_[1]).astype(float)  

    def fit(self, X, y):
        return self._fit_boosting(X, y)

    def decision_function(self, X):
        return self._raw_predict(X)

    def predict_proba(self, X):
        p1 = _sigmoid(self._raw_predict(X))
        return np.c_[1 - p1, p1]

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]

    def staged_predict(self, X):
        for F in self._staged_raw_predict(X):
            yield self.classes_[(_sigmoid(F) >= 0.5).astype(int)]

    def score(self, X, y):
        return accuracy_score(y, self.predict(X))




def _train_test_split(X, y, test_size=0.3, seed=0):
    idx = np.random.default_rng(seed).permutation(len(X))
    cut = int(len(X) * (1 - test_size))
    return X[idx[:cut]], X[idx[cut:]], y[idx[:cut]], y[idx[cut:]]


if __name__ == "__main__":
    rng = np.random.default_rng(1)

    print("=== РЕГРЕССИЯ: y = sin(x0) + 0.5*x1^2 + шум ===")
    X = rng.uniform(-3, 3, size=(800, 3))
    y = np.sin(X[:, 0]) + 0.5 * X[:, 1] ** 2 + rng.normal(0, 0.3, 800)
    Xtr, Xte, ytr, yte = _train_test_split(X, y)

    single = DecisionTreeRegressor(max_depth=3, random_state=0).fit(Xtr, ytr)
    print(f"Одно дерево глубины 3         : R2 test={single.score(Xte, yte):.3f}")

    gb = GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, max_depth=3,
                                   subsample=0.8, random_state=0).fit(Xtr, ytr)
    print(f"Бустинг (200 деревьев, lr=0.1): R2 train={gb.score(Xtr, ytr):.3f}  test={gb.score(Xte, yte):.3f}")

    print("Качество (R2 на test) по мере добавления деревьев:")
    for m, pred in enumerate(gb.staged_predict(Xte), start=1):
        if m in (1, 5, 20, 50, 100, 200):
            print(f"  деревьев={m:>3}: R2={r2_score(yte, pred):.3f}   train-loss={gb.train_loss_[m]:.4f}")

    print("\n=== БИНАРНАЯ КЛАССИФИКАЦИЯ (окружность внутри шума) ===")
    X = rng.normal(size=(800, 2))
    y = ((X[:, 0] ** 2 + X[:, 1] ** 2) + rng.normal(0, 0.4, 800) > 1.5).astype(int)
    Xtr, Xte, ytr, yte = _train_test_split(X, y)

    gbc = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3,
                                     random_state=0).fit(Xtr, ytr)
    print(f"Бустинг: accuracy train={gbc.score(Xtr, ytr):.3f}  test={gbc.score(Xte, yte):.3f}")
    print(f"logloss на train: начало={gbc.train_loss_[0]:.3f} -> конец={gbc.train_loss_[-1]:.3f}")
    print("P(класс=1) для первых 3 тестовых объектов:", np.round(gbc.predict_proba(Xte[:3])[:, 1], 3))
