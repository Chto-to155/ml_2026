from abc import ABC, abstractmethod

import numpy as np


def accuracy_score(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0


class Criterion(ABC):

    @abstractmethod
    def impurity(self, y):
        """Неоднородность набора ответов y одного узла."""

    @abstractmethod
    def split_scores(self, y_sorted):
        """
        y_sorted — ответы, отсортированные по значению некоторого признака.
        Возвращает массив длины n-1: взвешенную неоднородность потомков
        для разбиения «после i-го элемента» (слева y[:i+1], справа y[i+1:]),
        i = 0..n-2. Чем меньше — тем лучше разбиение.
        """


class MSECriterion(Criterion):

    def impurity(self, y):
        return float(np.var(y)) if len(y) else 0.0

    def split_scores(self, y_sorted):
        n = len(y_sorted)
        c1 = np.cumsum(y_sorted)[:-1]
        c2 = np.cumsum(y_sorted ** 2)[:-1]
        s1, s2 = y_sorted.sum(), (y_sorted ** 2).sum()
        n_left = np.arange(1, n)
        n_right = n - n_left
        sse_left = c2 - c1 ** 2 / n_left
        sse_right = (s2 - c2) - (s1 - c1) ** 2 / n_right
        return (sse_left + sse_right) / n


class _ClassificationCriterion(Criterion):

    def __init__(self, n_classes):
        self.n_classes = n_classes

    @abstractmethod
    def _from_proportions(self, p):
        """Неоднородность по долям классов; p имеет форму (..., n_classes)."""

    def impurity(self, y):
        if len(y) == 0:
            return 0.0
        p = np.bincount(y, minlength=self.n_classes) / len(y)
        return float(self._from_proportions(p))

    def split_scores(self, y_sorted):
        n = len(y_sorted)
        onehot = np.zeros((n, self.n_classes))
        onehot[np.arange(n), y_sorted] = 1.0
        left = np.cumsum(onehot, axis=0)[:-1]          
        right = onehot.sum(axis=0) - left              
        n_left = np.arange(1, n)[:, None]
        n_right = n - n_left
        imp_left = self._from_proportions(left / n_left)
        imp_right = self._from_proportions(right / n_right)
        return (n_left[:, 0] * imp_left + n_right[:, 0] * imp_right) / n


class GiniCriterion(_ClassificationCriterion):

    def _from_proportions(self, p):
        return 1.0 - np.sum(p ** 2, axis=-1)


class EntropyCriterion(_ClassificationCriterion):

    def _from_proportions(self, p):
        safe = np.where(p > 0, p, 1.0)
        return -np.sum(np.where(p > 0, p * np.log2(safe), 0.0), axis=-1)


class Node:

    __slots__ = ("value", "impurity", "n_samples", "feature", "threshold", "left", "right")

    def __init__(self, value, impurity, n_samples):
        self.value = value
        self.impurity = impurity
        self.n_samples = n_samples
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None

    @property
    def is_leaf(self):
        return self.left is None


class BaseDecisionTree(ABC):

    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 min_impurity_decrease=0.0, max_features=None, random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.max_features = max_features
        self.random_state = random_state

    @abstractmethod
    def _prepare_target(self, y):
        """Привести y к внутреннему виду (для классификации — коды классов 0..K-1)."""

    @abstractmethod
    def _make_criterion(self):
        """Создать объект критерия."""

    @abstractmethod
    def _leaf_value(self, y):
        """Что хранить в узле/листе по ответам y, попавшим в него."""

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError("X должен быть двумерным массивом (n_samples, n_features)")
        if len(X) != len(y):
            raise ValueError("X и y должны быть одной длины")
        self.n_features_in_ = X.shape[1]
        self._rng = np.random.default_rng(self.random_state)
        y = self._prepare_target(y)
        self.criterion_ = self._make_criterion()
        self._importances = np.zeros(self.n_features_in_)
        self.root_ = self._build(X, y, depth=0)
        total = self._importances.sum()
        self.feature_importances_ = self._importances / total if total > 0 else self._importances
        return self

    def _n_features_to_consider(self):
        p, mf = self.n_features_in_, self.max_features
        if mf is None:
            k = p
        elif mf == "sqrt":
            k = int(np.sqrt(p))
        elif mf == "log2":
            k = int(np.log2(p))
        elif isinstance(mf, (int, np.integer)):
            k = int(mf)
        elif isinstance(mf, float):
            k = int(mf * p)
        else:
            raise ValueError(f"Неизвестное значение max_features: {mf!r}")
        return int(min(p, max(1, k)))

    def _build(self, X, y, depth):
        """Рекурсивно строит поддерево для объектов (X, y)."""
        n = len(y)
        imp = self.criterion_.impurity(y)
        node = Node(self._leaf_value(y), imp, n)

        if ((self.max_depth is not None and depth >= self.max_depth)
                or n < self.min_samples_split
                or n < 2 * self.min_samples_leaf
                or imp <= 1e-12):
            return node

        feature, threshold, gain = self._best_split(X, y, imp)
        if feature is None or gain < self.min_impurity_decrease - 1e-12:
            return node

        mask = X[:, feature] <= threshold
        node.feature, node.threshold = feature, threshold
        self._importances[feature] += n * max(gain, 0.0)
        node.left = self._build(X[mask], y[mask], depth + 1)
        node.right = self._build(X[~mask], y[~mask], depth + 1)
        return node

    def _best_split(self, X, y, parent_impurity):
        n = len(y)
        features = self._rng.choice(self.n_features_in_,
                                    size=self._n_features_to_consider(), replace=False)
        best_feature, best_threshold, best_gain = None, None, -np.inf
        n_left = np.arange(1, n)

        for f in features:
            order = np.argsort(X[:, f], kind="stable")
            xs, ys = X[order, f], y[order]

            valid = xs[1:] > xs[:-1]
            valid &= (n_left >= self.min_samples_leaf) & (n - n_left >= self.min_samples_leaf)
            if not valid.any():
                continue

            scores = np.where(valid, self.criterion_.split_scores(ys), np.inf)
            i = int(np.argmin(scores))
            gain = parent_impurity - scores[i]
            if gain > best_gain:
                thr = (xs[i] + xs[i + 1]) / 2.0
                if thr >= xs[i + 1]:    
                    thr = xs[i]
                best_feature, best_threshold, best_gain = int(f), float(thr), float(gain)

        return best_feature, best_threshold, best_gain

    def _check_fitted(self):
        if not hasattr(self, "root_"):
            raise RuntimeError("Модель не обучена: сначала вызовите fit()")

    def _predict_values(self, X):
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(f"Ожидается X с {self.n_features_in_} признаками")
        sample = np.asarray(self.root_.value)
        out = np.empty((len(X),) + sample.shape)

        def descend(node, idx):
            if len(idx) == 0:
                return
            if node.is_leaf:
                out[idx] = node.value
                return
            go_left = X[idx, node.feature] <= node.threshold
            descend(node.left, idx[go_left])
            descend(node.right, idx[~go_left])

        descend(self.root_, np.arange(len(X)))
        return out

    @property
    def depth_(self):
        def d(node):
            return 0 if node.is_leaf else 1 + max(d(node.left), d(node.right))
        self._check_fitted()
        return d(self.root_)

    @property
    def n_leaves_(self):
        def c(node):
            return 1 if node.is_leaf else c(node.left) + c(node.right)
        self._check_fitted()
        return c(self.root_)

    def export_text(self, feature_names=None):
        self._check_fitted()
        names = feature_names or [f"x{j}" for j in range(self.n_features_in_)]
        lines = []

        def rec(node, indent):
            pad = "|   " * indent
            if node.is_leaf:
                lines.append(f"{pad}-> {self._format_value(node.value)}  (n={node.n_samples})")
                return
            lines.append(f"{pad}if {names[node.feature]} <= {node.threshold:.4f}:")
            rec(node.left, indent + 1)
            lines.append(f"{pad}else:")
            rec(node.right, indent + 1)

        rec(self.root_, 0)
        return "\n".join(lines)

    @abstractmethod
    def _format_value(self, value):
        """Как печатать значение листа."""


class DecisionTreeClassifier(BaseDecisionTree):

    def __init__(self, criterion="gini", max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, min_impurity_decrease=0.0, max_features=None,
                 random_state=None):
        super().__init__(max_depth, min_samples_split, min_samples_leaf,
                         min_impurity_decrease, max_features, random_state)
        self.criterion = criterion

    def fit(self, X, y, classes=None):
        self._given_classes = classes
        return super().fit(X, y)

    def _prepare_target(self, y):
        self.classes_ = (np.unique(y) if self._given_classes is None
                         else np.asarray(self._given_classes))
        self.n_classes_ = len(self.classes_)
        return np.searchsorted(self.classes_, y)  

    def _make_criterion(self):
        table = {"gini": GiniCriterion, "entropy": EntropyCriterion}
        if self.criterion not in table:
            raise ValueError("criterion должен быть 'gini' или 'entropy'")
        return table[self.criterion](self.n_classes_)

    def _leaf_value(self, y):
        return np.bincount(y, minlength=self.n_classes_) / len(y)

    def predict_proba(self, X):
        return self._predict_values(X)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def score(self, X, y):
        return accuracy_score(y, self.predict(X))

    def _format_value(self, value):
        return f"class={self.classes_[int(np.argmax(value))]}, proba={np.round(value, 3).tolist()}"


class DecisionTreeRegressor(BaseDecisionTree):

    def _prepare_target(self, y):
        return np.asarray(y, dtype=float)

    def _make_criterion(self):
        return MSECriterion()

    def _leaf_value(self, y):
        return float(np.mean(y))

    def predict(self, X):
        return self._predict_values(X)

    def score(self, X, y):
        return r2_score(y, self.predict(X))

    def _format_value(self, value):
        return f"value={value:.4f}"


class BaseRandomForest(ABC):

    _default_max_features = None  

    def __init__(self, n_estimators=100, max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, max_features=None, bootstrap=True,
                 max_samples=None, oob_score=False, random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.max_samples = max_samples
        self.oob_score = oob_score
        self.random_state = random_state

    @abstractmethod
    def _prepare_target(self, y): ...

    @abstractmethod
    def _make_tree(self, seed): ...

    @abstractmethod
    def _fit_tree(self, tree, X, y): ...

    @abstractmethod
    def _tree_output(self, tree, X):
        """Что отдаёт одно дерево для усреднения (вероятности или числа)."""

    @abstractmethod
    def _score_from_output(self, output, y): ...

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n = len(X)
        self.n_features_in_ = X.shape[1]
        rng = np.random.default_rng(self.random_state)
        y_in = self._prepare_target(y)
        self._tree_max_features = (self._default_max_features
                                   if self.max_features is None else self.max_features)

        self.estimators_ = []
        oob_sum, oob_cnt = None, np.zeros(n)

        for _ in range(self.n_estimators):
            if self.bootstrap:
                m = n if self.max_samples is None else max(1, int(self.max_samples * n))
                idx = rng.integers(0, n, size=m)  
            else:
                idx = np.arange(n)

            tree = self._make_tree(int(rng.integers(0, 2 ** 31 - 1)))
            self._fit_tree(tree, X[idx], y_in[idx])
            self.estimators_.append(tree)

            if self.oob_score and self.bootstrap:
                mask = np.ones(n, dtype=bool)
                mask[idx] = False            
                if mask.any():
                    out = self._tree_output(tree, X[mask])
                    if oob_sum is None:
                        oob_sum = np.zeros((n,) + out.shape[1:])
                    oob_sum[mask] += out
                    oob_cnt[mask] += 1

        if self.oob_score and self.bootstrap:
            covered = oob_cnt > 0
            if oob_sum is None or not covered.any():
                self.oob_score_ = float("nan")
            else:
                shape = (-1,) + (1,) * (oob_sum.ndim - 1)
                avg = oob_sum[covered] / oob_cnt[covered].reshape(shape)
                self.oob_score_ = self._score_from_output(avg, y_in[covered])

        self.feature_importances_ = np.mean(
            [t.feature_importances_ for t in self.estimators_], axis=0)
        return self

    def _check_fitted(self):
        if not hasattr(self, "estimators_"):
            raise RuntimeError("Модель не обучена: сначала вызовите fit()")

    def _mean_output(self, X):
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        return np.mean([self._tree_output(t, X) for t in self.estimators_], axis=0)


class RandomForestClassifier(BaseRandomForest):

    _default_max_features = "sqrt"

    def __init__(self, n_estimators=100, criterion="gini", max_depth=None,
                 min_samples_split=2, min_samples_leaf=1, max_features=None,
                 bootstrap=True, max_samples=None, oob_score=False, random_state=None):
        super().__init__(n_estimators, max_depth, min_samples_split, min_samples_leaf,
                         max_features, bootstrap, max_samples, oob_score, random_state)
        self.criterion = criterion

    def _prepare_target(self, y):
        self.classes_ = np.unique(y)
        return np.searchsorted(self.classes_, y)

    def _make_tree(self, seed):
        return DecisionTreeClassifier(
            criterion=self.criterion, max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self._tree_max_features, random_state=seed)

    def _fit_tree(self, tree, X, y):
        tree.fit(X, y, classes=np.arange(len(self.classes_)))

    def _tree_output(self, tree, X):
        return tree.predict_proba(X)

    def _score_from_output(self, output, y):
        return float(np.mean(np.argmax(output, axis=1) == y))

    def predict_proba(self, X):
        return self._mean_output(X)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def score(self, X, y):
        return accuracy_score(y, self.predict(X))


class RandomForestRegressor(BaseRandomForest):

    _default_max_features = 1.0 / 3.0

    def _prepare_target(self, y):
        return np.asarray(y, dtype=float)

    def _make_tree(self, seed):
        return DecisionTreeRegressor(
            max_depth=self.max_depth, min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self._tree_max_features, random_state=seed)

    def _fit_tree(self, tree, X, y):
        tree.fit(X, y)

    def _tree_output(self, tree, X):
        return tree.predict(X)

    def _score_from_output(self, output, y):
        return r2_score(y, output)

    def predict(self, X):
        return self._mean_output(X)

    def score(self, X, y):
        return r2_score(y, self.predict(X))


def _train_test_split(X, y, test_size=0.3, seed=0):
    idx = np.random.default_rng(seed).permutation(len(X))
    cut = int(len(X) * (1 - test_size))
    return X[idx[:cut]], X[idx[cut:]], y[idx[:cut]], y[idx[cut:]]


def _make_moons(n, noise, rng):
    t = rng.uniform(0, np.pi, n // 2)
    a = np.c_[np.cos(t), np.sin(t)]
    b = np.c_[1 - np.cos(t), 0.5 - np.sin(t)]
    X = np.r_[a, b] + rng.normal(0, noise, (2 * (n // 2), 2))
    y = np.r_[np.zeros(n // 2, int), np.ones(n // 2, int)]
    return X, y


if __name__ == "__main__":
    rng = np.random.default_rng(42)

    print("=== КЛАССИФИКАЦИЯ (две «луны» + 3 шумовых признака) ===")
    X, y = _make_moons(600, 0.25, rng)
    X = np.c_[X, rng.normal(size=(len(X), 3))]
    Xtr, Xte, ytr, yte = _train_test_split(X, y)

    tree = DecisionTreeClassifier(max_depth=None, random_state=0).fit(Xtr, ytr)
    print(f"Дерево без ограничений : train={tree.score(Xtr, ytr):.3f}  test={tree.score(Xte, yte):.3f}"
          f"  (глубина {tree.depth_}, листьев {tree.n_leaves_})")
    tree = DecisionTreeClassifier(max_depth=4, random_state=0).fit(Xtr, ytr)
    print(f"Дерево max_depth=4     : train={tree.score(Xtr, ytr):.3f}  test={tree.score(Xte, yte):.3f}")
    forest = RandomForestClassifier(n_estimators=100, oob_score=True, random_state=0).fit(Xtr, ytr)
    print(f"Случайный лес          : train={forest.score(Xtr, ytr):.3f}  test={forest.score(Xte, yte):.3f}"
          f"  OOB={forest.oob_score_:.3f}")
    print("Важность признаков (первые два — настоящие):", np.round(forest.feature_importances_, 3))

    print("\nМаленькое дерево (max_depth=2):")
    print(DecisionTreeClassifier(max_depth=2, random_state=0).fit(Xtr, ytr).export_text())

    print("\n=== РЕГРЕССИЯ (y = sin(x0) + 0.5*x1^2 + шум) ===")
    X = rng.uniform(-3, 3, size=(800, 3))
    y = np.sin(X[:, 0]) + 0.5 * X[:, 1] ** 2 + rng.normal(0, 0.3, 800)
    Xtr, Xte, ytr, yte = _train_test_split(X, y)

    tree = DecisionTreeRegressor(random_state=0).fit(Xtr, ytr)
    print(f"Дерево без ограничений : R2 train={tree.score(Xtr, ytr):.3f}  test={tree.score(Xte, yte):.3f}")
    tree = DecisionTreeRegressor(max_depth=5, min_samples_leaf=5, random_state=0).fit(Xtr, ytr)
    print(f"Дерево max_depth=5     : R2 train={tree.score(Xtr, ytr):.3f}  test={tree.score(Xte, yte):.3f}")
    forest = RandomForestRegressor(n_estimators=100, max_features=1.0, oob_score=True,
                                   random_state=0).fit(Xtr, ytr)
    print(f"Случайный лес          : R2 train={forest.score(Xtr, ytr):.3f}  test={forest.score(Xte, yte):.3f}"
          f"  OOB={forest.oob_score_:.3f}")

