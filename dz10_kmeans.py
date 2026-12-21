from abc import ABC, abstractmethod

import numpy as np


def pairwise_sq_dists(A, B):
    d = (A ** 2).sum(axis=1)[:, None] - 2.0 * A @ B.T + (B ** 2).sum(axis=1)[None, :]
    return np.maximum(d, 0.0)



class Initializer(ABC):
    @abstractmethod
    def __call__(self, X, k, rng):
        """Вернуть массив начальных центров формы (k, n_features)."""


class RandomInitializer(Initializer):

    def __call__(self, X, k, rng):
        return X[rng.choice(len(X), size=k, replace=False)].copy()


class KMeansPlusPlusInitializer(Initializer):

    def __call__(self, X, k, rng):
        n = len(X)
        centers = [X[rng.integers(n)]]
        d2 = pairwise_sq_dists(X, centers[0][None, :])[:, 0]
        for _ in range(1, k):
            total = d2.sum()
            i = rng.integers(n) if total <= 0 else rng.choice(n, p=d2 / total)
            centers.append(X[i])
            d2 = np.minimum(d2, pairwise_sq_dists(X, X[i][None, :])[:, 0])
        return np.array(centers)


class KMeans:

    def __init__(self, n_clusters=8, init="k-means++", n_init=10, max_iter=300,
                 tol=1e-4, random_state=None):
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _get_initializer(self):
        if isinstance(self.init, Initializer):
            return self.init
        table = {"k-means++": KMeansPlusPlusInitializer, "random": RandomInitializer}
        if self.init not in table:
            raise ValueError("init должен быть 'k-means++', 'random' или Initializer")
        return table[self.init]()

    def _single_run(self, X, rng, tol_abs):
        k = self.n_clusters
        centers = self._get_initializer()(X, k, rng)
        n_iter = 0

        for n_iter in range(1, self.max_iter + 1):
            d = pairwise_sq_dists(X, centers)
            labels = d.argmin(axis=1)

            new_centers = centers.copy()
            counts = np.bincount(labels, minlength=k)
            for j in range(k):
                if counts[j] > 0:
                    new_centers[j] = X[labels == j].mean(axis=0)

            empty = np.flatnonzero(counts == 0)
            if len(empty):
                own_dist = d[np.arange(len(X)), labels]
                farthest = np.argsort(own_dist)[::-1][:len(empty)]
                new_centers[empty] = X[farthest]

            shift = ((new_centers - centers) ** 2).sum()
            centers = new_centers
            if shift <= tol_abs:          
                break

        d = pairwise_sq_dists(X, centers)
        labels = d.argmin(axis=1)
        inertia = float(d[np.arange(len(X)), labels].sum())
        return centers, labels, inertia, n_iter

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X должен быть двумерным массивом (n_samples, n_features)")
        if self.n_clusters < 1 or self.n_clusters > len(X):
            raise ValueError("n_clusters должно быть от 1 до числа объектов")

        rng = np.random.default_rng(self.random_state)
        tol_abs = self.tol * float(np.mean(np.var(X, axis=0)))

        best = None
        for _ in range(self.n_init):                      
            result = self._single_run(X, rng, tol_abs)
            if best is None or result[2] < best[2]:     
                best = result
        self.cluster_centers_, self.labels_, self.inertia_, self.n_iter_ = best
        return self

    def _check_fitted(self):
        if not hasattr(self, "cluster_centers_"):
            raise RuntimeError("Модель не обучена: сначала вызовите fit()")

    def predict(self, X):
        self._check_fitted()
        return pairwise_sq_dists(np.asarray(X, dtype=float), self.cluster_centers_).argmin(axis=1)

    def transform(self, X):
        self._check_fitted()
        return np.sqrt(pairwise_sq_dists(np.asarray(X, dtype=float), self.cluster_centers_))

    def fit_predict(self, X):
        return self.fit(X).labels_

    def score(self, X):
        self._check_fitted()
        d = pairwise_sq_dists(np.asarray(X, dtype=float), self.cluster_centers_)
        return -float(d.min(axis=1).sum())


def _purity(labels, truth):
    total = 0
    for c in np.unique(labels):
        total += np.bincount(truth[labels == c]).max()
    return total / len(truth)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    true_centers = np.array([[0, 0], [6, 0], [3, 5], [-4, 5]], dtype=float)
    truth = rng.integers(0, 4, size=600)
    X = true_centers[truth] + rng.normal(0, 0.9, size=(600, 2))

    km = KMeans(n_clusters=4, init="k-means++", n_init=10, random_state=0).fit(X)
    print("=== KMeans, k=4 ===")
    print("Найденные центры:\n", np.round(km.cluster_centers_, 2))
    print(f"inertia={km.inertia_:.1f}, итераций={km.n_iter_}, чистота={_purity(km.labels_, truth):.3f}")
    print("Размеры кластеров:", np.bincount(km.labels_))
    print("Новые точки (0,0) и (3,4) попадают в кластеры:", km.predict([[0, 0], [3, 4]]))

    print("\n=== Сравнение инициализаций (n_init=1, 20 запусков с разными seed) ===")
    for name in ("random", "k-means++"):
        inertias = [KMeans(4, init=name, n_init=1, random_state=s).fit(X).inertia_ for s in range(20)]
        print(f"{name:>10}: средняя inertia={np.mean(inertias):.1f}, худшая={np.max(inertias):.1f}")

    print("\n=== Метод локтя: inertia(k) ===")
    for k in range(1, 9):
        print(f"k={k}: inertia={KMeans(k, n_init=5, random_state=0).fit(X).inertia_:.1f}")

