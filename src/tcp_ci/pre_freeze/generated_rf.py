"""Private generated-fixture experiment. FT1.7 synthetic worker only."""
from pathlib import Path
import pickle

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils import check_random_state

import hashlib


def _hash(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024**2), b''):
        h.update(chunk)
    return h.digest()


def check_version():
    if sklearn.__version__ != '1.6.1':
        raise RuntimeError('RF tree adapter requires sklearn 1.6.1')


class GeneratedGroups:
    """Same sklearn tree builder, five trees resident, no warm-start forest."""
    def __init__(self, pipeline, x, y, directory):
        check_version()
        from sklearn.ensemble._forest import _parallel_build_trees
        forest = pipeline.named_steps['model']
        if (type(forest) is not RandomForestClassifier or
                (forest.n_estimators, forest.random_state, forest.n_jobs,
                 forest.bootstrap, forest.max_samples, forest.class_weight,
                 forest.oob_score, forest.warm_start) !=
                (100, 42, -1, True, None, None, False, False)):
            raise ValueError('unexpected generated forest configuration')
        self.root = Path(directory)
        self.pre = pipeline[:-1]
        matrix = np.asarray(self.pre.fit_transform(x, y), dtype=np.float32)
        if not np.isfinite(matrix).all():
            raise ValueError('expected finite transformed fixture')
        forest.n_outputs_ = 1
        encoded, weights = forest._validate_y_class_weight(np.asarray(y).reshape(-1, 1))
        self.classes_ = forest.classes_[0]
        if weights is not None or self.classes_.tolist() != [0, 1]:
            raise ValueError('expected binary generated fixture')
        labels = np.ascontiguousarray(encoded, dtype=np.float64)
        forest._validate_estimator()
        rng = check_random_state(forest.random_state)
        groups = []
        for start in range(0, 100, 5):
            trees = []
            for ordinal in range(start, start + 5):
                tree = forest._make_estimator(append=False, random_state=rng)
                trees.append(_parallel_build_trees(
                    tree, True, matrix, labels, None, ordinal, 100,
                    n_samples_bootstrap=len(labels)))
                del tree
            path = self.root / f'{start}.pkl'
            with path.open('xb') as stream:
                pickle.dump((start, trees), stream, protocol=5)
            with path.open('rb') as stream:
                groups.append((start, _hash(stream)))
            del trees
        self.groups = tuple(groups)

    def batches(self):
        check_version()
        if self.classes_.tolist() != [0, 1]:
            raise ValueError('RF class ordering')
        if tuple(i for i, _ in self.groups) != tuple(range(0, 100, 5)):
            raise ValueError('RF group schedule')
        rng = check_random_state(42)
        for start, digest in self.groups:
            with (self.root / f'{start}.pkl').open('rb') as stream:
                if _hash(stream) != digest:
                    raise ValueError('RF group fingerprint')
                stream.seek(0)
                ordinal, trees = pickle.load(stream)
            expected = rng.randint(np.iinfo(np.int32).max, size=5).tolist()
            if len(trees) != 5:
                raise ValueError('RF estimator count')
            if any(t.classes_.tolist() != [0, 1] for t in trees):
                raise ValueError('RF class ordering')
            if ordinal != start or [t.random_state for t in trees] != expected:
                raise ValueError('RF estimator identity')
            yield trees
            del trees

    def predict_proba(self, x):
        # Validate the entire inventory before accumulating any predictions.
        for trees in self.batches():
            del trees
        matrix = np.asarray(self.pre.transform(x), dtype=np.float32)
        out = np.zeros((len(x), 2), dtype=np.float64)
        for trees in self.batches():
            for tree in trees:
                for start in range(0, len(x), 37):
                    rows = slice(start, start + 37)
                    values = tree.predict_proba(matrix[rows], check_input=False)
                    if values.shape != out[rows].shape or not np.isfinite(values).all():
                        raise ValueError('Incomplete RF predictions')
                    out[rows] += values
            del tree, trees
        return out / 100
