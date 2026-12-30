import pickle

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

from src.tcp_ci.pre_freeze.generated_rf import GeneratedGroups


def pipeline():
    return Pipeline([('pre', SimpleImputer()), ('model', RandomForestClassifier(
        n_estimators=100, random_state=42, n_jobs=-1, min_samples_leaf=3))])


@pytest.mark.parametrize('seed', [42, 71])
def test_grouped(seed, tmp_path):
    rng = np.random.RandomState(seed)
    x = rng.normal(size=(640, 7))
    x[::19, 1] = np.nan
    y = rng.randint(2, size=len(x))
    ref = pipeline().fit(x[:512], y[:512])
    group = GeneratedGroups(pipeline(), x[:512], y[:512], tmp_path)
    assert len(group.groups) == 20
    assert [t.random_state for g in group.batches() for t in g] == [
        t.random_state for t in ref[-1].estimators_]
    restored = pickle.loads(pickle.dumps(group, protocol=5))

    def compare(frame, model):
        z = ref[:-1].transform(frame)
        out = np.zeros((len(z), 2), dtype=np.float64)
        for tree in ref[-1].estimators_:
            out += tree.predict_proba(z)
        out /= 100
        actual = model.predict_proba(frame)
        assert actual.dtype == out.dtype and actual.tobytes() == out.tobytes()
        return out[:, 1], actual[:, 1]

    cal = compare(x[512:600], group)
    target = compare(x[600:], restored)
    def calibrate(p, q):
        platt = LogisticRegression().fit(p[:, None], y[512:600])
        iso = IsotonicRegression(out_of_bounds='clip').fit(p, y[512:600])
        return platt.predict_proba(q[:, None]).tobytes(), iso.predict(q).tobytes()
    assert calibrate(cal[0], target[0]) == calibrate(cal[1], target[1])
    (tmp_path/'95.pkl').write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='fingerprint'):
        restored.predict_proba(x[600:])
