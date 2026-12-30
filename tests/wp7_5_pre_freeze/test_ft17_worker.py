"""Targeted differential on the existing FT1.4 generated fixture only."""
from pathlib import Path
from unittest.mock import patch

from sklearn.ensemble import RandomForestClassifier
from project_supervisor_candidate import identity
from test_final_report_evidence_candidate import generated
from test_ft16_rf import ordinal
from src.tcp_ci import rq1_fitted_snapshot_prototype as snap
from src.tcp_ci.pre_freeze import loader_cursor_candidate as cursor
from src.tcp_ci.pre_freeze.generated_rf import GeneratedGroups
from src.tcp_ci.pre_freeze.execution_storage_candidate import run_fixture
from src.tcp_ci.pre_freeze.durable_project_candidate import digest, sha
from src.tcp_ci.pre_freeze.walk_forward_raw_loader_candidate import RawProjectLoader


def test_worker_equivalence(tmp_path):
    root = tmp_path/'generated'
    rec, pins = generated(root)

    def run(grouped):
        mode = 'grouped_ordinal_v1' if grouped else 'reference_ordinal_v1'
        job = identity(rec, pins)
        job['environment'].update(kind='generated_real_estimators', rf_mode=mode)
        job['candidate_sha256'] = digest([job['candidate_sha256'], mode, sha(Path(__file__))])
        out = tmp_path/mode
        work = out/'scratch'
        work.mkdir(parents=True)
        vectors, receipts = [], []
        predict, receipt = snap.positive_probability, cursor.receipt

        def capture(model, frame):
            p = predict(model, frame)
            if isinstance(model, GeneratedGroups) or isinstance(
                    getattr(model, 'named_steps', {}).get('model'), RandomForestClassifier):
                assert isinstance(model, GeneratedGroups) == grouped
                vectors.append((p.shape, p.dtype.str, p.tobytes()))
            return p

        def record(*args, **kwargs):
            value = receipt(*args, **kwargs)
            receipts.append(value)
            return value

        def forbidden(*args, **kwargs):
            raise AssertionError('full forest inference in grouped path')

        with RawProjectLoader(root, rec, pins, scratch_root=work, staging_only=False) as loader, \
                patch.object(RandomForestClassifier, 'predict_proba', forbidden if grouped else ordinal), \
                patch.object(snap, 'positive_probability', capture), patch.object(cursor, 'receipt', record):
            _, _, stats = run_fixture(loader, job, out/'reports', work, out/'journal',
                                      grouped_rf=grouped)
        assert stats['rf_saves'] == 12 and stats['rf_loads'] == 125
        assert len(vectors) == 137 and len(receipts) == 40
        assert not list(work.rglob('*.pkl'))
        return vectors, receipts

    reference = run(False)
    assert run(True) == reference
