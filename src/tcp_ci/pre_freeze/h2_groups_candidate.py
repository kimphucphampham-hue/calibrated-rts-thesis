"""Private to one generated spool stratum. Never read external pickles."""
import hashlib
import pickle
import zlib

import pandas as pd

from src.tcp_ci.rq2_h2_postselection_reporting import GROUP_FIELDS, _pool_h2


class H2Groups:
    """Reuse the spool connection. Keep only group keys and counts across targets."""
    def __init__(self, db):
        self.db = db
        self.keys = {}
        self.counts = {}
        db.execute('CREATE TABLE h2_rows (g INTEGER, build INTEGER, payload BLOB, '
                   'digest BLOB, PRIMARY KEY(g,build))')

    def append(self, arm, rows):
        for row in rows:
            key = (arm, tuple(row[k] for k in GROUP_FIELDS))
            g = self.keys.setdefault(key, len(self.keys))
            payload = zlib.compress(pickle.dumps(row, protocol=5), 1)
            self.db.execute('INSERT INTO h2_rows VALUES (?,?,?,?)',
                            (g, row['build_index'], payload, hashlib.sha256(payload).digest()))
            self.counts[g] = self.counts.get(g, 0) + 1

    def _rows(self, arm, key):
        g = self.keys[arm, key]
        rows = []
        query = 'SELECT build,payload,digest FROM h2_rows WHERE g=? ORDER BY build'
        for index, payload, digest in self.db.execute(query, (g,)):
            if hashlib.sha256(payload).digest() != digest:
                raise ValueError('H2 group fingerprint mismatch')
            row = pickle.loads(zlib.decompress(payload))
            if row['build_index'] != index or tuple(row[k] for k in GROUP_FIELDS) != key:
                raise ValueError('H2 group identity mismatch')
            rows.append(row)
        if len(rows) != self.counts[g]:
            raise ValueError('Incomplete H2 group')
        return rows

    def project(self, arm, statuses):
        # Keep the original pandas reductions and full fallback denominators.
        keys = sorted(key for a, key in self.keys if a == arm)
        for key in keys:
            yield _pool_h2(self._rows(arm, key), statuses).project_metrics.assign(arm=arm)

    def frames(self, arms):
        # Same outer arm order and inner sort as the in-memory report.
        for arm in arms:
            for key in sorted(key for a, key in self.keys if a == arm):
                yield pd.DataFrame(self._rows(arm, key)).assign(arm=arm)
