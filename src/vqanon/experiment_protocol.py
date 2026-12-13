"""Strict semantic comparison of JSON experiment plans when resuming."""
import json
from pathlib import Path


def verify_saved_plan(path,plan):
    # JSON turns tuples into lists. Compare serialized semantics rather than
    # rejecting an unchanged plan merely because of its in-memory container.
    expected=json.loads(json.dumps(plan,allow_nan=False))
    actual=json.loads(Path(path).read_text(encoding='utf-8'))
    if actual!=expected:
        keys=sorted(k for k in set(actual)|set(expected) if actual.get(k)!=expected.get(k))
        raise ValueError('Saved experiment plan differs in: '+', '.join(keys))
