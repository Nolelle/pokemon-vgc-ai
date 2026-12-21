import hashlib
import json

import pytest

from selfplay.v5_depth_resume import NEW, OLD, verify_catalog


def test_only_reviewed_catalog_pin_may_differ():
    raw = json.dumps({"generated_from": {"showdown_commit": NEW}, "format": "doubles"}).encode()
    expected = hashlib.sha256(raw.replace(NEW.encode(), OLD.encode())).hexdigest()
    verify_catalog(raw, expected)
    with pytest.raises(ValueError):
        verify_catalog(raw.replace(b"doubles", b"singles"), expected)
    with pytest.raises(ValueError):
        verify_catalog(raw.replace(NEW.encode(), b"unknown"), expected)
