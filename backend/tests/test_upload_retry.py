"""_upload_folder_hb retry behaviour."""
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from blockquant.runner import hub  # noqa: E402


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(hub.time, "sleep", lambda s: None)


class _Api:
    """upload_folder that fails a given number of times, then succeeds."""

    def __init__(self, fails, exc):
        self.fails, self.exc, self.calls = fails, exc, 0

    def upload_folder(self, **_):
        self.calls += 1
        if self.calls <= self.fails:
            raise self.exc


def _http(code):
    e = Exception(f"{code} from hub")
    e.response = types.SimpleNamespace(status_code=code)
    return e


def test_a_transient_error_is_retried_and_the_upload_survives():
    api = _Api(2, _http(429))
    hub._upload_folder_hb(api, "/out", "org/repo", "4.5")
    assert api.calls == 3


def test_a_server_error_is_retried():
    api = _Api(1, _http(503))
    hub._upload_folder_hb(api, "/out", "org/repo", "4.5")
    assert api.calls == 2


def test_a_dropped_connection_is_retried():
    api = _Api(1, ConnectionError("reset by peer"))
    hub._upload_folder_hb(api, "/out", "org/repo", "4.5")
    assert api.calls == 2


@pytest.mark.parametrize("code", [400, 401, 403, 404, 413])
def test_errors_that_cannot_come_good_fail_on_the_first_try(code):
    api = _Api(99, _http(code))
    with pytest.raises(Exception):
        hub._upload_folder_hb(api, "/out", "org/repo", "4.5")
    assert api.calls == 1


def test_it_gives_up_eventually_and_raises_the_real_error():
    api = _Api(99, _http(429))
    with pytest.raises(Exception, match="429"):
        hub._upload_folder_hb(api, "/out", "org/repo", "4.5")
    assert api.calls == hub._UPLOAD_TRIES


def test_a_clean_upload_does_not_retry():
    api = _Api(0, _http(429))
    hub._upload_folder_hb(api, "/out", "org/repo", "4.5")
    assert api.calls == 1
