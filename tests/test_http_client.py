import pytest

from puma_rag.http_client import USER_AGENT, FetchError, fetch


class FakeResponse:
    def __init__(self, text="ok", status=200):
        self.text, self.status_code = text, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeSession:
    """Returns queued outcomes in order; records calls."""

    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), []

    def get(self, url, headers=None, timeout=None):
        self.calls.append({"url": url, "headers": headers, "timeout": timeout})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_sends_browser_user_agent_because_default_python_ua_is_blocked():
    s = FakeSession([FakeResponse("body")])
    fetch("https://eu.puma.com/x", session=s, sleep=lambda _: None)
    assert "Mozilla/5.0" in s.calls[0]["headers"]["User-Agent"]
    assert s.calls[0]["timeout"] == 30


def test_retries_transient_failure_then_succeeds():
    # 3 of 4 eu.puma.com fetches failed with DNS timeouts during research.
    s = FakeSession([OSError("timeout"), OSError("timeout"), FakeResponse("body")])
    assert fetch("https://eu.puma.com/x", session=s, sleep=lambda _: None) == "body"
    assert len(s.calls) == 3


def test_raises_fetch_error_after_three_attempts():
    s = FakeSession([OSError("t"), OSError("t"), OSError("t")])
    with pytest.raises(FetchError) as e:
        fetch("https://eu.puma.com/x", session=s, sleep=lambda _: None)
    assert "https://eu.puma.com/x" in str(e.value)
    assert len(s.calls) == 3


def test_backoff_delays_grow_between_attempts():
    delays = []
    s = FakeSession([OSError("t"), OSError("t"), FakeResponse("body")])
    fetch("https://x/y", session=s, sleep=delays.append)
    assert len(delays) == 2
    assert delays[1] > delays[0]


def test_user_agent_constant_is_browser_like():
    assert USER_AGENT.startswith("Mozilla/5.0")
