"""Polite, retrying HTTP fetcher. Knows nothing about parsing."""
from __future__ import annotations

import logging
import random
import time
from typing import Callable

import requests

log = logging.getLogger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
TIMEOUT_SECONDS = 30
MAX_ATTEMPTS = 3
POLITENESS_DELAY = 1.0


class FetchError(RuntimeError):
    """A URL could not be retrieved within MAX_ATTEMPTS."""


def fetch(
    url: str,
    *,
    session: requests.Session | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Return the response body, retrying transient failures.

    `session` and `sleep` are injected so tests run offline and instantly.
    """
    sess = session if session is not None else requests.Session()
    headers = {"User-Agent": USER_AGENT, "Accept-Language": "en"}
    last: Exception | None = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = sess.get(url, headers=headers, timeout=TIMEOUT_SECONDS)
            response.raise_for_status()
            return response.text
        except Exception as exc:  # noqa: BLE001 - retry on any transport failure
            last = exc
            log.warning("fetch attempt %d/%d failed for %s: %s",
                        attempt, MAX_ATTEMPTS, url, exc)
            if attempt < MAX_ATTEMPTS:
                sleep(2 ** (attempt - 1) + random.random())

    raise FetchError(f"gave up after {MAX_ATTEMPTS} attempts: {url}") from last
