"""pytest configuration — registers custom marks."""

import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "slow: marks tests that load the real model checkpoint (deselect with -m 'not slow')",
    )
    config.addinivalue_line(
        "markers",
        "live: marks tests that require ANTHROPIC_API_KEY and make real network calls",
    )
