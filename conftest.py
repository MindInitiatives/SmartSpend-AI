"""pytest configuration — registers custom marks."""

import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "slow: marks tests that load the real model checkpoint (deselect with -m 'not slow')",
    )
