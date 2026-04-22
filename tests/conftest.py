# tests/conftest.py
"""Pytest configuration for vllm-jepa tests."""

import pytest

# Configure pytest-asyncio to auto-mode (auto-discover async tests)
pytest_plugins = ("pytest_asyncio",)


def pytest_configure(config):
    """Configure pytest markers."""
    config.addinivalue_line(
        "markers", "asyncio: mark test as async"
    )
