"""Shared fixtures: the planted settings and one generated dataset per test session."""

import pytest

from src.config import Settings, load_settings
from src.data.generate import MultiLabelData, generate


@pytest.fixture(scope="session")
def settings() -> Settings:
    return load_settings()


@pytest.fixture(scope="session")
def data(settings: Settings) -> MultiLabelData:
    return generate(settings)
