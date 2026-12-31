"""Typed configuration for the planted multi-label process.

Values are loaded from ``config/settings.yaml`` and validated with pydantic, so the
label count, base rates, planted correlations, names, and seeds are proven consistent
before any data is generated. The path is resolved from this file, so loading works
regardless of the current working directory (notebooks run from ``notebooks/``).
"""

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "settings.yaml"


class CorrelationSpec(BaseModel):
    """One planted pairwise correlation between two distinct labels."""

    label_a: int = Field(ge=0)
    label_b: int = Field(ge=0)
    rho: float = Field(ge=-1.0, le=1.0)


class Settings(BaseSettings):
    """Validated knobs for the generator, the models, and the arena."""

    model_config = SettingsConfigDict(yaml_file=DEFAULT_CONFIG_PATH, extra="forbid")

    seed: int = 7
    n_samples: int = Field(default=5000, gt=0)
    n_features: int = Field(default=20, gt=0)
    n_labels: int = Field(default=6, gt=1)
    base_rates: list[float] = Field(default_factory=lambda: [0.55, 0.45, 0.35, 0.25, 0.12, 0.06])
    label_names: list[str] = Field(
        default_factory=lambda: [
            "billing",
            "cancellation",
            "technical",
            "outage",
            "sales",
            "feedback",
        ]
    )
    feature_signal: float = Field(default=1.0, ge=0.0)
    label_signal: float = Field(default=1.5, ge=0.0)
    correlations: list[CorrelationSpec] = Field(default_factory=list)
    test_size: float = Field(default=0.3, gt=0.0, lt=1.0)
    default_threshold: float = Field(default=0.5, gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def _check_consistency(self) -> "Settings":
        if len(self.base_rates) != self.n_labels:
            raise ValueError(f"base_rates must have exactly {self.n_labels} entries")
        if len(self.label_names) != self.n_labels:
            raise ValueError(f"label_names must have exactly {self.n_labels} entries")
        if any(not 0.0 < rate < 1.0 for rate in self.base_rates):
            raise ValueError("each base rate must lie strictly in (0, 1)")
        for spec in self.correlations:
            if spec.label_a >= self.n_labels or spec.label_b >= self.n_labels:
                raise ValueError("correlation label index is out of range")
            if spec.label_a == spec.label_b:
                raise ValueError("a correlation must be between two distinct labels")
        return self

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Read values from the YAML file, letting explicit init arguments win."""
        return (init_settings, YamlConfigSettingsSource(settings_cls))


def load_settings(path: Path | None = None) -> Settings:
    """Load and validate settings from a YAML file (defaults to config/settings.yaml)."""
    config_path = path or DEFAULT_CONFIG_PATH
    raw: dict[str, Any] = yaml.safe_load(config_path.read_text())
    return Settings(**raw)
