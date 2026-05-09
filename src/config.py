"""Lightweight YAML config loader with attribute-style access."""
import yaml


class Config:
    """Recursive attribute-access wrapper around a nested dict."""

    def __init__(self, data: dict):
        object.__setattr__(self, "_data", data if data is not None else {})

    def __getattr__(self, key: str):
        try:
            val = object.__getattribute__(self, "_data")[key]
        except KeyError:
            raise AttributeError(f"Config has no key '{key}'")
        return Config(val) if isinstance(val, dict) else val

    def get(self, key: str, default=None):
        val = object.__getattribute__(self, "_data").get(key, default)
        return Config(val) if isinstance(val, dict) else val

    def __contains__(self, key: str) -> bool:
        return key in object.__getattribute__(self, "_data")

    def to_dict(self) -> dict:
        return object.__getattribute__(self, "_data")

    def __repr__(self) -> str:
        return f"Config({object.__getattribute__(self, '_data')!r})"


def load_config(path: str) -> Config:
    with open(path, "r") as f:
        data = yaml.safe_load(f) or {}
    return Config(data)
