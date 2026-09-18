"""Dataset loaders. Every loader emits the §5 contract or fails loudly."""

from __future__ import annotations

from src.data.loaders.amazon import AmazonLoader
from src.data.loaders.base import BaseLoader, LoaderError
from src.data.loaders.generic_csv import GenericCSVLoader
from src.data.loaders.yelp import YelpLoader

LOADERS: dict[str, type[BaseLoader]] = {
    "amazon": AmazonLoader,
    "yelp": YelpLoader,
    "csv": GenericCSVLoader,
}


def get_loader(name: str) -> BaseLoader:
    try:
        return LOADERS[name]()
    except KeyError as exc:
        raise LoaderError(
            f"Unknown loader {name!r}. Available: {sorted(LOADERS)} (or 'synthetic', "
            "which is generated rather than loaded — see src/data/synthetic.py)."
        ) from exc


__all__ = ["BaseLoader", "LoaderError", "AmazonLoader", "YelpLoader", "GenericCSVLoader", "LOADERS", "get_loader"]
