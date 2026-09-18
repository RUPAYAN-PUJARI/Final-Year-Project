"""TrustLens — trust-weighted sentiment analysis of e-commerce reviews."""

import os

# `transformers` probes for a TensorFlow backend on import. We never use one,
# and on a machine where TF is installed against a different numpy ABI that
# probe raises a native access violation. Opt out before anything imports it.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
# Tokenizers' Rust threads deadlock warnings under pytest and joblib forks.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

__version__ = "1.0.0"
