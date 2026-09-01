#!/usr/bin/env python3
"""Deterministic per-stimulus seeding.

Most generators draw noise carriers (masking noise, notched noise, jitter) from
the global RNG. Without seeding, the same row of meta/<illusion>.csv renders
different audio on every run, so a reader cannot regenerate the dataset and
compare against published numbers.

Seeding from the stimulus id -- rather than once per process -- makes each
stimulus independently reproducible regardless of generation order, worker
count, or which subset is being rendered. Re-rendering one stimulus reproduces
it exactly; rendering it inside a 64-way parallel sweep gives the same result.
"""
import hashlib
import random
import numpy as np

SALT = "auditory-illusion-benchmark/v1"


def seed_for(stimulus_id: str) -> int:
    """Stable 32-bit seed derived from the stimulus id."""
    h = hashlib.sha256(f"{SALT}|{stimulus_id}".encode("utf-8")).digest()
    return int.from_bytes(h[:4], "big")


def seed_stimulus(stimulus_id: str) -> int:
    """Seed the global numpy and stdlib RNGs for this stimulus. Returns the seed."""
    s = seed_for(stimulus_id)
    np.random.seed(s)
    random.seed(s)
    return s
