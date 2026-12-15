"""Ports of published prompt-injection detectors, each exposing score(...) -> np.ndarray (higher = more likely injected).

No code from the baselines' repositories is imported or executed here: every module re-implements the logic from the
authors' source read as text, and cites file and line for each formula and constant it copies.
"""
