"""SSVR BrainBot: a local EEG and behavioral feature-analysis workbench.

This package is a clean reimplementation of the design in Aries Hilton's
June 15, 2023 article "Human Consciousness: A Classification and Regression,
Problem and Solution". It runs regression and classification in parallel on
the same EEG and behavioral features from recorded CSV data.

This is NOT a medical device. It never loads live EEG hardware, never scores
a person, and never outputs a GCS, CRS-R, or PCI value. It does not diagnose,
treat, detect, measure, or prove consciousness. It is a research workbench
for studying how EEG and behavioral features relate to labeled states and
values in recorded data.
"""

__version__ = "1.0.0"
__author__ = "Aries Hilton"
