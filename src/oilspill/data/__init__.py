"""Dataset access layer.

Readers for DARTIS and M4D that load annotations in their ORIGINAL format,
split management (scene-level, leakage-safe), and PyTorch Dataset classes.
Bounding boxes and segmentation masks are kept as distinct annotation types.
"""
