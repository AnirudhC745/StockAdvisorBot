"""ML feature pipeline (ARCHITECTURE §13, Milestone 13+).

dataset.py builds training matrices strictly from the point-in-time store
(plus clearly-flagged bar-derived reconstruction); labels.py computes
forward excess-return labels from t+1 opens; validate.py provides purged
walk-forward splits with embargo and the leak detector. The meta-model
itself (model.py) is Milestone 14.
"""
