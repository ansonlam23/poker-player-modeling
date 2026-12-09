"""predict_proba for a fitted HistGradientBoostingClassifier, a few rows at a time.

sklearn walks each tree with its own Python-level call, which is fine for
big batches and slow for the one-row predictions a simulation makes (400+
trees, ~25 ms a row). This walks every tree at once with numpy instead. A
test checks it against sklearn's predict_proba.
"""

import numpy as np


class FastTrees:
    def __init__(self, model):
        trees = [tree for per_iteration in model._predictors for tree in per_iteration]
        self.n_classes = len(model._predictors[0])
        sizes = [len(t.nodes) for t in trees]
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        owner = np.repeat(starts, sizes)
        nodes = np.concatenate([t.nodes for t in trees])

        bitsets = [t.raw_left_cat_bitsets for t in trees]
        bit_sizes = [len(b) for b in bitsets]
        bit_starts = np.concatenate([[0], np.cumsum(bit_sizes)[:-1]])
        # a spare zero row so numeric nodes can index it harmlessly
        self.bitsets = np.concatenate(bitsets + [np.zeros((1, 8), dtype=np.uint32)]).astype(np.int64)

        self.roots = starts
        self.feature = nodes["feature_idx"].astype(np.int64)
        self.threshold = nodes["num_threshold"]
        self.left = nodes["left"].astype(np.int64) + owner
        self.right = nodes["right"].astype(np.int64) + owner
        self.leaf = nodes["is_leaf"].astype(bool)
        self.value = nodes["value"]
        self.missing_left = nodes["missing_go_to_left"].astype(bool)
        self.categorical = nodes["is_categorical"].astype(bool)
        self.bitset_row = nodes["bitset_idx"].astype(np.int64) + np.repeat(bit_starts, sizes)
        self.bitset_row[~self.categorical] = len(self.bitsets) - 1
        self.baseline = np.asarray(model._baseline_prediction, dtype=np.float64).ravel()

    def raw(self, x):
        x = np.asarray(x, dtype=np.float64)
        rows = np.arange(len(x))[:, None]
        node = np.tile(self.roots, (len(x), 1))
        while True:
            leaf = self.leaf[node]
            if leaf.all():
                break
            value = x[rows, self.feature[node]]
            missing = np.isnan(value)
            go_left = value <= self.threshold[node]
            cat = self.categorical[node] & ~missing
            if cat.any():
                category = np.where(cat, value, 0).astype(np.int64)
                words = self.bitsets[self.bitset_row[node], category >> 5]
                in_set = ((words >> (category & 31)) & 1).astype(bool)
                go_left = np.where(cat, in_set, go_left)
            go_left = np.where(missing, self.missing_left[node], go_left)
            step = np.where(go_left, self.left[node], self.right[node])
            node = np.where(leaf, node, step)
        totals = self.value[node].reshape(len(x), -1, self.n_classes).sum(axis=1)
        return totals + self.baseline

    def predict_proba(self, x):
        raw = self.raw(x)
        raw -= raw.max(axis=1, keepdims=True)
        e = np.exp(raw)
        return e / e.sum(axis=1, keepdims=True)
