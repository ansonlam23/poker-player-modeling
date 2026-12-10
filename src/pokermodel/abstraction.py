"""Hand groupings ("buckets") for the heads-up solver.

The solver (slumbot2019) stores one entry per hand on each street: canonical
board index times the number of hole-card pairs, plus the pair's index. Its own
tools build the flop and turn buckets with k-means. The river is done here
instead, because its tool holds every river hand in RAM at once (2.8 billion of
them, 11 GB). River hands get one bucket per distinct strength, where strength
is wins minus losses against every other possible hand, so streaming through
the file in chunks is enough.
"""

from pathlib import Path

import numpy as np

CHUNK = 50_000_000
# shorts are shifted by this much so they can index a lookup table
OFFSET = 32768


def read_features(path):
    """(number of features per hand, memmap of the int16 values)."""
    count = int(np.fromfile(path, dtype="<i4", count=1)[0])
    values = np.memmap(path, dtype="<i2", mode="r", offset=4)
    return count, values


def write_buckets(buckets, out_dir, game, bucketing, street, num_buckets, max_street=3):
    out_dir = Path(out_dir)
    stem = f"{game}.13.4.{max_street}.{bucketing}.{street}"
    np.asarray(buckets, dtype="<u2").tofile(out_dir / f"buckets.{stem}")
    np.array([num_buckets], dtype="<i4").tofile(out_dir / f"num_buckets.{stem}")


def kmeans_buckets(features_path, out_dir, game, bucketing, street, k, seed=0):
    """Cluster hands by their features (quantiles of river strength over the runouts).

    L2 distance between sorted quantiles is close to the earth mover's distance
    between the two strength distributions, so hands that tend to end up
    equally strong share a bucket even if they get there differently. Each
    distinct feature vector is clustered once, weighted by how many hands have
    it. Buckets are numbered from weakest to strongest (by mean quantile).
    """
    from sklearn.cluster import MiniBatchKMeans

    count, values = read_features(features_path)
    rows = np.asarray(values).reshape(-1, count)
    keys = np.zeros(len(rows), dtype=np.int64)
    for j in range(count):
        keys = keys * 2048 + (rows[:, j].astype(np.int64) + 1024)
    unique, first, inverse, weights = np.unique(keys, return_index=True, return_inverse=True, return_counts=True)
    points = rows[first].astype(np.float32)
    model = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=8192, n_init=3, max_iter=200)
    labels = model.fit_predict(points, sample_weight=weights)
    rank = np.argsort(np.argsort(model.cluster_centers_.mean(axis=1)))
    buckets = rank[labels][inverse]
    write_buckets(buckets, out_dir, game, bucketing, street, k)
    return len(unique)


def unique_buckets(features_path, out_dir, game, bucketing, street, max_street=3):
    """Write a buckets file with one bucket per distinct value, weakest first. Returns the bucket count."""
    count, values = read_features(features_path)
    if count != 1:
        raise ValueError(f"expected one feature per hand, got {count}")
    seen = np.zeros(65536, dtype=bool)
    for start in range(0, len(values), CHUNK):
        seen[values[start : start + CHUNK].astype(np.int64) + OFFSET] = True
    table = (np.cumsum(seen) - 1).astype(np.uint16)
    num_buckets = int(seen.sum())

    out_dir = Path(out_dir)
    stem = f"{game}.13.4.{max_street}.{bucketing}.{street}"
    buckets = np.memmap(out_dir / f"buckets.{stem}", dtype="<u2", mode="w+", shape=len(values))
    for start in range(0, len(values), CHUNK):
        chunk = values[start : start + CHUNK].astype(np.int64) + OFFSET
        buckets[start : start + CHUNK] = table[chunk]
    buckets.flush()
    np.array([num_buckets], dtype="<i4").tofile(out_dir / f"num_buckets.{stem}")

    # The trainer computes river strength itself (see solver/slumbot2019.patch)
    # and only needs this value -> bucket table, under the name "otf<bucketing>".
    np.asarray(table, dtype="<i4").tofile(out_dir / f"otf_table.{game}.otf{bucketing}")
    np.array([num_buckets], dtype="<i4").tofile(out_dir / f"num_buckets.{game}.13.4.{max_street}.otf{bucketing}.{street}")
    return num_buckets
