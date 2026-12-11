"""Group related emails using exact, label-independent shingle similarity."""

from collections.abc import Iterable, Sequence

import numpy as np
from scipy.sparse import csr_matrix

JACCARD_THRESHOLD = 0.75
SHINGLE_LENGTH = 3
_BATCH_SIZE = 128


class _Components:
    def __init__(self, size: int) -> None:
        self.parents = np.arange(size)

    def root(self, node: int) -> int:
        while self.parents[node] != node:
            self.parents[node] = self.parents[self.parents[node]]
            node = self.parents[node]
        return node

    def join(self, first: int, second: int) -> None:
        first_root, second_root = self.root(first), self.root(second)
        self.parents[max(first_root, second_root)] = min(first_root, second_root)

    def join_shared_values(self, values: Iterable[str]) -> None:
        earliest = {}
        for row, value in enumerate(values):
            if value:
                first = earliest.setdefault(value, row)
                if first != row:
                    self.join(first, row)

    def labels(self) -> np.ndarray:
        return np.fromiter((self.root(row) for row in range(len(self.parents))), dtype=np.int64)


def merge_source_families(texts: Sequence[str], templates: Sequence[str]) -> np.ndarray:
    """Join template IDs linked by exact text before dropping any duplicate rows."""
    if len(texts) != len(templates):
        raise ValueError("Each text must have a corresponding template identifier.")
    components = _Components(len(texts))
    components.join_shared_values(templates)
    components.join_shared_values(texts)
    return components.labels() + 1


def _shingle_incidence(texts: Iterable[str]) -> csr_matrix:
    vocabulary = {}
    columns = []
    row_offsets = [0]
    for text in texts:
        words = text.split()
        shingles = set(zip(*(words[offset:] for offset in range(SHINGLE_LENGTH))))
        columns.extend(vocabulary.setdefault(shingle, len(vocabulary)) for shingle in shingles)
        row_offsets.append(len(columns))
    return csr_matrix(
        (np.ones(len(columns), dtype=np.int32), columns, row_offsets),
        shape=(len(row_offsets) - 1, len(vocabulary)),
    )


def group_messages(texts: Iterable[str], source_families: Iterable[str] = ()) -> tuple[np.ndarray, int]:
    """Return connected-component IDs and the number of qualifying pairs."""
    shingles = _shingle_incidence(texts)
    document_count = shingles.shape[0]
    transposed = shingles.T.tocsr()
    sizes = np.diff(shingles.indptr)
    components = _Components(document_count)
    components.join_shared_values(source_families)

    pair_count = 0
    for start in range(0, document_count, _BATCH_SIZE):
        shared = (shingles[start:start + _BATCH_SIZE] @ transposed).tocoo()
        left = shared.row + start
        union = sizes[left] + sizes[shared.col] - shared.data
        matched = (left < shared.col) & (shared.data >= JACCARD_THRESHOLD * union)
        for first, second in zip(left[matched], shared.col[matched], strict=True):
            components.join(first, second)
        pair_count += int(np.count_nonzero(matched))

    return components.labels(), pair_count
