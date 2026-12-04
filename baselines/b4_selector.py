"""B4 posterior scoring for a candidate-by-generated-test passing matrix.

Implements Algorithm 1 / Eq. (10) of Chen et al., ASE 2024. Candidate and
test groups are defined by identical rows of the binary passing matrix.
"""

from collections import defaultdict
from math import lgamma


def _log_beta(successes, total, alpha=1, beta=1):
    a = successes + alpha
    b = total - successes + beta
    return lgamma(a) + lgamma(b) - lgamma(a + b)


def rank_b4(matrix, beta_0=1e4, alpha_xy=1e3):
    """Return (zero-based candidate-index group, log score) in rank order."""
    if not matrix:
        raise ValueError("passing matrix must contain candidates")
    width = len(matrix[0])
    if width == 0 or any(len(row) != width for row in matrix):
        raise ValueError("passing matrix must have a nonzero, uniform test count")
    if beta_0 <= 0 or alpha_xy <= 0:
        raise ValueError("Beta prior parameters must be positive")

    groups = defaultdict(list)
    for index, row in enumerate(matrix):
        pattern = tuple(row)
        if any(value not in (0, 1, False, True) for value in pattern):
            raise ValueError("passing matrix must be binary")
        groups[pattern].append(index)

    n = len(matrix)
    scores = []
    for pattern, members in groups.items():
        other_rows = [row for index, row in enumerate(matrix) if index not in members]
        passed_tests = [j for j, value in enumerate(pattern) if value]
        failed_tests = [j for j, value in enumerate(pattern) if not value]
        e1_total = len(other_rows) * len(passed_tests)
        e0_total = len(other_rows) * len(failed_tests)
        e1_pass = sum(row[j] for row in other_rows for j in passed_tests)
        e0_pass = sum(row[j] for row in other_rows for j in failed_tests)
        score = (
            _log_beta(len(members), n, alpha=alpha_xy)
            + _log_beta(len(passed_tests), width, alpha=alpha_xy)
            + _log_beta(e1_pass, e1_total)
            + _log_beta(e0_pass, e0_total, beta=beta_0)
        )
        scores.append((members, score))
    return sorted(scores, key=lambda item: item[1], reverse=True)
