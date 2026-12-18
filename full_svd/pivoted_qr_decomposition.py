import numpy as np
from .householder_transormation import householder_vector


def pivoted_qr(C):
    """
    Full QR factorization with column pivoting.
    """

    R = np.array(C, dtype=np.float64, copy=True)
    m, n = R.shape

    Q = np.eye(m)
    permutation = np.arange(n)

    for k in range(min(m, n)):

        # Find the column with the largest remaining norm
        norms = np.linalg.norm(R[k:, k:], axis=0)
        pivot = k + np.argmax(norms)

        # Column pivoting
        R[:, [k, pivot]] = R[:, [pivot, k]]

        permutation[[k, pivot]] = permutation[[pivot, k]]

        # Householder transformation
        x = R[k:, k]
        v = householder_vector(x)

        R[k:, k:] -= 2 * np.outer(v, v @ R[k:, k:])

        # Accumulate orthogonal transformations
        Q[:, k:] -= 2 * np.outer(Q[:, k:] @ v, v)

    return Q, R, permutation

if __name__ == "__main__":

    C = np.array([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9],
        [2, 3, 5]
    ], dtype=float)

    Q, R, permutation = pivoted_qr(C)

    print("Q:")
    print(Q)

    print("R:")
    print(R)

    print("Permutation:", permutation)

    print("Orthogonality error:",
          np.linalg.norm(Q.T @ Q - np.eye(4)))

    print("Reconstruction error:",
          np.linalg.norm(C[:, permutation] - Q @ R))