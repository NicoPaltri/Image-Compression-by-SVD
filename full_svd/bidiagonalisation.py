import numpy as np
from .householder_transormation import householder_vector

def bidiagonalization(A):
    """
    For each iteration we compute:
    - Left Householder: cancel under-diagonal elementes
    - Right Householder: cancel over-overdiagonal elements
    """

    B = np.array(A, dtype=np.float64, copy=True)
    m, n = B.shape

    Q_right = np.eye(n)

    for k in range(min(m, n)):

        # Left Householder
        x = B[k:, k]
        v = householder_vector(x)

        B[k:, k:] -= 2 * np.outer(v, v @ B[k:, k:])

        # Right Householder
        if k < n - 1:

            x = B[k, k+1:]
            v = householder_vector(x)

            B[k:, k+1:] -= 2 * np.outer(
                B[k:, k+1:] @ v, v
            )

            # Accumulate right transformations
            Q_right[:, k+1:] -= 2 * np.outer(
                Q_right[:, k+1:] @ v, v
            )

    return B, Q_right

if __name__ == "__main__":
    A = np.array([
            [1, 2, 3],
            [4, 5, 6],
            [7, 8, 9],
            [2, 3, 5]
        ], dtype=float)

    B, Q_right = bidiagonalization(A)

    print("Bidiagonal matrix:")
    print(B)

    print("Orthogonality error:",
        np.linalg.norm(Q_right.T @ Q_right - np.eye(3)))

    print("Transformation error:",
            np.linalg.norm(
                B.T @ B - Q_right.T @ A.T @ A @ Q_right
        ))

    T = B.T @ B

    print("Tridiagonal matrix:")
    print(T)