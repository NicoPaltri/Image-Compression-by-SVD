import numpy as np
import warnings

from .bidiagonalisation import bidiagonalization
from .qr_eigendecomposition import qr_eigendecomposition
from .pivoted_qr_decomposition import pivoted_qr


def full_svd(A, tol=1e-12, max_iter=10000):

    A = np.asarray(A, dtype=np.float64)
    m, n = A.shape

    # Handle wide matrices
    if m < n:
        Ut, S, Vtt = full_svd(A.T, tol, max_iter)
        return Vtt.T, S, Ut.T

    # 1. Bidiagonalization
    B, Q_right = bidiagonalization(A)

    # 2. Tridiagonal matrix
    T = B.T @ B

    # 3. QR eigendecomposition
    eigenvalues, W = qr_eigendecomposition(T, tol, max_iter)

    # 4. Right singular vectors
    V = Q_right @ W

    # 5. Construct C
    C = A @ V

    # 6. Full pivoted QR
    U, R, permutation = pivoted_qr(C)

    # 7. Apply column permutation
    V = V[:, permutation]

    # 8. Extract singular values
    diagonal = np.diag(R).copy()
    S = np.abs(diagonal)

    # Check that R is numerically diagonal
    R_off = R.copy()
    np.fill_diagonal(R_off, 0)

    norm_R = np.linalg.norm(R)

    if norm_R > 0:
        if np.linalg.norm(R_off) / norm_R > 1e-6:
            warnings.warn("R is not sufficiently diagonal")

    # 9. Correct signs of U
    signs = np.where(diagonal < 0, -1.0, 1.0)
    U[:, :n] *= signs

    # 10. Sort singular triplets in descending order
    order = np.argsort(S)[::-1]

    S = S[order]
    U[:, :n] = U[:, order]
    V = V[:, order]

    return U, S, V.T

if __name__ == "__main__":

    A = np.array([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9],
        [2, 3, 5]
    ], dtype=float)

    U, S, Vt = full_svd(A)

    m, n = A.shape
    p = min(m, n)

    A_reconstructed = U[:, :p] @ np.diag(S) @ Vt[:p, :]

    print("Singular values:", S)

    print("Reference singular values:",
          np.linalg.svd(A, compute_uv=False))

    print("U shape:", U.shape)
    print("S shape:", S.shape)
    print("Vt shape:", Vt.shape)

    print("Reconstruction error:",
          np.linalg.norm(A - A_reconstructed))

    print("U orthogonality error:",
          np.linalg.norm(U.T @ U - np.eye(m)))

    print("V orthogonality error:",
          np.linalg.norm(Vt @ Vt.T - np.eye(n)))