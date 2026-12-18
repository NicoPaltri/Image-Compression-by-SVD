import numpy as np


def qr_eigendecomposition(T, tol=1e-12, max_iter=10000):

    T = np.array(T, dtype=np.float64, copy=True)
    n = T.shape[0]

    W = np.eye(n)

    p = n
    iterations = 0

    scale = np.linalg.norm(T, ord=np.inf)

    while p > 1:

        # Deflation
        if np.linalg.norm(T[p-1, :p-1]) <= tol * scale:
            T[p-1, :p-1] = 0
            T[:p-1, p-1] = 0

            p -= 1
            continue

        if iterations >= max_iter:
            raise RuntimeError("QR algorithm did not converge")

        # Wilkinson shift
        a = T[p-2, p-2]
        b = T[p-1, p-2]
        c = T[p-1, p-1]

        delta = (a - c) / 2

        denominator = abs(delta) + np.hypot(delta, b)

        mu = c

        if denominator != 0:
            mu -= np.copysign(b**2 / denominator, delta)

        # QR iteration
        Q, R = np.linalg.qr(T[:p, :p] - mu * np.eye(p))

        T[:p, :p] = R @ Q + mu * np.eye(p)

        # Preserve numerical symmetry
        T[:p, :p] = (T[:p, :p] + T[:p, :p].T) / 2

        # Accumulate eigenvectors
        W[:, :p] = W[:, :p] @ Q

        iterations += 1

    eigenvalues = np.diag(T).copy()

    return eigenvalues, W

if __name__ == "__main__":

    T = np.array([
        [70, -130.598622, 0],
        [-130.598622, 251.882739, 2.90150094],
        [0, 2.90150094, 1.11726079]
    ])

    eigenvalues, W = qr_eigendecomposition(T)

    print("Eigenvalues:", eigenvalues)

    print("Orthogonality error:",
          np.linalg.norm(W.T @ W - np.eye(3)))

    print("Eigendecomposition error:",
          np.linalg.norm(
              T - W @ np.diag(eigenvalues) @ W.T
          ))

    print("Reference eigenvalues:",
          np.linalg.eigvalsh(T))