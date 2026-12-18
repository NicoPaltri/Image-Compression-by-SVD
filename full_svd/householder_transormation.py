import numpy as np


def householder_vector(x):
    """
    Compute the normalized Householder vector associated with x.
    """
    x = np.asarray(x, dtype=np.float64)

    norm_x = np.linalg.norm(x)

    if norm_x == 0:
        return np.zeros_like(x)

    sign = 1 if x[0] >= 0 else -1

    w = x.copy()
    w[0] += sign * norm_x

    v = w / np.linalg.norm(w)

    return v


if __name__ == "__main__":
    x = np.array([4, 3, 2]) 
        
    v = householder_vector(x)   
        
    H = np.eye(len(x)) - 2 * np.outer(v, v) 
        
    print("Householder vector:", v) 
    print("Transformed vector:", H @ x) 
    print("Orthogonality error:",   
        np.linalg.norm(H.T @ H - np.eye(len(x)))) 