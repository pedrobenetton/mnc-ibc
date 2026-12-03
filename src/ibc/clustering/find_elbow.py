import numpy as np

def find_elbow(phi_values):
    """
    Elbow detection using the discrete second derivative.

    The elbow is the dimension where the decrease of Phi changes most
    abruptly, i.e. where the second difference
    Phi[d+1] - 2*Phi[d] + Phi[d-1] is largest (most convex point).

    Parameters
    ----------
    phi_values : list
        Phi for dimensions 1, 2, ..., d_max (in this order).

    Returns
    -------
    int
        Optimal dimension (1-based).
    """
    phi_values = np.asarray(phi_values, dtype=float)

    if phi_values.size < 3:
        raise ValueError("Elbow detection needs Phi for at least 3 dimensions (use -d >= 3).")

    second_diff = np.diff(phi_values, n=2)

    return int(np.argmax(second_diff)) + 2