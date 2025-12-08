
import numpy as np

from simkit.pairwise_displacement import pairwise_displacement

def winding_number(q, X, E):
    """
    
    Parameters
    ----------
    q : (n, 2) array
        The query points
    X : (m, 2) array
        The vertices of the mesh
    E : (t, 2) array
        The edges of the mesh
    
    """

    n = q.shape[0]
    m = X.shape[0]
    t = E.shape[0]
    
    # Get the edges
    XE = X[E].reshape(-1, 2, 2)
    
    xe = XE.reshape(-1, 2)

    d = pairwise_displacement(q, xe)
    D = d.reshape(n, t, 2, 2)
    a = D[:, :, 0]
    b = D[:, :, 1]

    tantheta = a[:, :, 0] * b[:, :, 1] - a[:, :, 1] * b[:, :, 0]
    tantheta /= (a[:, :, 0] * b[:, :, 0] + a[:, :, 1] * b[:, :, 1])
    theta = np.arctan(tantheta)
    
    w = np.sum(theta, axis=1) / (2 * np.pi)
 

    return w