import numpy as np
import scipy as sp

from simkit.orthonormalize import orthonormalize

def switch_subspace_average_cubature(subspace_inds, z, z_dot, B, Bs, cIs, cWs, X, T,  M=None):
        if M is None:
            M = sp.sparse.identity(B.shape[0])
        B_x0 = B @ z
        B_zdot = B @ z_dot

        B_new = np.concatenate(Bs[subspace_inds], axis=1)
        B_new = np.concatenate((B_new, B_x0, B_zdot), axis=1)
        B_new = orthonormalize(B_new, M=M, threshold=1e-6)


        t = np.zeros((T.shape[0], len(subspace_inds)))
        for i in range(len(subspace_inds)):
            t[cIs[subspace_inds[i]], i] = cWs[subspace_inds[i]]
        t = t / len(subspace_inds)
        t = np.sum(t, axis=1)
        cI = np.where(t > 0)[0]
        cW = t[cI]   

        z =  B_new.T @ M @ B @ z
        z_dot = B_new.T @ M @ B @ z_dot


        return z, z_dot, B_new, cI, cW