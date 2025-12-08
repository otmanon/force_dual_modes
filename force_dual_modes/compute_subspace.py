import numpy as np
import scipy as sp
import simkit as sk


import enum

from .fold_in_vector_subspace import fold_in_vector_subspace
from .fold_vector_hessian import fold_vector_hessian

class Subspace(enum.Enum):
    full = 0
    force_dual_modal_analysis = 1
    force_dual_skinning_eigenmodes = 2
    def name(subspace):
        if subspace == Subspace.full:
            return "full"
        if subspace == Subspace.force_dual_modal_analysis:
            return "force_dual_modal_analysis"
        if subspace == Subspace.force_dual_skinning_eigenmodes:
            return "force_dual_skinning_eigenmodes"
        
        
def force_dual_subspace_diagonal_distribution( X, T, H, var_list, m, k, M=None, subspace_type=Subspace.force_dual_modal_analysis):
    r = len(var_list)
    Bs = np.empty(r, dtype=object)
    Ds = np.empty(r, dtype=object)
    Ws = np.empty(r, dtype=object)
    cIs = np.empty(r, dtype=object)
    cWs = np.empty(r, dtype=object)

    dim = X.shape[1]
    
    if subspace_type == Subspace.force_dual_modal_analysis:
        for i in range(len(var_list)):
            sigma_f = var_list[i]
            sigma_f_i = sp.sparse.diags(1.0/sigma_f.diagonal()**2)
            HiH = H @ sigma_f_i @ H.T
            Ds[i], Bs[i] = sk.eigs(HiH, m, M=M)
            Bs[i] = Bs[i].real
            Ws[i] = fold_in_vector_subspace(Bs[i], dim)
            cIi, cWi = sk.spectral_cubature(X, T, Ws[i], k)
            cIs[i] = cIi
            cWs[i] = cWi

    elif subspace_type == Subspace.force_dual_skinning_eigenmodes:
        for i in range(len(var_list)):
            sigma_f = var_list[i]
            sigma_f_i = sp.sparse.diags(1.0/sigma_f.diagonal()**2)
            
            HiH = H @ sigma_f_i @ H.T
            L = fold_vector_hessian(HiH, dim)
            Ms = fold_vector_hessian(M.tocsc(), dim)
            Ds[i], Ws[i] = sk.eigs(L, m, M=Ms)
            Ws[i] = Ws[i].real
            Bs[i] = sk.lbs_jacobian(X, Ws[i])
            cIi, cWi = sk.spectral_cubature(X, T, Ws[i], k)
            cIs[i] = cIi
            cWs[i] = cWi
    elif subspace_type == Subspace.full:
        Bs[i] = sp.sparse.identity(X.shape[0]*X.shape[1])
        Ws[i] = sp.sparse.identity(X.shape[0])
        Ds[i] = np.ones((X.shape[0], 1))
        cIs[i] = np.arange(T.shape[0])
        cWs[i] = sk.volume(X, T)
    return Bs, Ds, Ws, cIs, cWs


class Cubature(enum.Enum):
    spectral = 0
    full = 1
    def name(cubature):
        if cubature == Cubature.spectral:
            return "spectral"
        if cubature == Cubature.full:
            return "full"
        
def force_dual_cubature(X, T, Ws, k, cubature_type=Cubature.spectral):
    if cubature_type == Cubature.spectral:
        cI, cW = sk.spectral_cubature(X, T, np.concatenate(Ws, axis=1), k)
    if cubature_type == Cubature.full:
        cI = np.arange(T.shape[0])
        cW = sk.volume(X, T)
    return cI, cW
