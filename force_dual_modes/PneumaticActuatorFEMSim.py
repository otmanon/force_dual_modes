
from numpy import reshape
from simkit.normals import normals
from simkit.simplex_vertex_averaging_matrix import simplex_vertex_averaging_matrix
from .AdaptiveElasticFEMSim import *

class PneumaticActuatorFEMSim(AdaptiveElasticFEMSim):

    def __init__(self, E, X : np.ndarray, T : np.ndarray, B : np.ndarray | sp.sparse.csc_matrix =None, cI : np.ndarray=None,  cW : np.ndarray=None, p :ElasticFEMSimParams =ElasticFEMSimParams(), x0=None):
        """
        Parameters
        ----------
        p : ElasticFEMSimParams
            Parameters of the elastic system
        """
        super().__init__( X, T, B, cI, cW, p, x0)

        dim = X.shape[1]
        self.E = E

        M = massmatrix(X=X, T=E)
        Me = sp.sparse.kron(M, sp.sparse.identity(dim))
        
        N = normals(X, E)[:, :, None]
        Nmat = sp.sparse.block_diag(N)
        
        vol = volume(X, E)
        # Vol = sp.sparse.diags(vol)
        Av = simplex_vertex_averaging_matrix(E, X.shape[0], vol)
        Ave = sp.sparse.kron(Av, sp.sparse.identity(dim))
        
        D = Me @ (Ave @ Nmat).toarray()

        self.D = D
        self.BD = self.B.T @ D   
        
        return
        
    
    def step(self, z : np.ndarray, z_dot : np.ndarray, actuation : np.ndarray):
        
        X = (self.x0 + self.B @ z).reshape(-1, self.dim)
        N = normals(X, self.E)[:, :, None]
        Nmat = sp.sparse.block_diag(N)
        M = massmatrix(X=X, T=self.E)
        Me = sp.sparse.kron(M, sp.sparse.identity(self.dim))
        
        vol = volume(X, self.E)
        Av = simplex_vertex_averaging_matrix(self.E, X.shape[0], vol)
        Ave = sp.sparse.kron(Av, sp.sparse.identity(self.dim))
        
        D = Me @ (Ave @ Nmat).toarray()
        self.D = D
        z_next = super().step(z, z_dot, Bb_ext=self.B.T @ D @ actuation)
        return z_next
    


