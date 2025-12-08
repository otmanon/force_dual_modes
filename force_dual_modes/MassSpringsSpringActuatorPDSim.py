import numpy as np
import scipy as sp

from simkit.volume import volume


from ...solvers import BlockCoordSolverParams, BlockCoordSolver

from ...massmatrix import massmatrix

from ...edge_lengths import edge_lengths

from ...project_into_subspace import project_into_subspace
class MassSpringsSpringActuatorPDSimParams():
    def __init__(self, rho=1, h=1e-2, ym=1,
                 solver_params : BlockCoordSolverParams  = BlockCoordSolverParams(), Q0=None, b0=None, cache_dir=None, read_cache=False):
        """
        Parameters of the pinned pendulum simulation

        Parameters
        ----------

        """
        self.h = h
        self.rho = rho
        self.ym = ym
        self.solver_p = solver_params
        self.Q0 = Q0
        self.b0 = b0
        self.cache_dir = cache_dir
        self.read_cache = read_cache
        return


class MassSpringsSpringActuatorPDSim():

    def __init__(self, control_edge_indices : np.ndarray, X : np.ndarray, E : np.ndarray, B : np.ndarray=None, labels : np.ndarray=None, params : MassSpringsSpringActuatorPDSimParams = MassSpringsSpringActuatorPDSimParams()):
        """

        Parameters
        ----------
        p : ElasticFEMSimParams
            Parameters of the elastic system
        """
        
        dim = X.shape[1]
        self.dim = dim

        self.params = params
        
        # preprocess some quantities
        self.X = X
        self.E = E

        # i hate initializing state here. get rid of this.
        x = X.reshape(-1, 1)
        self.x = x
        self.x_dot = None
        self.x0 = None
        
        self.control_edge_indices = control_edge_indices

        if B is None:
            B = sp.sparse.identity(X.shape[0] * X.shape[1])
        self.B = B

        # self.displacement = displacement
     
        ## cubature precomp
        if labels is None:
            labels = np.arange(0, E.shape[0])

        # G, Gm = cluster_grouping_matrices(labels, X, E)
        vol = volume(X, E)

        mu = self.params.ym/2
        if isinstance(mu, float):
            mu = np.ones((E.shape[0], 1)) * mu

        Mu = sp.sparse.diags(mu.flatten() * vol.flatten() )
        Mue = sp.sparse.kron(Mu, sp.sparse.identity(dim*dim))
        # GMue = sp.sparse.kron(G @ Mu , sp.sparse.identity(dim*dim))

        # build incidence matrix
        
        
        edge_difference_matrix = edge_difference_matrix(E, X.shape[0])
        A = edge_difference_matrix(E, X.shape[0])
        Ae = sp.sparse.kron(A, sp.sparse.identity(dim))
        
        self.Ae = Ae
        self.AeB = B.T @ Ae 

        L = sp.sparse.kron(A @ Mu @ A.T, sp.sparse.identity(dim))

        # S = simplex_vertex_map(E, X.shape[0])

        J = sp.sparse.kron(A@ Mu , sp.sparse.identity(dim))

        self.JB = (  J.T) @ B         

        Mv = sp.sparse.kron(massmatrix(X, E, rho=params.rho), sp.sparse.identity(dim))
        if params.Q0 is None:
            Q = sp.sparse.csc_matrix((L.shape[0], L.shape[0]))
        else:
            Q = self.params.Q0

        self.BLB = B.T @ L @ B 
        self.BMB = B.T @ Mv @ B
        self.BMx0 = B.T @ Mv @ X.reshape(-1, 1)
        
 
        if params.b0 is None:
            b = np.zeros((X.shape[0]*X.shape[1], 1))
        else:
            b = self.params.b0.reshape(-1, 1)
        self.Bb0 = B.T @ b

        H = L + Mv / self.params.h**2 + Q
        self.BHB = self.B.T @ H @ self.B

        self.Q = Q
        self.H = H
        self.L = L

        # self.BQB = B.T @ self.Q @ B
        # if params.BQB0 is None:
        #     self.BQB = np.zeros((B.shape[1], B.shape[1])) #sp.sparse.csc_matrix((B.shape[1], B.shape[1]))
        # else:
        #     self.BQB = self.params.BQB0
        self.l0 = edge_lengths(X, E).reshape(-1, 1)
        # if self.displacement:
        #     self.BHx0 = self.B.T @ (L + Q) @ X.reshape(-1, 1)                                                                       
        #     # self.AMuGJx0 = (  Mue @ J) @ X.reshape(-1, 1)
               
        self.is_sparse = False
        if (sp.sparse.issparse(self.B)):
            self.is_sparse = True
            self.chol_H = sp.sparse.linalg.factorized(self.BHB)
        else:
            self.chol_H = sp.linalg.cho_factor(self.BHB)


        # if params.Bb0 is None:
        #     self.Bb = np.zeros((B.shape[1], 1))
        # else:
        #     assert(params.Bb0.shape[0] == B.shape[-1])
        #     self.Bb = self.params.Bb0.reshape(-1, 1)

 
        # should also build the solver parameters
        assert(isinstance(params.solver_p, BlockCoordSolverParams))
        self.solver = BlockCoordSolver(self.global_step, self.local_step, params.solver_p)
        
        return

    def energy(self, z, z_dot, b_ext=None):
        self.dynamic_precomp(z, z_dot, b_ext)
        
        r = self.local_step(z)
        
        k = self.BMB @ self.y / self.params.h**2
        e =   self.JB.T @  r 
        rhs = k + e - self.Bb
        
        energy = 0.5 * z.T @ self.BHB @ z - rhs.T @ z
        return energy
    
    def energy_grad(self, z, z_dot, b_ext=None):
        self.dynamic_precomp(z, z_dot, b_ext)
        
        r = self.local_step(z)
        
        k = self.BMB @ self.y / self.params.h**2
        e =   self.JB.T @  r 
        rhs = k + e - self.Bb
        
        grad = self.BHB @ z - rhs
        return grad
    

    def dynamic_precomp(self, z, z_dot, b_ext=None):
        """
        Computation done once every timestep and never again
        """
        self.y = z + self.params.h * z_dot


        self.Bb = self.Bb0
        if b_ext is not None:
            self.Bb += b_ext
        
        self.dynamic_precomp_done = True

    def local_step(self, z : np.ndarray):
        c = self.AeB.T @ z 
  
        C = c.reshape(-1, self.dim)
        
        l = np.linalg.norm(C, axis=1).reshape(-1, 1)

        # R = R.transpose(0, 2, 1)
        C = C / l * self.l0
        c = C.reshape(-1, 1)
        # p =  sp.linalg.spsolve(  self.G r)
        return c
    
    def global_step(self, z : np.ndarray, r: np.ndarray):
        k = self.BMB @ self.y / self.params.h**2
        e =   self.JB.T @  r 
        rhs = k + e - self.Bb
        # if self.displacement:
        #     rhs -=  self.BHx0
        if self.is_sparse:
            z_next = self.chol_H(rhs)
        else:
            z_next = sp.linalg.cho_solve(self.chol_H, rhs)

        return z_next

    def step(self, z : np.ndarray, z_dot : np.ndarray, b_ext=None):
        # call this to set up inertia forces that change each timestep.
        self.dynamic_precomp(z, z_dot, b_ext)
        z0 = z.copy() # very important to copy this here so that x does not get over-written
        z_next = self.solver.solve(z0)
        self.dynamic_precomp_done = False
        return z_next
    
    def rest_state(self):
        z = project_into_subspace( self.X.reshape(-1, 1), self.B,
                        M=sp.sparse.kron(massmatrix(self.X, self.E), sp.sparse.identity(self.dim)), BMB=self.BMB, BMy=self.BMx0)# 

        z_dot = np.zeros_like(z)
        return z, z_dot
    
    
    def backward(self, z, dloss_dz):
        p = (self.AeB.T @ z).reshape(-1, self.dim)
        p_norm = np.linalg.norm(p, axis=1)[:, None]
        d = p / p_norm
        
        dloss_da = np.zeros((self.control_edge_indices.shape[0], 1))
        
        
        # sparse matrix
        ii = np.repeat(self.control_edge_indices[:, None]*self.dim, self.dim, axis=1) + np.arange(self.dim)
        jj = np.repeat( np.arange(self.control_edge_indices.shape[0])[:, None], self.dim, axis=1)
        vals = d[self.control_edge_indices, :]
        dp_da = sp.sparse.csc_matrix((vals.flatten(), (ii.flatten(), jj.flatten())), (self.l0.shape[0]*self.dim, self.control_edge_indices.shape[0]))

        dz_da = sp.linalg.cho_solve(self.chol_H, (self.JB.T @ dp_da))

        dloss_da = (dloss_dz.T @ dz_da).T
    
        return dloss_da
        
        