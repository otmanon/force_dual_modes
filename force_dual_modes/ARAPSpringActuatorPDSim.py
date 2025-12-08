import igl
import numpy as np
import scipy as sp


from ...edge_difference_matrix import edge_difference_matrix
from ...cluster_grouping_matrices import cluster_grouping_matrices
from ...polar_svd import polar_svd
from ...project_into_subspace import project_into_subspace

from ...solvers import BlockCoordSolver, BlockCoordSolverParams
from ... import ympr_to_lame
from ... import elastic_energy_z, elastic_gradient_dz, elastic_hessian_d2z, ElasticEnergyZPrecomp
from ... import quadratic_energy, quadratic_gradient, quadratic_hessian
from ... import kinetic_energy_z, kinetic_gradient_z, kinetic_hessian_z, KineticEnergyZPrecomp
from ... import volume
from ... import massmatrix
from ... import deformation_jacobian, quadratic_hessian, selection_matrix

from ..Sim import  *
from ..State import State

class ARAPSpringActuatorPDState(State):

    def __init__(self, z,  z_dot):
        self.z = z

        self.z_dot = z_dot
        return

class ARAPSpringActuatorPDSimParams():
    def __init__(self, rho=1, h=1e-2, ym=1, ym_edge=1, beta=1,
                 solver_params : BlockCoordSolverParams  = BlockCoordSolverParams(), Q0=None, b0=None, cache_dir=None, read_cache=False):
        """
        Parameters of the pinned pendulum simulation

        Parameters
        ----------

        """
        self.h = h
        self.rho = rho
        self.ym = ym
        self.ym_edges = ym_edge
        self.material = 'arap'
        self.solver_p = solver_params
        self.Q0 = Q0
        self.b0 = b0
        self.beta = beta
        self.cache_dir = cache_dir
        self.read_cache = read_cache
        return


class ARAPSpringActuatorPDSim(Sim):

    def __init__(self, control_edge_indices : np.ndarray, E : np.ndarray, X : np.ndarray, T : np.ndarray, B: np.ndarray, labels=None, params : ARAPSpringActuatorPDSimParams = ARAPSpringActuatorPDSimParams(), x0=None):
        """
        Rig Space Physics assuming Linear BLend SKinning Rig and an ARAP material model.
        Optimizes this with block coordinate descent using block coordinate descent.
        """
        
        dim = X.shape[1]
        self.dim = dim

        self.params = params
        
        # preprocess some quantities
        self.X = X
        self.T = T

        # i hate initializing state here. get rid of this.
        x = X.reshape(-1, 1)
        if x0 is None:
            x0 = np.zeros((x.shape[0], 1))
            
            
        self.x0 = x0

        self.B = B
        
        self.is_sparse = False
        if (sp.sparse.issparse(self.B)):
            self.is_sparse = True
        
        ## cubature precomp
        if labels is None:
            labels = np.arange(0, T.shape[0])

        P, K = cluster_grouping_matrices(labels, X, T)

        vol = volume(X, T)
 
        ## ym, pr to lame parameters
        mu, _lam = ympr_to_lame(self.params.ym, 0)
        if isinstance(mu, float):
            mu = np.ones((T.shape[0], 1)) * mu

        AMu = sp.sparse.diags(mu.flatten() * vol.flatten() )
        
        AMue = sp.sparse.kron(AMu, sp.sparse.identity(dim*dim))

        PAMue = sp.sparse.kron(P @ AMu , sp.sparse.identity(dim*dim))
        
        
        Ke= sp.sparse.kron(K  , sp.sparse.identity(dim*dim))
        G = deformation_jacobian(X, T)
                                                                                        
        self.PAMuGB = (  PAMue @ G) @ B
        self.PAMuGx0 = (  PAMue @ G) @ x0
        
        self.KGB = (  Ke @ G) @ B
        self.KGx0 = (  Ke @ G) @ x0
        self.B = B
                                                                                                                                                                                                                                                                                                                                                                 
        L = G.T @ AMue @ G



        C = edge_difference_matrix(E, X.shape[0])
        Ce = sp.sparse.kron(C, sp.sparse.identity(dim))
        # self.Ce = Ce
        self.CeB =  Ce @ B
        mu_edge= self.params.ym_edges/2
        if isinstance(mu_edge, float):
            mu_edge = np.ones((E.shape[0], 1)) * mu_edge
        vol_edges = volume(X, E)
        Mu_edge = sp.sparse.diags(mu_edge.flatten() * vol_edges.flatten() )
        J_edge = sp.sparse.kron(Mu_edge@ C, sp.sparse.identity(dim))
        self.JB_edge = (  J_edge) @ B  
        L_edge = C.T @ Mu_edge @ C
        L_edge_e = sp.sparse.kron(L_edge, sp.sparse.identity(dim))

        self.Cex0 = Ce @ x0
        self.BLB_edge = B.T @ L_edge_e @ B
        self.BLx0_edge = B.T @ L_edge_e @ x0
        self.l0 = vol_edges.reshape(-1, 1)
        self.E = E
        Mv = sp.sparse.kron(massmatrix(X, T, rho=params.rho), sp.sparse.identity(dim))
        self.control_edge_indices = control_edge_indices
        
        self.BLB = B.T @ L @ B 
        self.BMB = B.T @ Mv @ B
        
        self.BMx0 = B.T @ Mv @ x0
        self.BLx0 = B.T @ L @ x0
        
    
        self.kin_pre = KineticEnergyZPrecomp(B, Mv)
        
        
        if params.Q0 is None:
            if self.is_sparse:
                self.Q = sp.sparse.csc_matrix((B.shape[1], B.shape[1]))
            else:
                self.Q = np.zeros((B.shape[1], B.shape[1])) #sp.sparse.csc_matrix((B.shape[1], B.shape[1]))
        else:
            self.Q = self.params.Q0
        if params.b0 is None:
            self.b = np.zeros((B.shape[1], 1))
        else:
            assert(params.b0.shape[0] == B.shape[-1])
            self.b = self.params.b0.reshape(-1, 1)

        self.recompute_system()

        # should also build the solver parameters
        assert(isinstance(params.solver_p, BlockCoordSolverParams))
        self.solver = BlockCoordSolver(self.global_step, self.local_step, params.solver_p)
        
        return

    def recompute_system(self):
        self.H = self.BLB + self.BMB / self.params.h**2 + self.Q + self.BLB_edge
        if self.is_sparse :
            self.chol_H = sp.sparse.linalg.factorized(self.H)
        else:
            self.chol_H = sp.linalg.cho_factor(self.H)

        return
    
    def dynamic_precomp(self, z : np.ndarray, z_dot : np.ndarray,  b_ext=None):
        """
        Computation done once every timestep and never again
        """

        h = self.params.h
        self.y = z + h * z_dot 
  
        # same for b
        if b_ext is not None:
            if self.params.b0 is None:
                self.b = b_ext
            else:
                self.b = b_ext + self.params.b0
        
        self.dynamic_precomp_done = True

    def energy(self, z : np.ndarray):
        k = kinetic_energy_z(z, self.y ,self.params.h, self.kin_pre)

        r = self.local_step(z)
        
        v = 0.5 *  z.T @ self.BLB @ z + z.T @ self.PAMuGB.T @ r
        
        quad =  quadratic_energy(z, self.Q, self.b)
        
        v_edges = 0.5 *  z.T @ self.BLB_edge @ z + z.T @ self.JB_edge.T @ r
        total = k + v + quad + v_edges
        return total
    
    def energy_gradient(self, z : np.ndarray):
        # k = kinetic_gradient_z(z, self.y, self.params.h, self.kin_pre)

        # r_edges = r[-self.E.shape[0]*self.dim:]

        # r_vol = r[:-self.E.shape[0]*self.dim]
        
        # v = self.BLB @ z - self.PAMuGB.T @ r_vol
        # quad = quadratic_gradient(z, self.Q, self.b)
        
        # v_edges = self.BLB_edge @ z - self.JB_edge.T @ r_edges
        # total = k + v + quad + v_edges
        
        
        r = self.local_step(z)
        r_edges = r[-self.E.shape[0]*self.dim:]
        r_vol = r[:-self.E.shape[0]*self.dim]
        
        h = self.params.h
        k = self.BMB @ self.y / h**2 
        
        e_vol =  self.PAMuGB.T @  r_vol - self.BLx0

        e_edge = self.JB_edge.T @ r_edges - self.BLx0_edge

        q = - self.b 

        
        
        
        grad =  self.BLB @ z - e_vol#self.H @ z  - (k*0 + e_vol + q + e_edge)
        
        return grad


    # def gradient(self, z : np.ndarray):
    #     k = kinetic_gradient_z(z, self.y, self.params.h, self.kin_pre)
    #     v = elastic_gradient_dz(z, self.mu, self.lam, self.vol, self.params.material, self.el_pre)
    #     quad = quadratic_gradient(z, self.Q, self.b)
    #     total = v  + k + quad
    #     return total

    # def hessian(self, z : np.ndarray):
    #     v = elastic_hessian_d2z(z, self.mu, self.lam, self.vol, self.params.material, self.el_pre)
    #     k = kinetic_hessian_z(self.params.h, self.kin_pre)
    #     quad = quadratic_hessian(self.Q)
    #     total = v + k + quad
    #     return total


    def local_step(self, z : np.ndarray):
        # local step is a rotation and a volume change
        r = self.local_step_rot(z)
        
        if self.params.beta < 1:
            y = self.local_step_vol(z)
            r = self.params.beta*r + (1 - self.params.beta) *y
        
        if self.E.shape[0] > 0:
            d = self.local_step_springs(z)
            # append to the bottom
            r = np.vstack((r, d))
        

        return r

    def local_step_rot(self, z : np.ndarray):
        c = self.PAMuGB @ z + self.PAMuGx0
        C = c.reshape(-1, self.dim, self.dim)
        R = polar_svd(C)[0]
        r = R.reshape(-1, 1)
        
        return r
    
    def local_step_springs(self, z : np.ndarray):
        d = self.CeB @ z  + self.Cex0
  
        D = d.reshape(-1, self.dim)
        
        l = np.linalg.norm(D, axis=1).reshape(-1, 1)

        # R = R.transpose(0, 2, 1)
        D = D / l * self.l0
        d = D.reshape(-1, 1)
        return d
    
    
    def local_step_vol(self, z : np.ndarray):
        c = self.KGB @ z + self.KGx0
        F = c.reshape(-1, self.dim, self.dim)
        
        determinant = np.linalg.det(F)
        clamp = np.clip(determinant, 1, 1)
        
        
        Y = F * ((clamp / determinant)**(1.0/self.dim))[:, None, None]
        
        print("max ", determinant.max())
        print(determinant.min())      
        det_y = np.linalg.det(Y)
        print("det y ", det_y.max())
        print(det_y.min())
        return Y.reshape(-1, 1)
    
    def global_step(self, z : np.ndarray, r: np.ndarray):
        
        r_edges = r[-self.E.shape[0]*self.dim:]
        r_vol = r[:-self.E.shape[0]*self.dim]
        
        h = self.params.h
        k = self.BMB @ self.y / h**2 
        
        e_vol =  self.PAMuGB.T @  r_vol - self.BLx0

        e_edge = self.JB_edge.T @ r_edges - self.BLx0_edge

        q = - self.b 

        
        rhs = k + e_vol + q + e_edge

        if self.is_sparse:
            z_next = self.chol_H(rhs)
        else:
            z_next = sp.linalg.cho_solve(self.chol_H, rhs)

        return z_next

    def step(self, z : np.ndarray,   z_dot : np.ndarray,b_ext : np.ndarray =None):
        # call this to set up inertia forces that change each timestep.
        self.dynamic_precomp(z,  z_dot, b_ext)
        
        z0 = z.copy() # very important to copy this here so that x does not get over-written
        z_next = self.solver.solve(z0)

        self.dynamic_precomp_done = False
        return z_next
    
    def rest_state(self):
        # z = np.zeros((self.B.shape[1], 1))
        
        z = project_into_subspace(self.X.reshape(-1, 1), self.B, x0=self.x0)#, BMB=self.BMB, BMy = self.BMx0)
    
        z_dot = np.zeros_like(z)


        return z, z_dot
    
    
    def backward(self, z, dloss_dz):
        p = (self.CeB @ z+ self.Cex0).reshape(-1, self.dim) 
        p_norm = np.linalg.norm(p, axis=1)[:, None]
        d = p / p_norm
        
        dloss_da = np.zeros((self.control_edge_indices.shape[0], 1))
        
        
        # sparse matrix
        ii = np.repeat(self.control_edge_indices[:, None]*self.dim, self.dim, axis=1) + np.arange(self.dim)
        jj = np.repeat( np.arange(self.control_edge_indices.shape[0])[:, None], self.dim, axis=1)
        vals = d[self.control_edge_indices, :]
        dp_da = sp.sparse.csc_matrix((vals.flatten(), (ii.flatten(), jj.flatten())), (self.l0.shape[0]*self.dim, self.control_edge_indices.shape[0]))

        if self.is_sparse:
            dz_da = self.chol_H((self.JB_edge.T @ dp_da).toarray())
        else:
            dz_da = sp.linalg.cho_solve(self.chol_H, (self.JB_edge.T @ dp_da))


        dloss_da = (dloss_dz.T @ dz_da).T
    
        return dloss_da
        
        