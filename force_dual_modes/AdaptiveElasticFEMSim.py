import igl
import numpy as np
import scipy as sp


import simkit as sk


from .ElasticFEMSim import ElasticFEMSim

class AdaptiveElasticFEMSim(ElasticFEMSim):

    def __init__(self, X : np.ndarray, T : np.ndarray, B : np.ndarray | sp.sparse.csc_matrix =None, cI : np.ndarray=None,  cW : np.ndarray=None, p : sk.sims.elastic.ElasticFEMSimParams = sk.sims.elastic.ElasticFEMSimParams(), x0=None):
        super().__init__(X, T, B, cI, cW, p, x0)

    def update_subspace(self, B, cI, cW):

        self.mu = self.mu0[cI]
        self.lam = self.lam0[cI]

        self.vol = cW.reshape(-1, 1)
        self.cI = cI
        self.cW = cW
        self.B = B
        ## selection matrix from cubature precomp.
        G = sk.selection_matrix(cI, self.T.shape[0])
        dim = self.X.shape[1]
        Ge = sp.sparse.kron(G, sp.sparse.identity(dim*dim))
        J = sk.deformation_jacobian(self.X, self.T)
        self.el_pre = sk.energies.ElasticEnergyZPrecomp(B, self.x0, Ge, J, self.dim)

        M = sk.massmatrix(self.X, self.T, rho=self.p.rho)
        Mv = sp.sparse.kron( M, sp.sparse.identity(dim))# sp.sparse.block_diag([M for i in range(dim)])
        self.kin_pre= sk.energies.KineticEnergyZPrecomp(B, Mv)
        

        self.BQ0B = B.T @ self.Q0 @ B
        self.Bb0 = B.T @ self.b0
        return
        

    def dynamic_precomp(self, z, z_dot, BQB_ext=None, Bb_ext=None):
        """
        Computation done once every timestep and never again
        """
        self.y = z + self.p.h * z_dot

        # add to current Q_ext
        if BQB_ext is not None:
            self.Q = BQB_ext + self.BQ0B
        else:
            self.Q = self.BQ0B

        # same for b
        if Bb_ext is not None:
            self.b = Bb_ext + self.Bb0
        else:
            self.b = self.Bb0
        
        self.dynamic_precomp_done = True

    def energy(self, z : np.ndarray):
        k = sk.energies.kinetic_energy_z(z, self.y ,self.p.h, self.kin_pre)
        v = sk.energies.elastic_energy_z(z,  self.mu, self.lam, self.vol, self.p.material,  self.el_pre)
        quad =  sk.energies.quadratic_energy(z, self.Q, self.b)
        total = k + v + quad
        return total

    def gradient(self, z : np.ndarray):
        k = sk.energies.kinetic_gradient_z(z, self.y, self.p.h, self.kin_pre)
        v = sk.energies.elastic_gradient_dz(z, self.mu, self.lam, self.vol, self.p.material, self.el_pre)
        quad = sk.energies.quadratic_gradient(z, self.Q, self.b)
        total = v  + k + quad 
        return total

    def hessian(self, z : np.ndarray):
        v = sk.energies.elastic_hessian_d2z(z, self.mu, self.lam, self.vol, self.p.material, self.el_pre)
        k = sk.energies.kinetic_hessian_z(self.p.h, self.kin_pre)
        quad = sk.energies.quadratic_hessian(self.Q)
        total = v + k + quad
        return total

    
    def step(self, z : np.ndarray, z_dot : np.ndarray, BQB_ext=None, Bb_ext=None):
    
        # call this to set up inertia forces that change each timestep.
        self.dynamic_precomp(z, z_dot, BQB_ext, Bb_ext)
        z0 = z.copy() # very important to copy this here so that x does not get over-written
        # z_next = project_into_subspace(x_next, self.B)
        z_next = self.solver.solve(z0)
        self.dynamic_precomp_done = False
        return z_next


    def rest_state(self):
        z = sk.project_into_subspace( self.X.reshape(-1, 1) - self.x0, self.B, 
                        M=sp.sparse.kron(sk.massmatrix(self.X, self.T), sp.sparse.identity(self.dim)))# 

        z_dot = np.zeros_like(z)
        return z, z_dot



