from simkit.emu_energy import emu_energy_F
from simkit.emu_gradient import emu_gradient_dF
from simkit.emu_hessian import emu_hessian_d2F
from .AdaptiveElasticFEMSim import *

class AdaptiveEmuMuscleFEMSim(AdaptiveElasticFEMSim):

    def __init__(self, muscle_directions, muscle_actuations,  X : np.ndarray, T : np.ndarray, B : np.ndarray | sp.sparse.csc_matrix =None, cI : np.ndarray=None,  cW : np.ndarray=None, p : AdaptiveElasticFEMSimParams = AdaptiveElasticFEMSimParams(), x0=None):
        """
        Parameters
        ----------
        p : ElasticFEMSimParams
            Parameters of the elastic system
        """
        super().__init__(X, T, B, cI, cW, p, x0)

        self.muscle_directions = muscle_directions
        self.muscle_actuation = muscle_actuations

        self.solver = NewtonSolver(self.new_energy, self.new_gradient ,self.new_hessian, self.p.solver_p)
        
        return

    def new_hessian(self, z):
        F = (self.el_pre.JB @ z  + self.el_pre.Jx0).reshape(-1, 2, 2)   
        Q_muscle = emu_hessian_d2F(F, self.muscle_directions[self.cI], self.muscle_actuation[self.cI], self.cW)
        H_muscle = self.el_pre.JB.T @ sp.sparse.block_diag(Q_muscle) @ self.el_pre.JB
        H_normal = self.hessian(z)
        H = H_normal + H_muscle
        return H

    def new_gradient(self, z):
        F = (self.el_pre.JB @ z + self.el_pre.Jx0).reshape(-1, 2, 2)   
        PK1 = emu_gradient_dF(F, self.muscle_directions[self.cI], self.muscle_actuation[self.cI], self.cW)
        g_muscle = self.el_pre.JB.T @ PK1.reshape(-1, 1)
        g_normal = self.gradient(z)
        g = g_normal + g_muscle
        return g

    def new_energy(self, z):
        F = (self.el_pre.JB @ z+ self.el_pre.Jx0).reshape(-1, 2, 2)   
        E_muscle = emu_energy_F(F, self.muscle_directions[self.cI], self.muscle_actuation[self.cI], self.cW)
        E_normal = self.energy(z)
        E = E_normal + E_muscle 
        return E