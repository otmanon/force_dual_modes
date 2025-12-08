import simkit as sk

# from simkit import contact_springs_sphere_gradient
# from simkit.contact_springs_sphere_energy import contact_springs_sphere_energy
# from simkit.contact_springs_sphere_hessian import contact_springs_sphere_hessian
# from simkit.emu_energy import emu_energy_F
# from simkit.emu_gradient import emu_gradient_dF
# from simkit.emu_hessian import emu_hessian_d2F
from .AdaptiveElasticFEMSim import *

class AdaptiveSphereContactFEMSim(AdaptiveElasticFEMSim):

    def __init__(self, contact_vertices, sphere_center, sphere_radius, 
                 k_contact, X : np.ndarray, T : np.ndarray, B : np.ndarray | sp.sparse.csc_matrix =None,
                 cI : np.ndarray=None,  cW : np.ndarray=None, p :sk.sims.elastic.ElasticFEMSimParams =sk.sims.elastic.ElasticFEMSimParams(), x0=None):
        """
        Parameters
        ----------
        p : sk.sims.elastic.ElasticFEMSimParams
            Parameters of the elastic system
        """
        super().__init__( X, T, B, cI, cW, p, x0)

        dim = X.shape[1]
        S = sk.selection_matrix(contact_vertices, X.shape[0])
        Se = sp.sparse.kron(S, sp.sparse.identity(dim))
        if x0 is None:
            x0 = np.zeros((X.shape[0]*X.shape[1], 1))

        self.Se = Se
        self.SB = Se @ B
        self.Sex0 = Se @ x0
        self.dim = X.shape[1]
        self.solver = sk.solvers.NewtonSolver(self.new_energy, self.new_gradient ,self.new_hessian, self.p.solver_p)
        
        self.k_contact = k_contact
        self.sphere_center = sphere_center
        self.sphere_radius = sphere_radius
        return

    def new_hessian(ss, z):
        Xcon = (ss.SB @ z + ss.Sex0).reshape(-1, ss.dim)
        hessian_sphere = sk.energies.contact_springs_sphere_hessian(Xcon, ss.k_contact, ss.sphere_center[:, :ss.dim],  ss.sphere_radius)
        hessian_total =  ss.SB.T @ ( hessian_sphere) @ ss.SB  + ss.hessian(z)
        return hessian_total

    def new_gradient(ss, z):
        Xcon = (ss.SB @ z + ss.Sex0).reshape(-1, ss.dim)
        gradient_sphere = sk.energies.contact_springs_sphere_gradient(Xcon, ss.k_contact, ss.sphere_center[:, :ss.dim],  ss.sphere_radius)
        gradient_total = ss.SB.T @ ( gradient_sphere ) + ss.gradient(z)
        return gradient_total

    def new_energy(ss, z):
        Xcon = (ss.SB @ z + ss.Sex0).reshape(-1, ss.dim)
        energy_sphere = sk.energies.contact_springs_sphere_energy(Xcon, ss.k_contact, ss.sphere_center[:, :ss.dim], ss.sphere_radius)
        energy_total = energy_sphere + ss.energy(z)
        return energy_total

    def update_subspace(ss, B, cI, cW):
        ss.SB = ss.Se @ B

        super().update_subspace(B, cI, cW)
        return
    
    def query_contact_force(ss, z):
        Xcon = (ss.SB @ z + ss.Sex0).reshape(-1, ss.dim)
        gradient_sphere = sk.energies.contact_springs_sphere_gradient(Xcon, ss.k_contact, ss.sphere_center[:, :ss.dim],  ss.sphere_radius)
        force = - ss.Se.T @ gradient_sphere
        return force