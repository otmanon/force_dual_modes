from copy import deepcopy
import os
import timeit
import igl
import numpy as np
from regex import P
import scipy as sp
import polyscope as ps
import polyscope.imgui as psim
from PIL import Image


# from examples.localized_subspaces.adaptive_muscle_app import AdaptiveSubspace, CubatureParams, SubspaceParams, subspace_selector
from examples.localized_subspaces.adaptive_muscle_app.configs import *
from simkit import emu_gradient
from simkit.deformation_jacobian import deformation_jacobian
from simkit.emu_energy import emu_energy_F
from simkit.emu_gradient import emu_force_matrix, emu_gradient_dF
from simkit.emu_hessian import emu_hessian_d2F
from simkit.gmm_force_expansion import gmm_force_expansion
from simkit.lbs_jacobian import lbs_jacobian
from simkit.low_rank_covariance_folding import low_rank_covariance_folding
from simkit.normalize_and_center import normalize_and_center
from simkit.average_onto_simplex import average_onto_simplex
from simkit.dirichlet_penalty import dirichlet_penalty
from simkit.eigs import eigs
from simkit.fold_in_vector_subspace import fold_in_vector_subspace
from simkit.fold_vector_hessian import fold_vector_hessian
from simkit.gravity_force import gravity_force
from simkit.linear_elasticity_hessian import linear_elasticity_hessian
from simkit.log_likelihood import conditional_likelihoods_diagonal, log_likelihoods_cov_inv, log_likelihoods_diagonal
from simkit.massmatrix import massmatrix
from simkit.orthonormalize import orthonormalize
from simkit.pairwise_distance import pairwise_distance
from simkit.polyscope import view_scalar_fields
from simkit.polyscope.view_displacement_modes import view_displacement_modes
from simkit.selection_matrix import selection_matrix
from simkit.sims.elastic.AdaptiveEmuMuscleFEMSim import AdaptiveEmuMuscleFEMSim
from simkit.skinning_eigenmodes import skinning_eigenmodes
from simkit.spectral_cubature import spectral_cubature
from simkit.switch_subspace import switch_subspace_average_cubature
from simkit.umfpack_lu_solve import umfpack_lu_solve
from simkit.volume import volume
from simkit.ympr_to_lame import ympr_to_lame

data_dir = os.path.dirname(__file__) + "/../../data/"

class AdaptiveSubspaceRecording():
    def __init__(self, path):
        self.path = path
        self.Z = []
        self.Indices = []

    def record(self, Z, Indices):
        self.Z.append(Z)
        self.Indices.append(Indices)
        
    def save(self):
        np.save(self.path + 'Z.npy', self.Z)
        np.save(self.path + 'Indices.npy', self.Indices)

class MuscleFlexApp():

    def __init__(self, config):
        self.config = config
        
        if config.mesh_file[-4:] == ".obj":
            [X, _, _, T, _, _] = igl.read_obj(config.mesh_file)
            F = T
            X = X[:, :2]

        else:
            [X, T, F]  = igl.read_mesh(config.mesh_file)
            F = igl.boundary_facets(T)

        if config.texture_path is not None:
            texture = Image.open(config.texture_path)
            uv = np.load(config.uv_path)
            self.texture = np.array(texture)
            self.uv = uv
        X = normalize_and_center(X)

        dim  = X.shape[1]
        pinned_vertices = np.load(config.pinned_vertices_path)
        
        materials = np.load(config.materials_path)
        ym, pr = materials[:, [0]], materials[:, [1]]
        mu, lam = ympr_to_lame(ym, pr)

        muscle_fibers = np.load(config.muscle_fiber_path)

        J = deformation_jacobian(X, T)
        vol = volume(X, T)

        sigma_f_sqrt_list = []
        sigma_f_list = []

        sigma_a_list = []
        mask = np.ones((T.shape[0], muscle_fibers.shape[0]), dtype=bool)
        muscle_indices = []

        for i, muscle_fiber in enumerate(muscle_fibers):
            fiber_dir =  muscle_fiber
            Ki = emu_force_matrix(X, fiber_dir, vol, J) 
            mag = np.linalg.norm(fiber_dir, axis=1)
            muscle_exists = mag > 1e-6
            mask[:, i] = muscle_exists.ravel()
            sigma_a = sp.sparse.diags(mask[:, i]*8e14 + (1.0 - mask[:, i])*1e-8) 
            muscle_indices.append(np.where(muscle_exists.ravel())[0])
            Ki = Ki.tocsc()[ muscle_exists, : ]
            Csqrti = Ki.T
            sigma_f_sqrt_list.append(Csqrti)
            # sigma_f_list.append(Ki @ Ki.T)
            sigma_f_list.append(Csqrti @ Csqrti.T)

            # sigma_f_inv_list.append(umfpack_lu_solve(Ki @ Ki.T, np.eye(Ki.shape[0])))
            sigma_a_list.append(sigma_a)

        M = sp.sparse.kron(massmatrix(X, T), sp.sparse.identity(dim))
        H_elastic = linear_elasticity_hessian(X=X, T=T, mu=mu, lam=lam)
        H_pin, b_pin = dirichlet_penalty(pinned_vertices, X[pinned_vertices], X.shape[0], 8e7)
        H = H_elastic + H_pin
        [Bs, Ds, Ws, cIs, cWs] = self.compute_subspace(config.m, config.k, X, T,
                                                    H, M, 
                                                    sigma_f_sqrt_list,
                                                    read_cache=config.read_cache,
                                                    cache_dir=config.cache_dir)
        
        # X, T, F, pinned_vertices, sigma_f_list, sigma_f_inv_list, M, H, Bs, Ds, Ws, cIs, cWs = self.setup(config)
        b = X.reshape(-1, 1)

        # import polyscope as ps
        # ps.init()
        # ps.load_color_map("new_cmap", data_dir + "/colormaps/RdBu_11.png")
        # view_scalar_modes(X, T, Ws[3], cmap="new_cmap")
        # define simulation    
        g = gravity_force(X, T, a=-0.0, rho=1e3).reshape(-1, 1)
        config.sim_params.b0 = -g + b_pin
        config.sim_params.Q0 = H_pin
        config.ym = ym
        config.pr = pr

        muscle_direction = np.sum(muscle_fibers, axis=0)
        muscle_actuation = np.zeros((T.shape[0], 1), dtype=float) 
        sim = AdaptiveEmuMuscleFEMSim(muscle_direction, muscle_actuation, X, T, B=Bs[config.subspace_ind], cI=cIs[config.subspace_ind], cW=cWs[config.subspace_ind], p=config.sim_params,
                                    x0=b)
        
        II = np.repeat(np.arange(T.shape[0])[:, None], T.shape[1], axis=1) 
        JJ = T
        VV = np.ones_like(II, dtype=float)/T.shape[1]
        A = sp.sparse.csc_matrix((VV.ravel(), (II.ravel(), JJ.ravel())), shape=(T.shape[0], X.shape[0]))
        Ae = sp.sparse.kron(A, sp.sparse.identity(dim))
        self.Ae = Ae

        self.muscle_ind = config.subspace_ind
        self.sim = sim
        self.X = X
        self.T = T
        self.F = F
        self.pinned_vertices = pinned_vertices
        self.sigma_f_sqrt_list = sigma_f_sqrt_list
        self.sigma_a_list = sigma_a_list
        self.muscle_direction = muscle_direction
        self.muscle_actuation = muscle_actuation
        self.mask = mask
        self.Bs = Bs
        self.Ds = Ds
        self.Ws = Ws
        self.cIs = cIs
        self.cWs = cWs
        self.M = M
        return
    

    def setup(self, config):
        pass

    def compute_subspace(self, m, k,  X, T,
                            H, M, 
                            sigma_f_inv_list,
                            read_cache=False,
                            cache_dir=None):
        
        r = len(sigma_f_inv_list) # number of forces
        dim = X.shape[1]
        recompute_subspace = True
        if read_cache:
            try:
                [Bs, Ds, Ws, cIs, cWs] = self.read_subspace_cache(cache_dir)
                recompute_subspace = False
            except:
                recompute_subspace = True
                print("failed to read cache file : ", cache_dir)
        if recompute_subspace:
            Bs = np.empty(r, dtype=object)
            Ds = np.empty(r, dtype=object)
            Ws = np.empty(r, dtype=object)
            cIs = np.empty(r, dtype=object)
            cWs = np.empty(r, dtype=object)
            for i in range(r):
                
                cov_sqrt = sp.sparse.csc_matrix(sigma_f_inv_list[i])

                if c.subspace_type == Subspace.force_dual_modal_analysis:
                    HiC = umfpack_lu_solve(H, np.array(cov_sqrt.toarray()))
                    Di, Bi = eigs(cov, k=m, M=M)
                    # Bi = orthonormalize(Bi, M=M, threshold=1e-6)
                    Bs[i] = Bi
                    Ds[i] = Di
                    Wi = fold_in_vector_subspace(Bi[:, :6], dim) # should not cubature with more than 10 modes
                    Ws[i] = Wi
                elif c.subspace_type == Subspace.force_dual_skinning_eigenmodes:
                    L = low_rank_covariance_folding(H, cov_sqrt.toarray(), dim)
                    Ms = fold_vector_hessian(M.tocsc(), dim)
                    Msqrt = sp.sparse.diags(np.sqrt(Ms.diagonal()))
                    Msqrti = sp.sparse.diags(1 / Msqrt.diagonal())
                    Ui, Si, Vi= np.linalg.svd( Msqrt @ L, full_matrices=False)
                    Wi = Msqrti @ Ui[:, :m]
                    Ws[i] = Wi
                    Bs[i] = lbs_jacobian(X, Wi)
                    Ds[i] = Si[:m]
                cIi, cWi = spectral_cubature(X, T, Wi, k)
                cIs[i] = cIi
                cWs[i] = cWi
            if cache_dir is not None:
                self.save_subspace_cache(cache_dir, Bs, Ds, Ws, cIs, cWs)


        return Bs, Ds, Ws, cIs, cWs
        
    def read_subspace_cache(self, cache_dir):
        Bs = np.load(cache_dir + "/Bs.npy", allow_pickle=True)
        Ds = np.load(cache_dir + "/Ds.npy", allow_pickle=True)
        Ws = np.load(cache_dir + "/Ws.npy", allow_pickle=True)
        cIs = np.load(cache_dir + "/cIs.npy", allow_pickle=True)
        cWs = np.load(cache_dir + "/cWs.npy", allow_pickle=True)
        return Bs, Ds, Ws, cIs, cWs
    
    def save_subspace_cache(self, cache_dir, 
                            Bs, Ds, Ws, cIs, cWs):
        dir = os.path.dirname(cache_dir)
        os.makedirs(dir, exist_ok=True)
        np.save(cache_dir + "/Bs.npy", Bs)
        np.save(cache_dir + "/Ds.npy", Ds)
        np.save(cache_dir + "/Ws.npy", Ws)
        np.save(cache_dir + "/cIs.npy", cIs) 
        np.save(cache_dir + "/cWs.npy", cWs)
        return
    
    def play(self, record=False):
        sim = self.sim
        X = self.X
        T = self.T
        F = self.F
        pinned_vertices = self.pinned_vertices
        Bs = self.Bs
        Ds = self.Ds
        Ws = self.Ws
        cIs = self.cIs
        cWs = self.cWs
        cIs = self.cIs
        cWs = self.cWs
        M = self.M
        Ae = self.Ae
        dim = X.shape[1]
        muscle_ind = self.muscle_ind
        B = Bs[muscle_ind]
        b = X.reshape(-1, 1)
        self.subspace_inds = [muscle_ind]
        cI = cIs[muscle_ind]
        cW = cWs[muscle_ind]
        mask = self.mask.astype(bool)

        sim.update_subspace(B, cI, cW)
        z, z_dot = sim.rest_state()
        
        amplitude_max = 1e8
        amplitude = 0

        step = 0
        fps_window = 100
        fps = np.zeros((fps_window,))
        time = np.zeros((fps_window,))
        prev_time = 0
        sim.p.solver_p.do_line_search = False

        sigma_a_list_expanded = []
        force_mixture_subspaces = []
        sigma_a_list_expanded, force_mixture_subspaces = gmm_force_expansion(self.sigma_a_list)
        force_mixture_index = 0

        # # init polyscope quantities and textures
        ps.init()
        ps.remove_all_structures()
        ps.set_ground_plane_mode("none")
        mesh = ps.register_surface_mesh("mesh", X, F, edge_width=0)
        ps.register_point_cloud("pinned", X[pinned_vertices, :])

        if self.config.texture_path is not None:
            mesh.add_parameterization_quantity("test_param",  self.uv,
                                      defined_on='vertices')
            mesh.add_color_quantity("test_vals", self.texture[:, :, 0:3]/255,
                                        defined_on='texture', param_name="test_param",
                                            enabled=True)
        ps.set_ground_plane_mode("shadow_only")
        def callback():
            nonlocal z, z_dot,  B, cI, cW,   step,  muscle_ind, prev_time, amplitude, amplitude_max, force_mixture_index
            curr_time = timeit.default_timer()
            elapsed_time = curr_time - prev_time
            time[step % fps_window] = elapsed_time
            fps[step % fps_window] = 1 / elapsed_time

            cl, cll = conditional_likelihoods_diagonal(sim.muscle_actuation, sigma_a_list_expanded)            
            new_force_mixture_index = np.argmax(cl)
            if new_force_mixture_index != force_mixture_index:
                force_mixture_index = new_force_mixture_index
                subspace_inds = force_mixture_subspaces[force_mixture_index]
                [z, z_dot, B, cI, cW] = switch_subspace_average_cubature(subspace_inds, z, z_dot, B, Bs, cIs, cWs,X, T,  M=M)
                sim.update_subspace(B, cI, cW)
           
            sim.muscle_actuation[mask[:, muscle_ind]] = amplitude
            z_next = sim.step(z,  z_dot)
            z_dot = (z_next - z) / sim.p.h    
            z = z_next.copy()
            x = B @ z  + b

            psim.Text("FPS : " + str(np.round(np.mean(fps), 2)))
            psim.Text("Step : " + str(step))
            psim.Text("Elapsed Time : " + str(elapsed_time))
            changed, muscle_ind = psim.SliderInt("Muscle", muscle_ind, 0, len(Bs) - 1)
            changed, amplitude_max = psim.InputFloat("Amplitude Max", amplitude_max)
            changed, amplitude  = psim.SliderFloat("Amplitude", amplitude, 0, amplitude_max, power=10)
            for i in range(len(force_mixture_subspaces)):
                psim.Text(str(force_mixture_subspaces[i]) + "\t" + str(cl[i][0]))
            mesh.update_vertex_positions(x.reshape(-1, dim))
            mesh.add_scalar_quantity("muscle_actuation", sim.muscle_actuation.flatten(), defined_on='faces', enabled=True, vminmax=[0, amplitude_max])
            step += 1
            prev_time = timeit.default_timer()
        
        ps.set_user_callback(callback)
        ps.show()
        pass




  
cs = [
    LegConfig(),
    # ElephantConfig(),i
    # BulldogConfig(), 
    # PegasusConfig(),
    # SeaTurtleConfig(),
    # ArticunoConfig()
]

apps = []        
for c in cs:   
    print("################################ " + c.character_name + " #################################")
    c.read_cache = True
    c.subspace_ind = 1
    c.load_selection = None
    c.subspace_type =  Subspace.force_dual_skinning_eigenmodes            
    c.m = 10
    c.sim_params.pr = 0.49
    # c.data_dir = data_dir + "/2d/" + c.character_name + "/"
    # c.cache_dir = c.result_dir + "/adaptive_cache/" + Subspace.name(c.subspace_type) + "/"
    # c.cache_dir = None
    app = MuscleFlexApp(c)
    apps.append(app)

for app in apps:
    app.play()