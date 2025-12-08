
import os
from PIL import Image
import enum
import polyscope as ps
import polyscope.imgui as psim
import numpy as np
import scipy as sp
import igl

import force_dual_modes as fdm
import simkit as sk


dir = os.path.dirname(__file__)

class AdaptiveSubspaceHandleApp():
    def __init__(self, config):
        # contact_vertices = c.contact_vertices

        [X, _, _, T, _, _] = igl.readOBJ(config.mesh_file)
        X = X[:, :2]
        X = sk.normalize_and_center(X)

        if config.pinned_vertices_path is None:
            _, pinned_vertices = sk.common_selections.center_indices(X, 0.25)
        else:
            pinned_vertices = np.load(config.pinned_vertices_path)
        F, _, _ = igl.boundary_facets(T)
        E = igl.edges(T)
        dim = X.shape[1]

        distributions = np.load(config.distribution_path)
        M = sk.massmatrix(X, T)
        Me = sp.sparse.kron(M, sp.sparse.identity(dim))

        sigma_f_list = []
        sigma_f_sqrt_list = []
        for i in config.dists:
        # for i in range(distributions.shape[1]):
            disti = distributions[:, i]
            sigma_f = M @sp.sparse.diags(disti.flatten())
            sigma_fe = sp.sparse.kron(sigma_f, sp.sparse.identity(dim))
            sigma_f_list.append(sigma_fe)
            sigma_f_sqrt_list.append(sp.sparse.diags(np.sqrt(sigma_fe.diagonal())))


        # if config.view_force_distribution:
        #     for i in range(distributions.shape[1]):
        #         mesh.add_scalar_quantity("covariance_" + str(i),  distributions[:, i].flatten(), enabled=True, defined_on='vertices')
            
        # import polyscope as ps
        # ps.init()
        # mesh = ps.register_surface_mesh("mesh", X, T)
        # for i in range(distributions.shape[1]):
        #     mesh.add_scalar_quantity("covariance_" + str(i),  distributions[:, i].flatten(), enabled=True, defined_on='vertices')
        # ps.show()

        if config.materials_path is None:
            ym = 1e9
            pr = 0.40
     
        mu, lam = sk.ympr_to_lame(ym=ym, pr=pr)
        H_elastic = sk.energies.linear_elasticity_hessian(X=X, T=T, mu=mu, lam=lam)
        H_pin, b_pin = sk.dirichlet_penalty(pinned_vertices, X[pinned_vertices]*0, X.shape[0], 1e10)
        H = H_elastic + H_pin

        r = len(sigma_f_list)
        m = config.m
        k = config.k

        Bs, Ds, Ws, cIs, cWs = fdm.force_dual_subspace_diagonal_distribution(X, T, H, sigma_f_list, m, k, M=Me, subspace_type=config.subspace_type)

        
        B = np.concatenate(Bs, axis=1)
        cI, cW = fdm.force_dual_cubature(X, T,  Ws, config.k, cubature_type=config.cubature_type)    

        if config.view_subspace:
            directory = dir + "/results/" + config.name + "/"
            # directory= None
            fdm.view_lma_animation(X, T, B*0.1, period=1, directory=directory, uv_path=config.uv_path, tex_path=config.texture_path)
            # fdm.view_displacement_modes(X, T, Bs[0], period=100, path=,
            #                             uv_path=config.uv_path, tex_path=config.texture_path)
    
        
        g = sk.gravity_force(X, T, a=-0, rho=1e-3).reshape(-1, 1)
        x0 = X.reshape(-1, 1)
        sim_params = sk.sims.elastic.ElasticFEMSimParams( h=1e-2, rho=1e3, ym=ym, pr=pr,
                                        material='neo-hookean',  b0= 0*(-g + b_pin), Q0= H_pin)

        k_handle = 1e12
        
        sim = fdm.AdaptiveClickFEMSim(k_handle, X, T, B, cI, cW, sim_params, x0)
        sim.p.solver_p.do_line_search = True
        # fdm.handle_app_static_subspace(X, T, sim, uv=config.uv_path, texture=config.texture_path)
        
      
from configs import TeddyBearConfig

current_dir = os.path.dirname(__file__)
config = TeddyBearConfig()
config.read_cache = False
# config.distribution_path = current_dir + "/data/teddy_bear/teddy_bear_standard_distribution.npy"
config.subspace_type = fdm.Subspace.force_dual_modal_analysis
config.k = 200
config.cubature_type = fdm.Cubature.spectral
config.m = 6
config.dists = [2]
config.distribution_path = current_dir + "/data/teddy_bear/teddy_bear_clustered_covariances.npy"
config.name = "teddy_bear_clustered_covariances"
config.view_subspace = True
config.view_force_distribution = True
config.view_force_samples = True


app = AdaptiveSubspaceHandleApp(config)    

config.dists = [0]
config.m = 6
config.name = "teddy_bear_standard_distribution"
config.distribution_path = current_dir + "/data/teddy_bear/teddy_bear_standard_distribution.npy"
app = AdaptiveSubspaceHandleApp(config)    
