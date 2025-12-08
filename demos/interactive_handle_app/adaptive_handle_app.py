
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
        contact_vertices = np.unique(F)
        M = sk.massmatrix(X, T)
        Me = sp.sparse.kron(M, sp.sparse.identity(dim))
        M_sqrt = sp.sparse.diags(np.sqrt(M.diagonal()))

        sigma_f_list = []
        sigma_f_sqrt_list = []
        for i in range(distributions.shape[1]):
            disti = distributions[:, i] + 1e-8
            sigma_f = M @ sp.sparse.diags(disti.flatten())
            sigma_fe = sp.sparse.kron(sigma_f, sp.sparse.identity(dim))
            sigma_f_list.append(sigma_fe)
            sigma_f_sqrt_list.append(sp.sparse.diags(np.sqrt(sigma_fe.diagonal())))

        if config.materials_path is None:
            ym = 1e6
            pr = 0.49
     
        mu, lam = sk.ympr_to_lame(ym=ym, pr=pr)
        H_elastic = sk.energies.linear_elasticity_hessian(X=X, T=T, mu=mu, lam=lam)
        H_pin, b_pin = sk.dirichlet_penalty(pinned_vertices, X[pinned_vertices]*0, X.shape[0], 1e8)
        H = H_elastic + H_pin

        r = len(sigma_f_list)
        m = config.m
        k = config.k
        if config.read_cache and config.cache_dir is not None:
             Bs, Ds, Ws, cIs, cWs = self.read_subspace_cache(config.cache_dir)
        else:
            Bs, Ds, Ws, cIs, cWs = fdm.force_dual_subspace_diagonal_distribution(X, T, H, sigma_f_list, m, k, M=Me, subspace_type=config.subspace_type)

    
        B = Bs[0]
        cI = cIs[0]
        cW = cWs[0]
        
        g = sk.gravity_force(X, T, a=-0, rho=1e-3).reshape(-1, 1)
        x0 = X.reshape(-1, 1)
        sim_params = sk.sims.elastic.ElasticFEMSimParams( h=1e-2, rho=1e3, ym=ym, pr=pr,
                                        material='neo-hookean',  b0= 0*(-g + b_pin), Q0= H_pin)

        sphere_radius = 0.1
        k_handle = 1e8
        
        sim = fdm.AdaptiveClickFEMSim(k_handle, X, T, B, cI, cW, sim_params, x0)
        sim.p.solver_p.do_line_search = True
        
        fdm.handle_world(X, T, sim)#, uv=config.uv_path, texture=config.texture_path)
        
        
        z, z_dot = sim.rest_state()

        ps.init()
        mesh = ps.register_surface_mesh("mesh", X, T, material='flat')
        sphere_V, sphere_E = sk.circle_outline(radius=sphere_radius)


        sphere_V, sphere_F, _, _, _ = igl.triangle.triangulate(sphere_V, sphere_E, flags="qpa0.01")
        sphere_V = np.hstack([sphere_V, np.zeros((sphere_V.shape[0], 1))])

        ps.set_ground_plane_mode("none")
        # pc = ps.register_surface_mesh("handles", sim.sphere_center + sphere_V, sphere_F, color=np.array([0, 0, 0]), material='flat')#, radius=0.001)
        uv = np.load(config.uv_path)
        # bc = sk.average_onto_simplex(X, T[cI])
        # cub = ps.register_point_cloud("cubature", bc, radius=0.01)
        mesh.add_parameterization_quantity("test_param",  uv,
                                            defined_on='vertices')
        vals = np.array(Image.open(config.texture_path))
        mesh.add_color_quantity("test_vals", vals[:, :, 0:3]/255,
                                    defined_on='texture', param_name="test_param",
                                        enabled=True)

        D_collider = np.array([[0.0, 0, 0]])

        sigma_f_list_expanded, force_mixture_subspaces = fdm.gmm_force_expansion(sigma_f_list, max_expansion=1)
        force_mixture_index = 0

        def callback():
            nonlocal z, z_dot,  D_collider, force_mixture_index, B, cI, cW
       
            force = sim.query_handle_force(z)
            marginalize_ind = np.where(np.abs(force) > 1e-6)[0]
            cl, cll = fdm.conditional_likelihoods_diagonal(force, sigma_f_list_expanded, marginalize=marginalize_ind)               
            new_force_mixture_index = np.argmax(cl)
            if new_force_mixture_index != force_mixture_index:
                force_mixture_index = new_force_mixture_index
                subspace_inds = force_mixture_subspaces[force_mixture_index]

                [z, z_dot, B, cI, cW] = fdm.switch_subspace_average_cubature(subspace_inds, z, z_dot, B, Bs, cIs, cWs,X, T,  M=Me)
                sim.update_subspace(B, cI, cW)


            z_next = sim.step(z, z_dot)
            z_dot = (z_next - z)/sim.p.h
            z = z_next.copy()
            x = B @ z  + x0

            # bc = sk.average_onto_simplex(x.reshape(-1, dim), T[cI])
            mesh.update_vertex_positions(x.reshape(-1, 2))
            # pc.update_vertex_positions(sim.sphere_center + sphere_V)
            # cub.update_point_positions(bc)
            # psim.Text("Force mixture index: " + str(force_mixture_subspaces[force_mixture_index]))
            for i in range(len(force_mixture_subspaces)):
                psim.Text(str(force_mixture_subspaces[i]) + "\t" + str(cl[i][0]))
        ps.set_user_callback(callback)
        ps.show()
        BC = sk.average_onto_simplex(X, T)
        # ps.register_point_cloud("cI", BC[cI], radius=0.01)
        # ps.show()


    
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
    
from configs import TeddyBearConfig

config = TeddyBearConfig()
config.read_cache = False
config.m = 1
config.subspace_type = fdm.Subspace.force_dual_skinning_eigenmodes
app = AdaptiveSubspaceHandleApp(config)    