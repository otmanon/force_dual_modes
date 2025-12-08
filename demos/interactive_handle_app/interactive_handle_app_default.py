from copy import deepcopy
import os
from PIL import Image
import igl
import numpy as np
import scipy as sp

import simkit as sk

import force_dual_modes as fdm
from .configs import TeddyBearConfig

# from simkit import common_selections
# # from simkit.apps.configs import *
# from simkit.average_onto_simplex import average_onto_simplex
# from simkit.blender.render_face_labels import render_face_scalars
# from simkit.covariance_sampling import correlation_sampling, covariance_sampling, greedy_maxmin_correlation_sampling
# from simkit.dirichlet_penalty import dirichlet_penalty
# from simkit.eigs import eigs
# from simkit.equality_matrix import edge_equality_matrix, equality_matrix
# from simkit.farthest_point_sampling import farthest_point_sampling
# from simkit.fold_vector_hessian import fold_vector_hessian
# from simkit.force_covariances_from_clusters import force_covariances_from_clusters
# from simkit.force_dual_modes import force_dual_modes_diagonal
# from simkit.gravity_force import gravity_force
# from simkit.lbs_jacobian import lbs_jacobian
# from simkit.linear_elasticity_hessian import linear_elasticity_hessian
# from simkit.modal_moment_fitting import modal_moment_fitting
# from simkit.normalize_and_center import normalize_and_center
# from simkit.orthonormalize import orthonormalize
# from simkit.pairwise_distance import pairwise_distance
# from simkit.polyscope.view_animation import view_animation
# from simkit.polyscope.view_clusters import view_clusters
# from simkit.polyscope.view_cubature import view_cubature
# from simkit.polyscope.view_scalar_fields import view_scalar_fields
# from simkit.sims.elastic.AdaptiveClickFEMSim import AdaptiveClickFEMSim
# from simkit.sims.elastic.ElasticFEMSim import ElasticFEMSim, ElasticFEMSimParams
# from simkit.sims.elastic.simulate import HistoryCallback, simulate
# from simkit.skinning_eigenmodes import skinning_eigenmodes
# from simkit.spectral_clustering import spectral_clustering
# from simkit.massmatrix import massmatrix
# from simkit.spectral_cubature import spectral_cubature
# from simkit.substructuring import substructured_skinning_eigenmodes, substructuring
# from simkit.worlds.handle_world import handle_world
# from simkit.ympr_to_lame import ympr_to_lame

config = TeddyBearConfig()
config.num_substructures = 3
config.sub_m = 6
# config.sub_k = 48
# config.colormap_dir = os.path.dirname(__file__) + "/../../../data/colormaps/"

config.labels_path =  None #config.data_dir + "/jester_labels.npy"

config.k_handle = 1e8
config.read_cache = False
config.name = "force-dual-modes" 
configs = [config]

directory = os.path.dirname(__file__)
for config in configs:
    if config.dim == 2:
        X, _, _, T, _, _ = igl.readOBJ(config.mesh_file)
        X = X[:, :2]
        F = T
    else:
        [X, T, F] = igl.read_mesh(config.mesh_file)
        F = igl.boundary_facets(T)
        
    config.result_dir = directory + "/results/" + config.character_name + "_" + config.name + "/"
    config.cache_dir = config.result_dir +  "/cache/" 
    
    config.video_path = config.result_dir + "/" + config.character_name + "_" + \
                config.name + ".mp4"
    X = sk.normalize_and_center(X)

    sub_m = 4
    k = 12
    dim = X.shape[1]

    pinned = np.load(config.pinned_vertices_path)
    materials = np.load(config.materials_path)
    ym = materials[:, [0]]
    pr = materials[:, [1]]
    # if config.read_cache:
    #     B = np.load(config.cache_dir + "/B.npy")
    #     cI = np.load(config.cache_dir + "/cI.npy")
    #     cW = np.load(config.cache_dir + "/cW.npy")
    #     labels = np.load(config.cache_dir + "/labels.npy")
        #     Xsim = np.load(config.cache_dir + "/Xsim.npy")
        #     Tsim = np.load(config.cache_dir + "/Tsim.npy")
        #     W = np.load(config.cache_dir + "/W.npy")
        #     if config.name == "force-dual-modes":
        #         sigma_F_list = np.load(config.cache_dir + "/sigma_F_list.npy", allow_pickle=True) 
        # else:
            
    mu, lam =  sk.ympr_to_lame(ym, pr)
    H_elastic = sk.energies.linear_elasticity_hessian(X=X, T=T, mu=mu, lam=lam)

    H_pin, b_pin = sk.dirichlet_penalty(pinned, X[pinned]*0, X.shape[0],  1)
    H = H_elastic + H_pin
    L = sk.fold_vector_hessian(H, dim)
    M = sk.massmatrix(X=X, T=T)
    m = M.diagonal()
    
    # import polyscope as ps
    # ps.init()
    # ps.register_surface_mesh(config.character_name, X, T)
    # ps.register_point_cloud("pinned", X[m<1e-6], radius=0.01)
    # ps.show()
    Mi = sp.sparse.diags(1.0/M.diagonal())
    Msqrt = sp.sparse.diags(np.sqrt(M.diagonal()))
    
    if config.labels_path is None:
        [D, W] = sk.eigs(L, config.num_substructures*sub_m, M=M)
        Wt = sk.average_onto_simplex(W, T)
        labels, means = sk.spectral_clustering(Wt, config.num_substructures)    
    # build clusters
    else:
        labels = np.load(config.labels_path)
        
    if config.name == "force-dual-modes":
        sigma_F_list = sk.force_covariances_from_clusters(X, T, labels, var= 1e4)#config.k_handle)#config.k_handle) 
        # sigma_F_list = [sigma_F_list[0], sigma_F_list[1]]
        D, W= sk.force_dual_modes_diagonal(L, sigma_F_list, sub_m, M=Mi , return_components=False)
        # cI, cW = spectral_cubature(Xsim, Tsim, Wcomp, k * sub_m * (dim)*(dim + 1))

    # if config.name == "bbw":
    #     bI = sk.farthest_point_sampling(X, sub_m*config.num_substructures)
    #     bbw = sk.BBW()
    #     W = bbw.solve( X, T, bI, bc=np.identity(bI.shape[0]))
    #     # cI, cW = spectral_cubature(Xsim, Tsim, W, k * sub_m * (dim)*(dim + 1), D=1/D)
    
    # if config.name == "bh":
    #     bI = sk.farthest_point_sampling(X, sub_m*config.num_substructures)
                            
    #     W = sk.biharmonic_coordinates(np.append(X, np.zeros((X.shape[0], 1)), axis=1), T, bI.reshape(-1, 1).tolist(),k=2)
        # cI, cW = spectral_cubature(Xsim, Tsim, W, k * sub_m * (dim)*(dim + 1), D=1/D)

    Xsim , Tsim = X, T

    B = sk.lbs_jacobian(Xsim, W)
    M = sk.massmatrix(Xsim, Tsim)
    Me = sp.sparse.kron(M, sp.sparse.identity(dim))
    B = sk.orthonormalize(B, Me, 1e-6)
        
    # cI, cW = sk.modal_moment_fitting(Xsim, Tsim, B, max_order=2)
    cI, cW = sk.spectral_cubature(Xsim, Tsim, W, k * sub_m )
    
    # [cI2] =greedy_maxmin_correlation_sampling(H, k*sub_k)
    # # save it 
    # os.makedirs(config.cache_dir, exist_ok=True)
    # np.save(config.cache_dir + "/B.npy", B)
    # np.save(config.cache_dir + "/W.npy", W)
    # np.save(config.cache_dir + "/cI.npy", cI)
    # np.save(config.cache_dir + "/cW.npy", cW)
    # np.save(config.cache_dir + "/labels.npy", labels)
    # np.save(config.cache_dir + "/Xsim.npy", Xsim)
    # np.save(config.cache_dir + "/Tsim.npy", Tsim)
    # if config.name == "force-dual-modes":
    #     np.save(config.cache_dir + "/sigma_F_list.npy", sigma_F_list)
    
  
    H_pin, b_pin = sk.dirichlet_penalty(pinned, X[pinned]*0, X.shape[0], config.k_handle)
     
    g = sk.gravity_force(Xsim, Tsim, -0, rho=1e3).reshape(-1, 1)
    b = -g + b_pin
    sim_params = sk.sims.elastic.ElasticFEMSimParams(rho=1e3, ym=ym, pr=pr, 
                                    material='neo-hookean', Q0=H_pin , b0=b)
    sim_params.solver_p.max_iter = 2
    x0 = Xsim.reshape(-1, 1)
        
    if config.texture_path is not None and config.uv_path is not None:
            uv = np.load(config.uv_path)
            texture = np.array(Image.open(config.texture_path))[:, :, 0:3]/255
    
    sim = fdm.AdaptiveClickFEMSim(config.k_handle, Xsim, Tsim, B=B, cI=cI, cW=cW, x0 = x0, p=sim_params)
    
    import polyscope as ps
    ps.init()
    
    mesh = ps.register_surface_mesh(config.character_name, Xsim, Tsim)
    mesh.add_scalar_quantity("labels", labels, enabled=True, defined_on='faces', cmap='rainbow')
    
    pc = ps.register_point_cloud("cubature", sk.average_onto_simplex(Xsim, Tsim[cI]), radius=0.01)
    ps.show()
    
            uv = np.load(config.uv_path)
    fdm.handle_world(Xsim, Tsim, sim, uv=uv, texture=texture)

