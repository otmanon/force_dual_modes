from copy import deepcopy
import os
from turtle import right

from more_itertools import only
import polyscope as ps
import polyscope.imgui as psim
import igl
import numpy as np
import gpytoolbox as gpt
from sklearn.metrics import pairwise_distances
from sympy import rad
from simkit import common_selections, contact_springs_sphere_gradient, contact_springs_sphere_hessian, massmatrix
from simkit.contact_springs_sphere_energy import contact_springs_sphere_energy
from simkit.dirichlet_penalty import dirichlet_penalty
from simkit.eigs import eigs
from simkit.fold_vector_hessian import fold_vector_hessian
from simkit.force_dual_modes import force_dual_modes
from simkit.gravity_force import gravity_force
from simkit.lbs_jacobian import lbs_jacobian
from simkit.limit_actuation_dirichlet_energy import limit_actuation_dirichlet_energy
from simkit.low_rank_covariance_folding import low_rank_covariance_folding
from simkit.normal_force_matrix import normal_force_matrix
from simkit.normalize_and_center import normalize_and_center
from simkit.polyscope.view_displacement_modes import view_displacement_modes
from simkit.polyscope.view_scalar_fields import view_scalar_fields
from simkit.selection_matrix import selection_matrix
from simkit.sims.elastic.ElasticFEMSim import ElasticFEMSim, ElasticFEMSimParams
from simkit.skinning_eigenmodes import skinning_eigenmodes
from simkit.spectral_clustering import spectral_clustering
from simkit.spectral_cubature import spectral_cubature
from simkit.umfpack_lu_solve import umfpack_lu_solve
from simkit.linear_elasticity_hessian import linear_elasticity_hessian
from simkit.simplex_vertex_averaging_matrix import simplex_vertex_averaging_matrix
from simkit.volume import volume
from simkit.average_onto_simplex import average_onto_simplex
from simkit.dirichlet_laplacian import dirichlet_laplacian
from simkit.edge_lengths import edge_lengths
from simkit.simplex_vertex_map import simplex_vertex_map

import scipy as sp
dir = os.path.dirname(__file__)

# create Enum for subspace method

class Subspace():
    full = 0
    skinning_eigenmodes = 1
    modal_analysis = 2
    force_dual_skinning_eigenmodes = 3
    force_dual_modal_analysis = 4
    
    def name(subspace):
        if subspace == Subspace.full:
            return "full"
        if subspace == Subspace.skinning_eigenmodes:
            return "skinning_eigenmodes"
        if subspace == Subspace.modal_analysis:
            return "modal_analysis"
        if subspace == Subspace.force_dual_skinning_eigenmodes:
            return "force_dual_skinning_eigenmodes"
        if subspace == Subspace.force_dual_modal_analysis:
            return "force_dual_modal_analysis"
        return "unknown"

class Bingby():
    def __init__(self):      
        self.character_name = "bingby"
        self.data_dir = dir + "/../../../data/2d/" + self.character_name + "/" 
        self.mesh_file = self.data_dir + "/" + self.character_name + ".obj"

        self.subspace_method = Subspace.force_dual_skinning_eigenmodes
        self.m = 5
        self.k = 200

        self.vis_subspace = False
        self.save_video = False
            
        [X, _, _, T, _, _] = igl.read_obj(self.mesh_file)
        X = X[:, :2]
        self.T = T
        self.X = normalize_and_center(X)
        self.dim = X.shape[1]

        self.E = igl.boundary_facets(self.T)
        self.bI = np.unique(self.E)
        self.Xb = X[self.bI]

        middle_vertex = np.array([[0, 0]])
        Xb = self.Xb
        #figure out which vertices are pinned
        pinned_middle_hor_epsilon = 0.4
        pinned_middle_hor_vertices = (Xb[:, 0] < middle_vertex[:, 0] + pinned_middle_hor_epsilon) * (Xb[:, 0] > middle_vertex[:, 0] - pinned_middle_hor_epsilon)
        pinned_top_epsilon = 0.3
        pinned_bot_epsilon = 0.1
        pinned_bottom_vertices = Xb[:, 1] < np.min(X[:, 1]) + pinned_bot_epsilon
        pinned_top_vertices = Xb[:, 1] > np.max(X[:, 1]) - pinned_top_epsilon 
        self.pinned_vertices = self.bI[np.where((pinned_bottom_vertices + pinned_top_vertices)*pinned_middle_hor_vertices)[0]]
        

        # figure out which vertices are subject to the contact variance.
        contact_top_epsilon = 0.25
        contact_top_vertex_indices = Xb[:, 1] > np.max(Xb[:, 1]) - contact_top_epsilon

        contact_middle_hor_epsilon = 0.4
        contact_middle_hor_vertices = (Xb[:, 0] < middle_vertex[:, 0] + contact_middle_hor_epsilon) * (Xb[:, 0] > middle_vertex[:, 0] - contact_middle_hor_epsilon)
        
        contact_left_vertex_indices = Xb[:, 0] < middle_vertex[:, 0]
        # contact_right_vertex_indices = Xb[:, 0] > middle_vertex[:, 0] 
        
        bselection = np.logical_and(contact_left_vertex_indices, contact_middle_hor_vertices)
        self.contact_vertices = self.bI[bselection]


c1 = Bingby()
c2 = deepcopy(c1)
c2.subspace_method = Subspace.skinning_eigenmodes
cs = [ c2]

for c in cs:
    contact_vertices = c.contact_vertices
    pinned_vertices = c.pinned_vertices
    X = c.X
    T = c.T
    E = c.E
    dim = c.dim

    D = normal_force_matrix(X, E)[:, contact_vertices]
    M = sp.sparse.kron(massmatrix(X, T), sp.sparse.identity(dim))
    H_elastic = linear_elasticity_hessian(X=X, T=T)
    H_pin, b_pin = dirichlet_penalty(pinned_vertices, X[pinned_vertices], X.shape[0], 1e8)
    x0 = np.zeros((X.size, 1))
    H = H_elastic + H_pin
    k = 3

    if c.subspace_method == Subspace.full:
        B = sp.sparse.identity(X.shape[0]*2).tocsc()
        cI = None
        cW = None
    else:
        if c.subspace_method == Subspace.skinning_eigenmodes:
            Ms = massmatrix(X, T)
            L = fold_vector_hessian(H, dim)
            W = eigs(L, c.m, M=Ms)[1]
            B = lbs_jacobian(X, W)
            b_pin = dirichlet_penalty(pinned_vertices, X[pinned_vertices]*0, X.shape[0], 1e8, only_b=True)
            x0 = X.reshape(-1, 1)

        if c.subspace_method == Subspace.modal_analysis:
            B = eigs(H, c.m, M=M)[1]
            W = skinning_eigenmodes(X, T, c.m)[0]
            x0 = X.reshape(-1, 1)

        if c.subspace_method == Subspace.force_dual_skinning_eigenmodes:
            Ms = massmatrix(X, T)
            HiD = low_rank_covariance_folding(H, D.toarray(), dim)
            W = force_dual_modes(H , D.toarray(), c.m, M=Ms, HiSigma_F_sqrt=HiD)
            B = lbs_jacobian(X, W)
            x0 = X.reshape(-1, 1)

        if c.subspace_method == Subspace.force_dual_modal_analysis:
            B = force_dual_modes(H , D.toarray(), c.m, M=M)
            W = skinning_eigenmodes(X, T, c.m)[0]
            x0 = X.reshape(-1, 1)
        
        cI, cW = spectral_cubature(X, T, W, c.k)
        
    # view_displacement_modes(X, T, B)

    g = gravity_force(X, T, a=-10, rho=1e3).reshape(-1, 1)
    sim_params = ElasticFEMSimParams( h=1e-2, rho=1e3, ym=1e7, pr=0.45,
                                    material='neo-hookean',  b0=B.T @ (-g + b_pin), Q0=B.T @ H_pin @ B)

    sim = ElasticFEMSim(X, T, B=B, cI=cI, cW=cW, p=sim_params, x0=x0)
    # sim.p.solver_p.do_line_search = False

    z, z_dot = sim.rest_state()

    step = 0

    P_collider = np.array([[-1.,0, 0]])
    sphere_radius = 0.1
    k_contact = 1e8
    speed = 0.02
    # import polyscope as ps
    ps.init()
    mesh = ps.register_surface_mesh("mesh", X, T)
    # mesh.add_vector_quantity("F", F)
    # # a
    # mesh.add_scalar_quantity("mag", np.linalg.norm(F, axis=1))
    ps.set_ground_plane_mode("none")
    pc = ps.register_point_cloud("collider", P_collider, radius=sphere_radius/2.0)

    S = selection_matrix( c.bI, X.shape[0])
    Se = sp.sparse.kron(S, sp.sparse.identity(2))
    SB = Se@ B
    Sex0 = Se @ sim.x0
    def contact_energy(z):
        Xcon = (SB @ z + Sex0).reshape(-1, dim)
        energy_sphere = contact_springs_sphere_energy(Xcon, k_contact, P_collider[:, :dim], sphere_radius)
        energy_total = energy_sphere + sim.energy(z)
        return energy_total

    def contact_gradient(z):
        Xcon = (SB @ z + Sex0).reshape(-1, dim)
        gradient_sphere = contact_springs_sphere_gradient(Xcon, k_contact, P_collider[:, :dim],  sphere_radius)

        gradient_total = SB.T @ ( gradient_sphere ) + sim.gradient(z)
        return (gradient_total)

    def contact_hessian(z):
        Xcon = (SB @ z + Sex0).reshape(-1, dim)
        hessian_sphere = contact_springs_sphere_hessian(Xcon, k_contact, P_collider[:, :dim],  sphere_radius)
        hessian_total =  SB.T @ ( hessian_sphere) @ SB  + sim.hessian(z)
        return hessian_total

    sim.solver.energy_func = contact_energy
    sim.solver.gradient_func = contact_gradient
    sim.solver.hessian_func = contact_hessian

    def callback():
        global z, z_dot, P_collider, speed
        z_next = sim.step(z, z_dot)
        
        z_dot = (z_next - z)/sim.p.h
        z = z_next.copy()

        if psim.IsKeyPressed(psim.ImGuiKey_J):
            P_collider += speed * np.array([[-1, 0, 0]])
        if psim.IsKeyPressed(psim.ImGuiKey_L):
            P_collider += speed * np.array([[1, 0, 0]])
        if psim.IsKeyPressed(psim.ImGuiKey_I):
            P_collider += speed * np.array([[0, 1., 0]])
        if psim.IsKeyPressed(psim.ImGuiKey_K):
            P_collider += speed * np.array([[0, -1., 0]])

        if psim.IsKeyPressed(psim.ImGuiKey_A):
            speed *=2
        if psim.IsKeyPressed(psim.ImGuiKey_S):
            speed /=2
        mesh.update_vertex_positions((B @ z + x0).reshape(-1, 2))
        pc.update_point_positions(P_collider)

    BC = average_onto_simplex(X, T)
    # ps.register_point_cloud("cI", BC[cI], radius=0.01)
    ps.set_user_callback(callback)
    ps.show()


