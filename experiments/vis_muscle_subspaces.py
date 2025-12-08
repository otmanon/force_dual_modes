
import igl
import os
import numpy as np
import polyscope as ps
from PIL import Image
import scipy as sp
import igl.triangle

from simkit import volume
from simkit.average_onto_simplex import average_onto_simplex
from simkit.deformation_jacobian import deformation_jacobian
from simkit.dirichlet_penalty import dirichlet_penalty
from simkit.eigs import eigs
from simkit.emu_gradient import emu_force_matrix
from simkit.fold_vector_hessian import fold_vector_hessian
from simkit.linear_elasticity_hessian import linear_elasticity_hessian
from simkit.low_rank_covariance_folding import low_rank_covariance_folding
from simkit.massmatrix import massmatrix
from simkit.normalize_and_center import normalize_and_center
from simkit.shape_outlines import circle
from simkit.spectral_cubature import spectral_cubature
from simkit.ympr_to_lame import ympr_to_lame

dir = os.path.dirname(os.path.realpath(__file__))

colormap_dir = dir + "/../../../data/colormaps/"

character_name = "leg"

result_dir = dir + "/results/" + character_name + "/"
os.makedirs(result_dir, exist_ok=True)

# for 2D
data_dir = dir + "/../../../data/2d/" + character_name + "/"

mesh_path = data_dir + "/" + character_name + ".obj"
texture_path = data_dir + "/" + character_name + ".png"
uv_path = data_dir + "/" + character_name + "_uv.npy"
muscle_fiber_path = data_dir + "/" + character_name + "_muscle_fiber.npy"
pinned_path = data_dir + "/" + character_name + "_pinned.npy"
materials_path = data_dir + "/" + character_name + "_materials.npy"

[X, _, _, T, _, _] = igl.read_obj(mesh_path)
dim = 2
X = X[:, :dim]
X = normalize_and_center(X)

if texture_path is not None:
    image = np.array(Image.open(texture_path))[:, :, :3]/255
    uv = np.load(uv_path)

muscle_fibers = np.load(muscle_fiber_path)[0]
norm = np.linalg.norm(muscle_fibers, axis=1)
muscle_exists = norm > 1e-6
inds = np.where(muscle_exists)[0]
J = deformation_jacobian(X, T)
vol = volume(X, T)
K = emu_force_matrix(X, muscle_fibers, vol, J)

variance = np.zeros((T.shape[0]))
variance[muscle_exists] = 1


ps.init()
ps.set_SSAA_factor(4)
ps.set_ground_plane_mode("none")
ps.look_at([0, 0, 3], [0, 0, 0])
mesh = ps.register_surface_mesh(character_name, X, T)   

if texture_path is not None:
    mesh.add_parameterization_quantity("uv", uv, enabled=True)
    mesh.add_color_quantity("texture", image,defined_on='texture', enabled=True, param_name="uv")

ps.screenshot(result_dir + "/texture.png", transparent_bg=True)

ps.load_color_map("purples_11", colormap_dir + "/Purples_11.png")
mesh.add_scalar_quantity("distribution", variance, enabled=True, cmap='purples_11', defined_on='faces')
ps.screenshot(result_dir + "/variance.png", transparent_bg=True)

# build load modes. 
materials = np.load(materials_path)
ym = materials[:, 0]
pr = materials[:, 1]


ps.load_color_map('Oranges_3', colormap_dir + "/Oranges_3.png")
mesh.add_scalar_quantity("ym", ym, defined_on='faces', enabled=True, cmap='Oranges_3')
ps.screenshot(result_dir + "/ym.png", transparent_bg=True)

mu, lam = ympr_to_lame(ym=ym, pr=pr)



M = massmatrix(X=X, T=T)
M_sqrt = sp.sparse.diags(np.sqrt(M.diagonal()))
H = linear_elasticity_hessian(X=X, T=T, mu=mu, lam=lam)
M_sqrti = sp.sparse.diags(1 / M_sqrt.diagonal())

pinned_vertices = np.load(pinned_path)
pI = np.where(pinned_vertices)[0]
H_pin = dirichlet_penalty(pI, X[pI, :], X.shape[0], 1e9)[0]
H = H + H_pin

sigma_F_sqrt = 1e7* K.T.tocsc()[:, muscle_exists] @  sp.sparse.diags(np.sqrt(variance.flatten()[muscle_exists])) 
m =10
L = low_rank_covariance_folding(H, sigma_F_sqrt.toarray(), dim)
Ui, Si, Vi = np.linalg.svd(M_sqrt @ L, full_matrices=False)
W = M_sqrti @ Ui
W = W[:, :m]

ps.load_color_map("RdBu_11", colormap_dir + "/RdBu_11.png")
for i in range(W.shape[1]):
    w = W[:, i]
    vmax = np.max(np.abs(w))
    mesh.add_scalar_quantity(f"fd_se_mode_{i}", W[:, i], vminmax=[-vmax, vmax], defined_on='vertices', enabled=True, cmap='RdBu_11')
    ps.screenshot(result_dir + f"/fd_se_mode_{i}.png", transparent_bg=True)

k = 50
[cI, cW] = spectral_cubature(X, T, W, k)

bc = average_onto_simplex(X, T)
bc_cI = bc[cI]

radius_min = 0.01
radius_max = 0.1

sphere_Ve, sphere_Ee = circle(radius=1, n=300)
sphere_V, sphere_F = igl.triangle.triangulate(sphere_Ve, sphere_Ee, flags="qpa0.5")
sphere_V = sphere_V[None]
sphere_V = np.repeat(sphere_V, k, axis=0)

sphere_Ve = np.repeat(sphere_Ve[None], k, axis=0)

radii = (cW - np.min(cW))/(np.max(cW) - np.min(cW)) * (radius_max - radius_min) + radius_min
sphere_V *= radii[:, None, None]
sphere_V += bc_cI[:, None, :]

sphere_Ve = sphere_Ve * radii[:, None, None]
sphere_Ve += bc_cI[:, None, :]

for i in range(k):
    mesh.remove_all_quantities()
    mesh.set_color([1, 1, 1])
    verts = np.concatenate([sphere_V[i], 0.01*np.ones((sphere_V[0].shape[0], 1))], axis=1)
    ps.register_surface_mesh(f"circle_{i}", verts, sphere_F, color=np.array([8,48,107])/255)

    verts_e = np.concatenate([sphere_Ve[i], 0.01*np.ones((sphere_Ve[0].shape[0], 1))], axis=1)
    ps.register_curve_network(f"circle_{i}", verts_e, sphere_Ee, color=np.array([0, 0, 0])/255, radius=0.001)

ps.screenshot(result_dir + "/cubature.png", transparent_bg=True)
ps.str_to_projection_mode("orthographic")

ps.show()


