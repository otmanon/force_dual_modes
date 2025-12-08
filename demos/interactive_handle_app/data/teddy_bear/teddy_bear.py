

import os
import polyscope as ps
import gpytoolbox as gpt
import numpy as np
from PIL import Image
import igl
import scipy as sp

import igl.triangle

import force_dual_modes as fdm
import simkit as sk

ps.init()

dir = os.path.dirname(__file__)
name = "teddy_bear"

png_path = dir + "/" + name + ".png"
image = Image.open(png_path)
X = gpt.png2poly(png_path)
V_list = []
E_list = []
indices = [0]#range(len(X))#[0, 12, 14, 3, 4, 6, 2, 5,7, 8, 9, 10]
for i in indices:
    # ps.register_point_cloud(str(i), X[i])
    x = X[i][:-1, :]
    E = sk.closed_polyline(x)
    V_list.append(x)
    E_list.append(E)
    ps.register_curve_network("mesh_" + str(i), x, E)


V_final, E_final = fdm.combine_meshes(V_list, E_list)
V_final, SVI, SVJ, _no = igl.remove_duplicate_vertices(V_final, E_final, 15.0)
E_final = SVJ[E_final]
[vertices, faces, _, _, _] = igl.triangle.triangulate(V_final, E_final, flags="qVa100")
bc = sk.average_onto_simplex(vertices, faces)


igl.writeOBJ(dir +  "/" + name + ".obj", np.concatenate( [vertices, np.zeros((vertices.shape[0], 1))], axis=1), faces)
uv=vertices / [image.width, image.height]
np.save(dir + "/" + name + "_uv.npy", uv )


mesh = ps.register_surface_mesh("mesh", vertices, faces, edge_width=0)
mesh.add_parameterization_quantity("test_param",  uv,
                                defined_on='vertices')

Xn = sk.normalize_and_center(V_final)
_, pinned_vertices = sk.common_selections.center_indices(Xn, 0.1)

np.save(dir + "/"+ name + "_center_pinned_vertices.npy", pinned_vertices)
  
  
  
# M = sk.massmatrix(vertices, faces)
distribution = np.ones((vertices.shape[0], 1)) 
np.save(dir + "/" + name + "_standard_distribution.npy", distribution)


# let's build a clustering
import simkit as sk
L = sk.dirichlet_laplacian(vertices, faces)
M = sk.massmatrix(vertices, faces)
Mi = sp.sparse.diags(1.0/M.diagonal())
[D, W] = sk.eigs(L, 5, M=M)
W = W.real
# Wt = sk.average_onto_simplex(W, faces)
# cluster_labels = sk.spectral_clustering(Wt, 6)[0]

from sklearn.mixture import GaussianMixture
clustered_covariances = GaussianMixture(6).fit(W).predict_proba(W).T


# covariances = fdm.force_covariances_from_clusters(vertices, faces, cluster_labels)
# clustered_covariances = np.array([Mi @cov.diagonal() for cov in covariances])    

np.save(dir + "/" + name + "_clustered_covariances.npy", clustered_covariances.T)


import polyscope as ps
ps.init()
mesh = ps.register_surface_mesh("mesh", vertices, faces)
# mesh.add_scalar_quantity("cluster", cluster_labels, cmap='rainbow', enabled=True, defined_on='faces')
# ps.show()

for i in range(clustered_covariances.shape[0]):
    mesh.add_scalar_quantity("covariance_" + str(i),  clustered_covariances[i].flatten(), enabled=True, defined_on='vertices')
ps.show()


# vals = np.array(image)
# mesh.add_color_quantity("test_vals", vals[:, :, 0:3]/255,
#                         defined_on='texture', param_name="test_param",
#                             enabled=True)
# ps.show()

