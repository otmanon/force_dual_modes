import os
import polyscope as ps
import polyscope.imgui as psim
import igl
import numpy as np

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(__file__, "../../../../")))

from simkit.diffuse_scalar import diffuse_scalar
from simkit.dirichlet_laplacian import dirichlet_laplacian
from simkit.harmonic_coordinates import harmonic_coordinates
from simkit.pairwise_distance import pairwise_distance
from simkit.volume import volume



dir = os.path.dirname(__file__)

# # 2D character creation
character_name = "jester"
distribution_name = "distribution"
data_dir = dir + "/../../../data/2d/" + character_name + "/" 
mesh_file = data_dir + "/" + character_name + ".obj"
[X, _, _, T, _, _] = igl.readOBJ(mesh_file)
F = T
X = X[:, :2]
dim = 2

# # 3D character creation
character_name = "sunfish"
distribution_name = "distribution"
data_dir = dir + "/../../../data/3d/" + character_name + "/" 
mesh_file = data_dir + "/" + character_name + ".mesh"
[X, T, F] = igl.readMESH(mesh_file)
F, _, _ = igl.boundary_facets(T)
dim = 3

Ps = [np.zeros((0, dim))]
bIs = [np.zeros((0), dtype=int)]
Ws = [np.zeros((X.shape[0], 1))]
currField = 0
pc = None

E = igl.edges(F)
l = volume(X, E)
dt = np.mean(l**2)
order =1

exponent = 1
alpha = 1.0


pu_power = 1
ps.init()


def callback():
    global Ps, bIs, currField, dt, exponent, pc, order, alpha, pu_power
    win_pos = psim.GetMousePos()    
    view = ps.get_camera_view_matrix()
    camera_pos = np.linalg.inv(view)[:3, 3]  # get camera position

    changed, currField = psim.SliderInt("Point index", currField, 0, len(Ws)-1)
    if changed:
        mesh.add_scalar_quantity("W" + str(currField), Ws[currField].flatten(), defined_on='vertices', enabled=True, vminmax=np.array([0, 1.]))
    
    if psim.IsMouseClicked(1):     
        pos = ps.screen_coords_to_world_position(win_pos)[:dim].reshape(-1, dim)    # use polyscope to find intersection into scene
        D = pairwise_distance(pos, X.reshape(-1, dim))    # get distance to all points in mesh
        ind = np.argmin(D).reshape(-1)    # find closest point
        Ps[currField] = np.vstack([Ps[currField] , pos])    # add point to list
        bIs[currField] = np.hstack([bIs[currField] , ind])    # add index to list
        pc = ps.register_point_cloud("clicked", Ps[currField], radius=0.01)   #vis
        
    if(psim.Button("Add scalar field")):
        Ws.append(np.zeros((X.shape[0], 1)))
        mesh.add_scalar_quantity("W" + str(len(Ws) - 1), Ws[-1].flatten(), defined_on='vertices', enabled=True, vminmax=np.array([0, 1.]))
        if pc is not None:
            ps.remove_point_cloud("clicked")
        Ps.append(np.zeros((0, dim)))
        bIs.append(np.zeros((0), dtype=int))
        currField = len(Ws) - 1

    if (psim.Button("Harmonic Coordinates")):
        W = harmonic_coordinates(X, T, bIs[currField])[:, -1]
        Ws[currField] = W
        mesh.add_scalar_quantity("W" + str(currField), W.flatten(), defined_on='vertices', enabled=True, vminmax=np.array([0, 1.]))

    if (psim.Button("Diffuse From Handles")):
        W = diffuse_scalar(X, T, bIs[currField], np.ones((bIs[currField].shape[0], 1)), dt, ord=order)
        Ws[currField] = W
        mesh.add_scalar_quantity("W" + str(currField), W.flatten(), defined_on='vertices', enabled=True, vminmax=np.array([0, 1.]))
    psim.SameLine()
    changed, dt = psim.InputFloat("dt", dt) 
    change, order = psim.InputInt("order", order)

    if (psim.Button("Exponent")):
        Ws[currField] =  Ws[currField] **exponent
        mesh.add_scalar_quantity("W" + str(currField), Ws[currField].flatten(), defined_on='vertices', enabled=True, vminmax=np.array([0, 1.]))
    psim.SameLine()
    changed, exponent = psim.InputFloat("exponent", exponent)

    if (psim.Button("Renormalize")):
        Ws[currField] = (Ws[currField] - np.min(Ws[currField]))/(np.max(Ws[currField]) - np.min(Ws[currField]))
        mesh.add_scalar_quantity("W" + str(currField), Ws[currField].flatten(), defined_on='vertices', enabled=True, vminmax=np.array([0, 1.]))
    
    if (psim.Button("Sigmoid")):
        Ws[currField] = 1.0/(1.0 + np.exp(-alpha * (Ws[currField] - 0.5)))
        mesh.add_scalar_quantity("W" + str(currField), Ws[currField].flatten(), defined_on='vertices', enabled=True, vminmax=np.array([0, 1.]))
    psim.SameLine()
    changed, alpha = psim.InputFloat("alpha", alpha)
    
    # if (psim.Button("Partition Unity")):
    #     Ws_arr = np.array(Ws)
    #     for i in range(Ws_arr.shape[1]):
    #         Ws_arr[:, i] = Ws_arr[:, i]**pu_power /np.sum(Ws_arr[:, i], axis=0)
    
    # psim.SameLine()
    # changed, pu_power = psim.InputFloat("power", pu_power)

    if psim.Button("Clear Handles"):
        Ps[currField]  = np.zeros((0, dim))
        bIs[currField] = np.zeros((0), dtype=int)
        if pc is not None:
            ps.remove_point_cloud("clicked")
        pc = None

    if psim.Button("Save"):
        np.save(data_dir + "/" + character_name + "_" + distribution_name + ".npy", np.concatenate(Ws, axis=1))
       


ps.set_ground_plane_mode("none")

mesh = ps.register_surface_mesh(character_name, X, F)
mesh.add_scalar_quantity("W0", Ws[0].flatten(), defined_on='vertices', enabled=True)
ps.set_user_callback(callback)
ps.show()