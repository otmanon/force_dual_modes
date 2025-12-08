import numpy as np

import igl

import polyscope as ps
import polyscope.imgui as psim
from PIL import Image
from simkit.pairwise_distance import pairwise_distance
from .AdaptiveClickFEMSim import AdaptiveClickFEMSim


def handle_app_static_subspace(X, T, sim : AdaptiveClickFEMSim, uv=None, texture=None, material="flat"):
    dim = X.shape[1]
    z, z_dot = sim.rest_state()
    depth = 0
    ps.init()
    ps.remove_all_structures()
    if T.shape[1] == 4:
        F = igl.boundary_facets(T)
    else:
        F = T
    mesh = ps.register_surface_mesh("mesh", X, F, material=material)
    
            
    if texture is not None and uv is not None:
        uv_vals = np.load(uv)
        mesh.add_parameterization_quantity("test_param",  uv_vals,
                                        defined_on='vertices')
        texture_vals = np.array(Image.open(texture))
        texture_vals = texture_vals[:, :, 0:3]/255
        mesh.add_color_quantity("test_vals", texture_vals,
                                    defined_on='texture', param_name="test_param",
                                        enabled=True)
    
    pc = None
    x = X.reshape(-1, dim)    
    def callback():
        nonlocal z, z_dot, depth, pc
        
        if psim.IsMouseClicked(1) or psim.IsKeyDown(psim.ImGuiKey_A):     
            win_pos = psim.GetMousePos()    
            view = ps.get_camera_view_matrix()
            camera_pos = np.linalg.inv(view)[:3, 3]  # get camera positio
            pos = ps.screen_coords_to_world_position(win_pos).reshape(-1, 3)    # use polyscope to find intersection into scene
            depth = np.linalg.norm(pos - camera_pos)    # remember depth for future dragging
            x = sim.B @ z + sim.x0
            D = pairwise_distance(pos[:, :dim], x.reshape(-1, dim))    # get distance to all points in mesh
            new_ind = np.argmin(D).reshape(-1)
            
            sim.add_handle(new_ind, pos[:, :dim])
            pc = ps.register_point_cloud("handle", sim.u_handle + sim.x0_handle, radius=0.01,
                                         color=np.array([0, 0, 0]), material=material)
            pc.add_scalar_quantity("radius", 0.03 * np.ones(sim.num_handles), enabled=False)
            pc.set_point_radius_quantity("radius", autoscale=False)
            
            
        if sim.num_handles > 0 and  psim.IsKeyDown(psim.ImGuiKey_Space): 
            win_pos = psim.GetMousePos()    
            view = ps.get_camera_view_matrix()
            camera_pos = np.linalg.inv(view)[:3, 3]  # get camera positio
            ray = ps.screen_coords_to_world_ray(win_pos)   # shoot ray from camera into scene
            handle_pos = (camera_pos + depth * ray)[:dim]
            D = pairwise_distance(handle_pos.reshape(1, dim), sim.u_handle + sim.x0_handle)
            index = D.argmin()
            if D[:, index] < 0.5:
                sim.update_handle_position(index, handle_pos)
                pc.update_point_positions(sim.u_handle + sim.x0_handle)
                picked = np.zeros((sim.num_handles), dtype=bool)
                picked[index] = True
                pc.add_scalar_quantity("radius", picked*0.06 + ~picked*0.03, enabled=False)
                pc.set_point_radius_quantity("radius", autoscale=False)
                
        if sim.num_handles > 0 and  psim.IsKeyDown(psim.ImGuiKey_X): 
            win_pos = psim.GetMousePos()    
            view = ps.get_camera_view_matrix()
            camera_pos = np.linalg.inv(view)[:3, 3]  # get camera positio
            handle_pos = ps.screen_coords_to_world_position(win_pos).reshape(-1, 3)[:, :dim]    # use polyscope to find intersection into scene
            D = pairwise_distance(handle_pos, sim.u_handle + sim.x0_handle)
            index = D.argmin()
            if D[:, index] < 0.5:
                sim.remove_handle(index)
                pc = ps.register_point_cloud("handle", sim.u_handle + sim.x0_handle, radius=0.01,
                                            color=np.array([1, 0, 0]))
                pc.add_scalar_quantity("radius",  0.03 * np.ones(sim.num_handles), enabled=False)
                pc.set_point_radius_quantity("radius", autoscale=False)
            
            

        z_next = sim.step(z, z_dot)
        z_dot = (z_next - z)/ sim.p.h
        z = z_next.copy()    
        x = (sim.B @ z + sim.x0)
        mesh.update_vertex_positions(x.reshape(-1, dim))
        return

    ps.set_ground_plane_mode("none")
    ps.set_user_callback(callback)
    ps.show()
    pass