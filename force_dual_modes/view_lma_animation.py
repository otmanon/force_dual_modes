from pathlib import Path
import simkit as sk
import os
import time
import numpy as np
import igl
from PIL import Image

def view_lma_animation(X, T, B, period=24, directory=None, uv_path=None, tex_path=None):
    import polyscope as ps
    ps.init()
    
    dim = X.shape[1]
    
    if directory is not None:
        os.makedirs(directory, exist_ok=True)
        
    mesh = ps.register_surface_mesh("mesh", X, T, material="flat")
    F, _, _ = igl.boundary_facets(T)
    [Ve, Ee, IJ, JI] = igl.remove_unreferenced(X, F)
    curve = ps.register_curve_network("curve", Ve, Ee, material="flat", color=[0, 0, 0])
    ps.set_ground_plane_mode("none")
    
    if uv_path is not None and tex_path is not None:
        uv = np.load(uv_path)
        texture = np.array(Image.open(tex_path))[:, :, 0:3]/255
        mesh.add_parameterization_quantity("test_param",  uv,
                                        defined_on='vertices')
        mesh.add_color_quantity("test_vals", texture,
                                    defined_on='texture', param_name="test_param",
                                        enabled=True)
    # ps.show()
    
    for i in range(B.shape[1]):
        B_i = B[:, i]
        
        if directory is not None:
            mode_dir = os.path.join(directory, str(i).zfill(2))
            os.makedirs(mode_dir, exist_ok=True)
        for t in range(period + 1):
            d = B_i * np.sin(2 * np.pi * t / period)
            X_i = X + d.reshape(-1, dim)
            mesh.update_vertex_positions(X_i)
            curve.update_node_positions(X_i[JI])
            ps.frame_tick()
            
            if directory is None:
                time.sleep(0.01)
            if directory is not None:
                ps.screenshot(os.path.join(mode_dir, str(t).zfill(4) + ".png"))
            
            if directory is not None:
                sk.filesystem.video_from_image_dir(mode_dir, os.path.join(directory, str(i).zfill(2) + ".mp4"), fps=100)
                    

