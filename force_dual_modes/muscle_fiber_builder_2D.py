import polyscope as ps
import polyscope.imgui as psim
import numpy as np
import igl
import os

import gpytoolbox as gpt
from simkit.diffuse_scalar import diffuse_scalar
from simkit.edge_lengths import edge_lengths
from simkit.pairwise_distance import pairwise_distance

def muscle_fiber_builder_2D(X, T, mask=None, path=None):

    if path is None:
        path = "./muscle_fiber.npy"

    mask = mask.astype(bool)
    dim = X.shape[1]

    if mask is None:
        mask = np.zeros((T.shape[0], 1)).astype(bool)

    mu = mask + 1e-8

    num_muscles = mask.shape[1]
    Ps = np.zeros((num_muscles, 1, dim))
    Is = np.zeros((num_muscles, 1), dtype=int)

    Pt = np.zeros((num_muscles, 1, dim))
    It = np.zeros((num_muscles, 1), dtype=int)
    G = gpt.grad(X, T)
    
    bI_inside_muscle = [ np.unique(T[mask[:, i]].flatten()) for i in range(num_muscles) ]
    dt = np.mean(edge_lengths(X, igl.edges(T)))**2
    order = 1
    curr_muscle = 0
    ds = np.zeros((num_muscles, T.shape[0], dim))
    ws = np.zeros((num_muscles, X.shape[0], 1))
    ps.init()

    def callback():
        nonlocal Ps, Is, Pt, It, dt,  curr_muscle, order
        win_pos = psim.GetMousePos()    
        view = ps.get_camera_view_matrix()
        camera_pos = np.linalg.inv(view)[:3, 3]  # get camera positio


        changed, curr_muscle = psim.SliderInt("Point index", curr_muscle, 0, num_muscles-1)
        if changed:
            mesh.add_scalar_quantity("w", ws[curr_muscle].flatten(), defined_on='vertices', enabled=True, vminmax=np.array([0, 1.]))
            mesh.add_vector_quantity("d", ds[curr_muscle], defined_on='faces', enabled=True)
            mesh.add_scalar_quantity("winding", mask[:, curr_muscle], defined_on='faces', enabled=True)
            ps.register_point_cloud("source", Ps[curr_muscle], radius=0.01)
            ps.register_point_cloud("target", Pt[curr_muscle], radius=0.01)

        click = False
        left_click = False
        right_click = False
        if psim.IsMouseClicked(0):
            left_click = True
        if psim.IsMouseClicked(1):
            right_click = True

        click = left_click or right_click
        shift = psim.IsKeyPressed(psim.ImGuiKey_LeftShift)
        if click and shift:
            pos = ps.screen_coords_to_world_position(win_pos).reshape(-1, 3)
            depth = np.linalg.norm(pos - camera_pos)
            D = pairwise_distance(pos[:, :dim], X)
            ind = np.argmin(D).reshape(-1)
            if left_click:
                Is[curr_muscle] = np.array([ind])
                Ps[curr_muscle] = pos[:, :dim]
                ps.register_point_cloud("source", Ps[curr_muscle], radius=0.01)
            if right_click:
                It[curr_muscle] = np.array([ind])
                Pt[curr_muscle] = pos[:, :dim]
                ps.register_point_cloud("target", Pt[curr_muscle], radius=0.01)

        if psim.Button("Diffuse"):
            I = np.concatenate([Is[curr_muscle], It[curr_muscle]]).flatten()
            bc = np.zeros((I.shape[0], 1))
            bc[-1] = 1

            maski = mask[:, curr_muscle].flatten()
            mui = mu[:, curr_muscle]
            wi = diffuse_scalar(X, T, [I], [bc], dt , mu=mui, ord=order)
            di =(G @ wi).reshape(-1, dim, order='F')
            dinorm = np.linalg.norm(di, axis=1)
            di[maski] /= dinorm[maski].reshape(-1, 1)
            di = di * maski.reshape(-1, 1)*1.

            ds[curr_muscle] = di
            ws[curr_muscle] = wi
            vmin = ws[curr_muscle, bI_inside_muscle[curr_muscle].flatten()].min()
            vmax = ws[curr_muscle, bI_inside_muscle[curr_muscle].flatten()].max()
            mesh.add_scalar_quantity("w", ws[curr_muscle].flatten(), defined_on='vertices', enabled=True, vminmax=np.array([0, 1.]))
            mesh.add_vector_quantity("d", 1000*ds[curr_muscle], defined_on='faces', enabled=True)

        psim.SameLine()
        changed, dt = psim.InputFloat("dt", dt)
        changed, order = psim.InputInt("order", order)


        if psim.Button("Save"):
            np.save(path, ds)
        pass


    mesh = ps.register_surface_mesh("arm", X, T)
    mesh.add_scalar_quantity("winding", mask[:, curr_muscle], defined_on='faces', enabled=True)
    ps.set_ground_plane_mode("none")
    ps.set_automatically_compute_scene_extents(False)
    ps.register_point_cloud("source", Ps[curr_muscle], radius=0.01)
    ps.register_point_cloud("target", Pt[curr_muscle], radius=0.01)
    ps.set_user_callback(callback)
    ps.show()



