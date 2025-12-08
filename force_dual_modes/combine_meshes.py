import numpy as np

def combine_meshes(V_list, E_list):
    X = np.zeros((0, V_list[0].shape[1]))
    E = np.zeros((0, E_list[0].shape[1]), dtype=int)
    for i, Ei in enumerate(E_list):
        E0 = Ei + X.shape[0]
        X = np.append(X, V_list[i], axis=0)
        E = np.append(E, E0, axis=0)
    return X, E