import numpy as np
import igl
import os

# from examples.localized_subspaces.adaptive_subspace_handle.Subspaces import AdaptiveSubspaceParams, ForceDualModesParams
from simkit.pairwise_distance import pairwise_distance
from simkit.normalize_and_center import normalize_and_center
from simkit.sims.elastic.ElasticFEMSim import ElasticFEMSimParams

class Subspace():
    full = 0
    skinning_eigenmodes = 1
    modal_analysis = 2
    force_dual_skinning_eigenmodes = 3
    force_dual_modal_analysis = 4
    greens_function = 5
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
        if subspace == Subspace.greens_function:
            return "greens_function"
        return "unknown"

dir = os.path.dirname(__file__)
data_dir = dir + "/../deps/simkit/data/"
class AdaptiveSubspaceAppConfig():

        def __init__(self):
            self.character_name = "octopus"
            self.init_from_name(self.character_name)
            return
        
        def init_from_name(self, name, d=3):
            self.character_name = name
            self.data_dir = data_dir + "/" + str(d) + "d/" + self.character_name + "/"
            self.result_dir = dir + "/results/" + self.character_name + "/"
            if d == 2:
                self.mesh_file = self.data_dir + "/" + self.character_name + ".obj"
            else:
                self.mesh_file = self.data_dir + "/" + self.character_name + ".mesh"

            self.dim = d
            self.distribution_path = self.data_dir + "/" + self.character_name + "_distribution.npy"
            self.pinned_vertices_path = self.data_dir + "/" + self.character_name + "_pinned_vertices.npy"
            self.contact_vertices_path = self.data_dir + "/" + self.character_name + "_contact_vertices.npy"
            self.materials_path = self.data_dir + "/" + self.character_name + "_materials.npy"

            self.read_cache = True
            self.subspace_type =  Subspace.force_dual_skinning_eigenmodes            
            self.cache_dir = self.result_dir + "/adaptive_cache/" + Subspace.name(self.subspace_type)
            self.uv_path = self.data_dir + "/" + self.character_name + "_uv.npy"
            self.texture_path = self.data_dir + "/" + self.character_name + ".png"
       

            self.gravity_magnitude = 0
            
            self.sim_params = ElasticFEMSimParams( h=1e-2, rho=1e3, ym=1e7, pr=0.45,
                                        material='neo-hookean')
            self.sim_params.solver_p.do_line_search = True
            self.m = 5
            self.k = 200
            self.vis_subspace = False
            self.save_video = False 
            self.load_selection =None

class OctopusConfig(AdaptiveSubspaceAppConfig):
     
     def __init__(self):
            super().__init__()
            self.init_from_name("octopus")

class LegConfig(AdaptiveSubspaceAppConfig):

        def __init__(self):
            super().__init__()
            self.init_from_name("leg")

class ElephantConfig(AdaptiveSubspaceAppConfig):

        def __init__(self):
            super().__init__()
            self.init_from_name("elephant")

class SeaTurtleConfig(AdaptiveSubspaceAppConfig):

        def __init__(self):
            super().__init__()
            self.init_from_name("sea_turtle")

class PegasusConfig(AdaptiveSubspaceAppConfig):

        def __init__(self):
            super().__init__()
            self.init_from_name("pegasus")
            
            self.materials_path = self.data_dir + "/" + self.character_name + "_materials.npy"

class SunfishConfig(AdaptiveSubspaceAppConfig):

        def __init__(self):
            super().__init__()
            self.init_from_name("sunfish")
            
class SealConfig(AdaptiveSubspaceAppConfig):

        def __init__(self):
            super().__init__()
            self.init_from_name("seal")
            
            
class CerberusConfig(AdaptiveSubspaceAppConfig):

        def __init__(self):
            super().__init__()
            self.init_from_name("cerberus")
            
class ArticunoConfig(AdaptiveSubspaceAppConfig):

        def __init__(self):
            super().__init__()
            self.init_from_name("articuno")

class BulldogConfig(AdaptiveSubspaceAppConfig):

        def __init__(self):
            super().__init__()
            self.init_from_name("bulldog")


class ArmMuscleConfig(AdaptiveSubspaceAppConfig):

        def __init__(self):
            super().__init__()
            self.init_from_name("arm", d=2)
            # self.mesh_file = data_dir + "/2d/" + self.character_name + "/" + self.character_name + ".obj"




class TeddyBearConfig(AdaptiveSubspaceAppConfig):

        def __init__(self):
            super().__init__()
            self.init_from_name("teddy_bear",d=2)
            self.materials_path = None
            
            

class GhostConfig(AdaptiveSubspaceAppConfig):

        def __init__(self):
            super().__init__()
            self.init_from_name("ghost",d=2)
            
            
class ChickenWingConfig(AdaptiveSubspaceAppConfig):

        def __init__(self):
            super().__init__()
            self.init_from_name("chicken_wing",d=2)
            
            
class JesterConfig(AdaptiveSubspaceAppConfig):

        def __init__(self):
            super().__init__()
            self.init_from_name("jester",d=2)
            
            
class GripperConfig(AdaptiveSubspaceAppConfig):

        def __init__(self):
            super().__init__()
            self.init_from_name("gripper",d=2)