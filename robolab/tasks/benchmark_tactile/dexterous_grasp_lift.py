# Tactile-dexterous benchmark task: grasp an object and lift it off the table.
# Axis: prehensile + sustained.  Generation method: demo-free Dexonomy (219 grasps, 100% tactile).
# Success is hand-agnostic (object_picked_up) so it works for the 16-DOF LEAP hand.
from dataclasses import dataclass
import isaaclab.envs.mdp as mdp
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from robolab.core.task.task import Task
from robolab.core.task.conditionals import object_picked_up, object_in_contact

@configclass
class DexGraspLiftTerminations:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # object lifted >=3cm off the table = success (hand-agnostic)
    success = DoneTerm(func=object_picked_up,
        params={"object": "dgn_obj", "surface": "table", "distance": 0.03})

@dataclass
class DexGraspLiftTask(Task):
    # scene: FR3 + 16-DOF LEAP + DGN2 object + 4 fingertip depth tactile cameras
    # (built by demo_free scene recipe; swap import_scene(...) here for a usda variant)
    scene = None                       # bind at registration to FrankaLeapDGN2Scene
    contact_object_list = ["dgn_obj", "table"]
    terminations = DexGraspLiftTerminations
    instruction = {
        "default": "Grasp the object and lift it off the table",
        "specific": "Close the fingers around the object and raise it clear of the surface",
    }
    attributes = ["prehensile", "sustained"]     # tactile axes, NOT vision axes
    episode_length_s = 15
    task_name = "dex_grasp_lift"
    # GEN: demo-free Dexonomy -> /home/a/dgn2/batch_grasps/*.npz ; tactile (T,4,15,20) via demo_free_tac
