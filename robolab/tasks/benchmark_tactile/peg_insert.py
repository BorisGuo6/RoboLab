# Tactile-dexterous benchmark task: insert a peg into a hole (contact-rich + occluded).
# Generation method: demo-based replay (ViHaTeleop peg demos) with tactile regenerated in-scene.
from dataclasses import dataclass
import isaaclab.envs.mdp as mdp
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from robolab.core.task.task import Task
from robolab.core.task.conditionals import object_at, object_in_contact

@configclass
class PegInsertTerminations:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # peg xy within tolerance of hole_1 and inserted (below rim)
    success = DoneTerm(func=object_at,
        params={"object": "peg", "target": "hole_1", "tolerance": 0.01})

@dataclass
class PegInsertTask(Task):
    scene = None                       # bind to peg scene (2x factory_hole + peg)
    contact_object_list = ["peg", "hole_1", "hole_2"]
    terminations = PegInsertTerminations
    instruction = {"default": "Insert the peg into the hole"}
    attributes = ["contact-rich", "occluded"]
    episode_length_s = 20
    task_name = "peg_insert"
    # GEN: demo-based replay -> /home/a/dgn2/peg_all.npz ; tactile via peg_util_rtac (camera regen)
