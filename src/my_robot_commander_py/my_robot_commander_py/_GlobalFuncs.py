import os, sys, pathlib, time, re, glob, math, copy
import numpy as np

#############################################################################################################################
def quat2euler(w, x, y, z):
    sinr_cosp = 2*(w*x + y*z)
    cosr_cosp = 1 - 2*(x*x + y*y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2*(w*y - z*x)
    if abs(sinp) >= 1:
        pitch = math.copysign(math.pi/2, sinp) # use 90 degrees if out of range
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2*(w*z + x*y)
    cosy_cosp = 1 - 2*(y*y + z*z)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return roll, pitch, yaw

#############################################################################################################################
import pinocchio
def getLegIK(pinocchio_model, pinocchio_data, pinocchio_joint_inits, pinocchio_leg_ids, target_positions, 
             damping_factor=1e-6, delta_time=0.1, max_iter=100, eps=1e-4):
    joint_angle = pinocchio_joint_inits.copy()
    for _ in range(max_iter):
        pinocchio.forwardKinematics(pinocchio_model, pinocchio_data, joint_angle)
        pinocchio.updateFramePlacements(pinocchio_model, pinocchio_data)
        pinocchio_base_frame = pinocchio_data.oMf[pinocchio_model.getFrameId('base_link')] 
 
        delta_positions, joint_Jacobs = [], []
        for leg_id, target_position in zip(pinocchio_leg_ids, target_positions):
            #curr_position = pinocchio_data.oMf[leg_id].translation                               # world frame
            curr_position = pinocchio_base_frame.actInv(pinocchio_data.oMf[leg_id]).translation   # base frame
            delta_positions.append(curr_position - target_position)
            
            full_Jacob = pinocchio.computeFrameJacobian(pinocchio_model, pinocchio_data, joint_angle, leg_id, 
                                                        pinocchio.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:3, :]
            joint_Jacobs.append(full_Jacob[:, 6:])  # with only the leg Jacobian

        delta_position_full = np.concatenate(delta_positions)
        if np.linalg.norm(delta_position_full) < eps:
            break

        joint_Jacob_all = np.vstack(joint_Jacobs)
        joint_velocity = np.zeros(pinocchio_model.nv)
        joint_velocity[6:] = -joint_Jacob_all.T @ np.linalg.inv(
            joint_Jacob_all @ joint_Jacob_all.T + damping_factor*np.eye(joint_Jacob_all.shape[0])) @ delta_position_full
    
        joint_angle = pinocchio.integrate(pinocchio_model, joint_angle, joint_velocity*delta_time)
    return joint_angle
def sineWalkGait_getTarget(home_positions, gait_phase, swing_fraction, lift, x_stride, y_stride, x_shift, y_shift,
                           phase_offsets=[0.00, 0.50, 0.75, 0.25]):          # FL, FR, BL, BR
    target_feet = []
    for leg_idx in range(len(home_positions)):
        target_x = home_positions[leg_idx][0]
        target_y = home_positions[leg_idx][1]
        target_z = home_positions[leg_idx][2]
        
        is_group_a       = (leg_idx == 0 or leg_idx == 3)
        is_group_b       = (leg_idx == 1 or leg_idx == 2)
        is_group_backLeg = (leg_idx == 2 or leg_idx == 3)
        
        local_phase = copy.deepcopy(gait_phase)
        if swing_fraction <= 0.25:
            local_phase += phase_offsets[leg_idx]
        elif is_group_b:
            local_phase += 0.5
        if local_phase >= 1.0:
            local_phase -= 1.0

        x_offset, y_offset, z_offset = 0.0, 0.0, 0.0
        if local_phase < swing_fraction:
            swing_progress = local_phase/swing_fraction
            z_offset = lift*np.sin(swing_progress*np.pi)
            if swing_fraction >= 0.5:
                x_offset = -x_stride + 2.0*x_stride*swing_progress
                y_offset = -y_stride + 2.0*y_stride*swing_progress
            else:
                x_offset = -x_stride*np.cos(swing_progress*np.pi)
                y_offset = -y_stride*np.cos(swing_progress*np.pi)
        else:
            stance_progress = (local_phase - swing_fraction)/(1.0 - swing_fraction)
            z_offset = 0.0
            x_offset = x_stride - 2.0*x_stride*stance_progress
            y_offset = y_stride - 2.0*y_stride*stance_progress
        if is_group_backLeg:
            target_x -= (x_offset + x_shift)
        else:
            target_x += (x_offset + x_shift)
            
        target_y += (y_offset + y_shift)
        target_z -= z_offset
        target_feet.append(np.array([target_x, target_y, target_z]))
    return target_feet
#############################################################################################################################
import mujoco, mujoco.viewer
def renderForceArrow(viewer, mujoco_data, mujoco_body_id, push_force_vec, push_force_max):
    if viewer is None:
        return
    arrow_radius  = 0.008        #m
    max_arrow_len = 1.0         #m
    force_xyz = np.array(push_force_vec, dtype=np.float64)
    force_mag = float(np.linalg.norm(force_xyz))
    force_vec = max_arrow_len*force_xyz/push_force_max

    viewer_scn = viewer.user_scn
    viewer_scn.ngeom = 0

    start_pos = np.array(mujoco_data.xpos[mujoco_body_id], dtype=np.float64)
    end_pos   = start_pos + force_vec
    
    viewer_geom = viewer_scn.geoms[viewer_scn.ngeom]
    mujoco.mjv_initGeom(
        viewer_geom,
        type=mujoco.mjtGeom.mjGEOM_ARROW,
        size=np.zeros(3),
        pos=np.zeros(3),
        mat=np.eye(3).flatten(),
        rgba=np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32)
    )
    mujoco.mjv_connector(
        viewer_geom, 
        mujoco.mjtGeom.mjGEOM_ARROW, 
        arrow_radius, 
        start_pos, 
        end_pos
    )
    viewer_scn.ngeom += 1
#############################################################################################################################
from stable_baselines3.common.logger import CSVOutputFormat
import csv
class AppendCSVOutputFormat(CSVOutputFormat):
    def __init__(self, filename, log_interval=1, separator=",", key_excluded=None):
        self.filename = filename
        self.separator = separator
        self.key_excluded = key_excluded or ()
        self.file = None
        self.log = None
        self.name_to_excluded = {}
        self.log_interval = log_interval
        self._write_counter = -1
        self.header_written = os.path.exists(filename) and os.path.getsize(filename) > 0
        if self.header_written == True:
            with open(filename, "r+") as fileObj:
                lines = fileObj.readlines()
                fileObj.seek(0)
                fileObj.writelines(lines[:-1])
                fileObj.truncate()    
    def write(self, key_values, key_excluded, step=0):
        self.log = key_values
        self.name_to_excluded = key_excluded
        if self.log is None or self.name_to_excluded is None:
            return
        self._write_counter += 1
        if self._write_counter%self.log_interval != 0:
            return
        key_values = {k: v for k, v in self.log.items()
                      if self.name_to_excluded.get(k, None) != (None,)
                      and k not in ("time/iterations", "time/time_elapsed")}
        if not self.header_written:
            with open(self.filename, "w+t") as fileObj:
                fileObj.write(self.separator.join(key_values.keys()) + "\n")
            self.header_written = True
        with open(self.filename, "a") as fileObj:
            fileObj.write(self.separator.join(map(str, key_values.values())) + "\n")
        self.log.clear()
def findSaveFile(policy_model_path, policy_model_name, file_type):
    ppo_files = glob.glob(os.path.join(policy_model_path, policy_model_name+"*"+file_type))
    if len(ppo_files) != 0:
        ppo_iters = [int(ppo_file.split(policy_model_name)[1].split(file_type)[0]) for ppo_file in ppo_files]
        return os.path.join(policy_model_path, policy_model_name+str(max(ppo_iters))+file_type), max(ppo_iters)
    else:
        return None, 0
import torch
import onnx
import onnxruntime as ort
import ast
def exportPPO_ONNX(ppo_model, obs_dim, onnx_save_path, config=None):
    policy_net = ppo_model.policy
    policy_net.to("cpu")
    policy_net.eval()
    dummy_input = torch.randn(1, obs_dim, dtype=torch.float32, device="cpu")
    class OnnxPolicyWrapper(torch.nn.Module):
        def __init__(self, policy):
            super().__init__()
            self.policy = policy
        def forward(self, obs):
            features = self.policy.extract_features(obs)
            latent_pi, _ = self.policy.mlp_extractor(features)
            actions = self.policy.action_net(latent_pi)
            return actions
    onnx_wrapper = OnnxPolicyWrapper(policy_net)
    onnx_wrapper.eval()
    torch.onnx.export(
        onnx_wrapper,
        dummy_input,
        onnx_save_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=['observation'],
        output_names=['action'],
        dynamic_axes={
            'observation': {0: 'batch_size'},
            'action':      {0: 'batch_size'}},
        dynamo=False)
    if config is not None:
        onnx_model = onnx.load(onnx_save_path)
        for key, val in config.items():
            meta = onnx_model.metadata_props.add()
            meta.key = str(key)
            meta.value = str(val)
        onnx.save(onnx_model, onnx_save_path)
def extractONNXconfig(onnx_path):
    print("extractONNXconfig(): loading model ONNX file:", onnx_path)
    ort_session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    env_config = {}
    for key, val in ort_session.get_modelmeta().custom_metadata_map.items():
        try:
            env_config[key] = ast.literal_eval(val)
        except (ValueError, SyntaxError):
            env_config[key] = val
        print('  '+key+':', env_config[key])  
    return env_config
import pickle, json
def exportPKLvecNorm_JSON(vec_norm_pkl_path, json_save_path):
    print("exportPKLvecNorm_JSON(): loading vector normalization PKL file:", vec_norm_pkl_path)
    norm_data_pkl = None
    with open(vec_norm_pkl_path, "rb") as file_obj:
        norm_data_pkl = pickle.load(file_obj)
    norm_data_json = {
        "obs_mean": norm_data_pkl.obs_rms.mean.tolist(),
        "obs_var":  norm_data_pkl.obs_rms.var.tolist(),
        "clip_obs": float(getattr(norm_data_pkl, "clip_obs", 10.0)),
        "epsilon":  1e-8}
    with open(json_save_path, "w") as file_obj:
        json.dump(norm_data_json, file_obj, indent=4)
    print("exportPKLvecNorm_JSON(): exporting vector normalization to JSON:", json_save_path)
#############################################################################################################################

def main(): pass
if __name__ == '__main__': main()
 


