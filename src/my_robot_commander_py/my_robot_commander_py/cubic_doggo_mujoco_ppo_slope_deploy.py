from ament_index_python.packages import get_package_share_directory
import os, re, time, math, copy
import threading
import tempfile, pickle, json
import numpy as np

import xacro
import mujoco, mujoco.viewer
import pygame
import pinocchio
import onnxruntime as ort
import ast

##################################################################################################################################
from ._GlobalFuncs import *
def normalize_obs(raw_obs_, obs_mean_, obs_var_, clip_obs_):
    norm_obs = (raw_obs_ - obs_mean_)/np.sqrt(obs_var_+1e-8)
    return np.clip(norm_obs, -clip_obs_, clip_obs_).astype(np.float32)
DOMAIN_RANDOMIZATION = {"joint_pos":      np.pi/180,
                        "joint_vel":      np.pi/30,
                        "imu_gyro":       np.pi/90,
                        "imu_roll_pitch": np.pi/180}
##################################################################################################################################
def main():
    leg_prefixes = ['FL', 'FR', 'BL', 'BR']
    joint_names = []
    for leg_prefix in leg_prefixes:
        joint_names.append('servo1_servo1_padding_'+leg_prefix)
        joint_names.append('servo2_servo2_padding_'+leg_prefix)
        joint_names.append('servo3_calfFeet_'      +leg_prefix)
    pkg_share_path = get_package_share_directory('my_robot_description')
    xacro_path     = os.path.join(pkg_share_path, 'urdf', 'cubic_doggo.urdf.xacro')
    mjcf_path      = os.path.join(pkg_share_path, 'urdf', 'cubic_doggo.mujoco.ppo_slope_var_problematic.xml')
    usdf_file      =                                      'cubic_doggo.mujoco.urdf'
    np_random = np.random.default_rng()

#    model_names = ['policy11_force_privilegedReward',
#                   'policy20_slopeFixed',
#                   'policy21_slopeVaried_100M',
#                   'policy21_slopeVaried_160M']
#    reinforcement_path = get_package_share_directory('my_robot_commander_py')
#    reinforcement_path = reinforcement_path.split('/install')[0] + '_policy/'
    model_names = ['cubic_doggo_261227_slope_var3_100: initial model',
                   'cubic_doggo_261226_slope_var2_100: /w damping on slope',
                   'cubic_doggo_261225_slope_var1_150: /w slope range schedule before joint domain randomization',
                   'cubic_doggo_261224_slope_var0_160: /w increased entropy coeficient on slope range']
    reinforcement_path = "/home/cubicdoggo/Documents/CubicDoggo_06Z/ppo_tensorboards/"

    joint_number = None
    model_policies = []
    for model_name in model_names:
        model_name0 = model_name.split(":")[0]
        model_name1 = copy.deepcopy(model_name)
        if ":" in model_name: model_name1 = model_name.split(":")[1]
        onnx_path = os.path.join(reinforcement_path, model_name0+'_model.onnx')
        if os.path.exists(onnx_path) == False:
            onnx_path = os.path.join(reinforcement_path, model_name0+'.onnx')
        norm_path = os.path.join(reinforcement_path, model_name0+'_vecNorm.pkl')
        if os.path.exists(norm_path) == False:
            norm_path = os.path.join(reinforcement_path, model_name0+'_vec_norm.pkl')
        json_path = norm_path.replace('.pkl', '.json')

        print("cubic_doggo_mujoco_ppo_stand_deploy(): loading model ONNX file:", onnx_path)
        ort_session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        ort_input_name  = ort_session.get_inputs()[0].name
        ort_output_name = ort_session.get_outputs()[0].name
        ort_meta_map = ort_session.get_modelmeta().custom_metadata_map
        env_config = {}
        for key, val in ort_meta_map.items():
            try:
                env_config[key] = ast.literal_eval(val)
            except (ValueError, SyntaxError):
                env_config[key] = val
            print('  '+key+':', env_config[key])
        if joint_number == None:
            joint_number = env_config["joint_number"]
        elif joint_number != env_config["joint_number"]:
            raise AssertionError('cubic_doggo_mujoco_ppo_stand_deploy(): joint_number inconsistency between models ') 

        print("cubic_doggo_mujoco_ppo_stand_deploy(): loading model vecNorm file:", onnx_path)
        obs_mean, obs_var, clip_obs = None, None, None
        try:
            norm_data_pkl = None
            with open(norm_path, 'rb') as file_obj:
                norm_data_pkl = pickle.load(file_obj) 
            obs_mean = norm_data_pkl.obs_rms.mean
            obs_var  = norm_data_pkl.obs_rms.var
            clip_obs = getattr(norm_data_pkl, 'clip_obs', 10.0)
            exportPKLvecNorm_JSON(norm_path, json_path)
        except Exception as e:
            print("cubic_doggo_mujoco_ppo_stand_deploy(): loading vecNorm.pkl failed:", e)
            print("cubic_doggo_mujoco_ppo_stand_deploy(): switching to vecNorm.json instead")
            norm_data_json = None
            with open(json_path, 'r') as file_obj:
                norm_data_json = json.load(file_obj)
            obs_mean = np.asarray(norm_data_json['obs_mean'], dtype=np.float32)
            obs_var  = np.asarray(norm_data_json['obs_var'], dtype=np.float32)
            clip_obs = float(norm_data_json.get('clip_obs', 10.0))

        model_policies.append({'name': model_name1,
                               'session': ort_session,
                               'input':   ort_input_name,
                               'output':  ort_output_name,
                               'action_scale':        env_config["action_scale"],
                               'action_range':        env_config["action_range"],
                               'action_delta_range':  env_config["action_delta_range"],
                               'action_filter_alpha': env_config["action_filter_alpha"],
                               'stepN_per_action':    env_config["stepN_per_action"],
                               'obs_mean': obs_mean,
                               'obs_var':  obs_var,
                               'clip_obs': clip_obs})
    ################
    xacro_raw = xacro.process_file(xacro_path)
    urdf_raw  = xacro_raw.toxml()
    urdf_content = urdf_raw.replace('package://my_robot_description', pkg_share_path)
    urdf_content = urdf_content.replace('</robot>', '<mujoco><compiler discardvisual="false"/></mujoco></robot>')

    mujoco_model, mujoco_data = None, None
    urdf_mujoco = mujoco.MjModel.from_xml_string(urdf_content)
    with tempfile.NamedTemporaryFile(mode='w+', suffix='.xml') as tempfileObj:
        mujoco.mj_saveLastXML(tempfileObj.name, urdf_mujoco)
        tempfileObj.seek(0)
        urdf_mujoco = tempfileObj.read()
    robot_assets = re.search(r'<asset>(.*?)</asset>',         urdf_mujoco, re.DOTALL).group(1)
    robot_bodies = re.search(r'<worldbody>(.*?)</worldbody>', urdf_mujoco, re.DOTALL).group(1)
    with open(mjcf_path, 'r') as file_obj:
        mjcf_mujoco = file_obj.read()
    mjcf_mujoco = mjcf_mujoco.replace('$MY_ROBOT_DESCRIPTION_PATH', pkg_share_path)
    mjcf_mujoco = mjcf_mujoco.replace('</asset>', robot_assets + '\n    </asset>')
    mjcf_mujoco = re.sub(r'<include\s+file=["\']' + re.escape(usdf_file) + r'["\']\s*/>', robot_bodies, mjcf_mujoco)
    mjcf_mujoco = mjcf_mujoco.replace('name="calfSphere_FL"', 'name="calfSphere_FL" class="foot_friction"')
    mjcf_mujoco = mjcf_mujoco.replace('name="calfSphere_FR"', 'name="calfSphere_FR" class="foot_friction"')
    mjcf_mujoco = mjcf_mujoco.replace('name="calfSphere_BL"', 'name="calfSphere_BL" class="foot_friction"')
    mjcf_mujoco = mjcf_mujoco.replace('name="calfSphere_BR"', 'name="calfSphere_BR" class="foot_friction"')
    mujoco_model = mujoco.MjModel.from_xml_string(mjcf_mujoco)
    mujoco_data  = mujoco.MjData(mujoco_model)
    if mujoco_model.nkey > 0:
        mujoco.mj_resetDataKeyframe(mujoco_model, mujoco_data, 0)

    pinocchio_model, pinocchio_data = None, None
    urdf_pinocchio = re.sub(r'<joint name="world_base_link".*?</joint>', '', urdf_content, flags=re.DOTALL)
    urdf_pinocchio = urdf_pinocchio.replace('<link name="world"/>', '')
    with tempfile.NamedTemporaryFile(mode='w+', suffix='.urdf') as tempfileObj:
        tempfileObj.write(urdf_pinocchio)
        tempfileObj.flush()
        pinocchio_model = pinocchio.buildModelFromUrdf(tempfileObj.name, pinocchio.JointModelFreeFlyer())
        pinocchio_data  = pinocchio_model.createData()

    ################
    pinocchio_leg_ids = [pinocchio_model.getFrameId('calfSphere_' + leg_prefix) for leg_prefix in leg_prefixes]
    pinocchio_base_id = pinocchio_model.getFrameId('base_link')
    pinocchio_joint_pos = pinocchio.neutral(pinocchio_model)
    pinocchio_joint_vel = np.zeros(pinocchio_model.nv)
    pinocchio_joint_mappings = []
    for joint_name in joint_names:
        mujoco_joint_id    = mujoco.mj_name2id(mujoco_model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        pinocchio_joint_id = pinocchio_model.getJointId(joint_name)
        if mujoco_joint_id != -1 and pinocchio_joint_id < len(pinocchio_model.joints):
            mujoco_joint_q_idx = mujoco_model.jnt_qposadr[mujoco_joint_id]
            mujoco_joint_v_idx = mujoco_model.jnt_dofadr[mujoco_joint_id]
            pinocchio_joint_q_idx = pinocchio_model.joints[pinocchio_joint_id].idx_q
            pinocchio_joint_v_idx = pinocchio_model.joints[pinocchio_joint_id].idx_v
            pinocchio_joint_mappings.append((mujoco_joint_q_idx, mujoco_joint_v_idx, pinocchio_joint_q_idx,pinocchio_joint_v_idx))
    ################
    robot_yaw_step_rad   = math.radians(5.0)
    slope_angle_step_rad = math.radians(0.5)

    initial_quat = mujoco_data.qpos[3:7].copy()
    robot_yaw    = get_robot_yaw(mujoco_data)
    mujoco_slope_id      = mujoco.mj_name2id(mujoco_model, mujoco.mjtObj.mjOBJ_GEOM, 'slope')
    mujoco_slope_ref_pos = mujoco_model.geom_pos[mujoco_slope_id, :].copy()
    slope_angle          = 0.0

    ################
    setup_ctrl = SetupController(policy_number=len(model_policies),
                                 robot_yaw_step_rad=robot_yaw_step_rad, slope_angle_step_rad=slope_angle_step_rad)
    setup_ctrl.set_robot_yaw(robot_yaw)
    setup_ctrl.set_slope_angle(slope_angle)

    ##############################################################################################################################
    text_update_time   = 0.1                            # s
    action_delay_time  = 1.0                            # s
    delta_t = mujoco_model.opt.timestep
    ##############################################################################################################################

    initial_ctrl = copy.deepcopy(mujoco_data.ctrl)
    policy_index, model_name = None, None
    dom_rand_scale = 0.0
    last_action = np.zeros(joint_number, dtype=np.float32)
    last_mujoco_time = 0.0
    last_text_update = 0.0
    is_standing = False
    ray_geomid    = np.zeros(1, dtype=np.int32)
    ray_direction = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    with mujoco.viewer.launch_passive(mujoco_model, mujoco_data) as viewer:
        viewer.opt.geomgroup[0] = 0
        while viewer.is_running():
            step_start = time.time()
            if policy_index != setup_ctrl.get_policy_index():
                policy_index = setup_ctrl.get_policy_index()
                last_action = np.zeros(joint_number, dtype=np.float32)
            model_name = model_policies[policy_index]['name']
            dom_rand_scale = setup_ctrl.get_dom_rand_scale()
            ###########################################
            if (last_mujoco_time == 0.0) or (mujoco_data.time < last_mujoco_time):
                setup_ctrl.set_robot_yaw(robot_yaw)
                mujoco_set_robot_yaw(mujoco_data, initial_quat, robot_yaw)
                setup_ctrl.set_slope_angle(slope_angle)
                mujoco_set_slope_angle(mujoco_model, mujoco_slope_id, mujoco_slope_ref_pos, slope_angle)
                mujoco.mj_forward(mujoco_model, mujoco_data)
            elif abs(robot_yaw - setup_ctrl.get_robot_yaw()) > 0.1*robot_yaw_step_rad:
                robot_yaw = setup_ctrl.get_robot_yaw()
                mujoco_set_robot_yaw(mujoco_data, initial_quat, robot_yaw)
                mujoco.mj_forward(mujoco_model, mujoco_data)
            elif abs(slope_angle - setup_ctrl.get_slope_angle()) > 0.1*slope_angle_step_rad:
                slope_angle = setup_ctrl.get_slope_angle()
                mujoco_set_slope_angle(mujoco_model, mujoco_slope_id, mujoco_slope_ref_pos, slope_angle)
                mujoco.mj_forward(mujoco_model, mujoco_data)
            last_mujoco_time = copy.deepcopy(mujoco_data.time)
            ###########################################
            joint_pos = mujoco_data.qpos[-joint_number:].copy()
            joint_vel = mujoco_data.qvel[-joint_number:].copy()
            imu_gyro  = mujoco_data.sensor('gyro').data.copy()
            imu_roll_rad, imu_pitch_rad, imu_yaw_rad = quat2euler(*mujoco_data.sensor('quat').data)
            roll_deg, pitch_deg, yaw_deg = math.degrees(imu_roll_rad), math.degrees(imu_pitch_rad), math.degrees(imu_yaw_rad)

            feet_pos = []
            for m_q, m_v, p_q, p_v in pinocchio_joint_mappings:
                pinocchio_joint_pos[p_q] = mujoco_data.qpos[m_q]
                pinocchio_joint_vel[p_v] = mujoco_data.qvel[m_v]
            pinocchio.forwardKinematics(pinocchio_model, pinocchio_data, pinocchio_joint_pos, pinocchio_joint_vel)
            pinocchio.updateFramePlacements(pinocchio_model, pinocchio_data)
            pinocchio_base_frame = pinocchio_data.oMf[pinocchio_base_id]
            for leg_id in pinocchio_leg_ids:
                feet_pos.append(pinocchio_base_frame.actInv(pinocchio_data.oMf[leg_id]).translation)
            kinematic_height = np.average([f[2] for f in feet_pos])

            mujoco_base_id   = mujoco_model.body('robot_root').id
            mujoco_base_curr = mujoco_data.xpos[mujoco_base_id] 
            rayCast_distance = mujoco.mj_ray(m=mujoco_model, d=mujoco_data, pnt=mujoco_base_curr, vec=ray_direction,
                                             geomgroup=None, flg_static=1, bodyexclude=mujoco_base_id, geomid=ray_geomid)
            privileged_height = rayCast_distance if rayCast_distance >= 0 else mujoco_base_curr[2]
            ###########################################
            raw_obs = None
            joint_pos_ = joint_pos + np_random.normal(0.0, DOMAIN_RANDOMIZATION["joint_pos"]*dom_rand_scale,size=len(joint_pos))
            joint_vel_ = joint_vel + np_random.normal(0.0, DOMAIN_RANDOMIZATION["joint_vel"]*dom_rand_scale,size=len(joint_vel))
            imu_gyro_  = imu_gyro  + np_random.normal(0.0, DOMAIN_RANDOMIZATION["imu_gyro"]*dom_rand_scale, size=len(imu_gyro))
            imu_roll_rad_  = imu_roll_rad  + np_random.normal(0.0, DOMAIN_RANDOMIZATION["imu_roll_pitch"]*dom_rand_scale)
            imu_pitch_rad_ = imu_pitch_rad + np_random.normal(0.0, DOMAIN_RANDOMIZATION["imu_roll_pitch"]*dom_rand_scale)
            imu_yaw_rad_   = imu_yaw_rad   + np_random.normal(0.0, DOMAIN_RANDOMIZATION["imu_roll_pitch"]*dom_rand_scale)
            raw_obs = np.concatenate([joint_pos_, joint_vel_, imu_gyro_, [imu_roll_rad_, imu_pitch_rad_]]).astype(np.float32)
            if mujoco_data.time > action_delay_time:
                norm_obs = normalize_obs(raw_obs, model_policies[policy_index]['obs_mean'],
                                                  model_policies[policy_index]['obs_var'],
                                                  model_policies[policy_index]['clip_obs'])
                onnx_outputs = model_policies[policy_index]['session'].run(
                    [model_policies[policy_index]['output']], 
                    {model_policies[policy_index]['input']: norm_obs.reshape(1, -1)})
                action_scale        = model_policies[policy_index]['action_scale']
                action_range        = model_policies[policy_index]['action_range']
                action_delta_range  = model_policies[policy_index]['action_delta_range']
                action_filter_alpha = model_policies[policy_index]['action_filter_alpha']
                action = np.clip(onnx_outputs[0][0], *action_range)
                action_delta = np.clip(action - last_action, *action_delta_range)
                action = last_action + action_delta
                filtered_action = action_filter_alpha*action + (1.0 - action_filter_alpha)*last_action
                target_ctrl = initial_ctrl + filtered_action*action_scale
                mujoco_data.ctrl[:] = target_ctrl
                last_action = action.copy()
            ###########################################
            stepN_per_action = model_policies[policy_index]['stepN_per_action']
            for _ in range(stepN_per_action):
                mujoco.mj_step(mujoco_model, mujoco_data)
          
            if (mujoco_data.time - last_text_update) > text_update_time:
                slope_angle_deg = math.degrees(slope_angle)
                telemetry_str  = f"Roll:{roll_deg:5.1f}deg | Pitch:{pitch_deg:5.1f}deg | Yaw:{yaw_deg:5.1f}deg\n"
                telemetry_str += f"Privileged Height:{privileged_height:9.5f}m | Kinematic Height:{kinematic_height:9.5f}m\n"
                telemetry_str += f"Slope Angle:{slope_angle_deg:5.1f}deg | Dom Rand Scale:{dom_rand_scale:5.1f}\n"
                telemetry_str += f"Model {policy_index}: {model_name}"
                viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPRIGHT, 
                                  "TELEMETRY", telemetry_str))
                last_text_update = copy.deepcopy(mujoco_data.time)
                print(telemetry_str.replace('\n', ' | '), end='\r')
            elif (last_text_update - mujoco_data.time) > text_update_time:
                last_text_update = copy.deepcopy(mujoco_data.time)

            viewer.sync()
            time_until_next_step = delta_t*stepN_per_action - (time.time() - step_start) 
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)
##################################################################################################################################
class SetupController:
    def __init__(self, policy_number=1, robot_yaw_step_rad=math.radians(5.0), slope_angle_step_rad=math.radians(1.0)):
        self.policy_index  = 0
        self.policy_number = policy_number
        self.robot_yaw        = 0.0
        self.robot_yaw_step   = robot_yaw_step_rad
        self.slope_angle      = 0.0
        self.slope_angle_step = slope_angle_step_rad
        self.dom_rand_scale = 0.0
        self.dom_rand_step  = 0.1
        self._running = True
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
    def _run(self):
        os.environ['SDL_VIDEO_WINDOW_POS'] = '1800, 600'
        pygame.init()
        pygame.display.set_caption("Keyboard Control")
        pygame_screen = pygame.display.set_mode((350, 140))
        pygame_font   = pygame.font.Font(None, 24)
        pygame_clock  = pygame.time.Clock()
        while self._running:
            for pygame_event in pygame.event.get():
                if pygame_event.type == pygame.QUIT:
                    self._running = False
                elif pygame_event.type == pygame.KEYDOWN:
                    with self._lock:
                        if pygame_event.key == pygame.K_RIGHT:
                            self.robot_yaw -= self.robot_yaw_step
                        elif pygame_event.key == pygame.K_LEFT:
                            self.robot_yaw += self.robot_yaw_step
                        elif pygame_event.key == pygame.K_UP:
                            self.slope_angle -= self.slope_angle_step
                        elif pygame_event.key == pygame.K_DOWN:
                            self.slope_angle += self.slope_angle_step
                        elif pygame_event.key == pygame.K_t:
                            self.policy_index = (self.policy_index + 1) % self.policy_number
                        elif pygame_event.key == pygame.K_r:
                            self.dom_rand_scale = min(self.dom_rand_scale + self.dom_rand_step, 5.0)
                        elif pygame_event.key == pygame.K_f:
                            self.dom_rand_scale = max(0.0, self.dom_rand_scale - self.dom_rand_step)
            pygame_display1 = pygame_font.render("left/right: change robot direction",     True, (255, 255, 255))
            pygame_display2 = pygame_font.render("up/down: change slope",                  True, (255, 255, 255))
            pygame_display3 = pygame_font.render("t: switch policy",                       True, (255, 255, 255))
            pygame_display4 = pygame_font.render("r/f: change domain randomization scale", True, (255, 255, 255))
            pygame_screen.fill((0, 0, 0))
            pygame_screen.blit(pygame_display1, (5, 5))
            pygame_screen.blit(pygame_display2, (5, 25))
            pygame_screen.blit(pygame_display3, (5, 45))
            pygame_screen.blit(pygame_display4, (5, 65))
            pygame.display.flip()
            pygame_clock.tick(60)
        pygame.quit()
    def get_robot_yaw(self):
        with self._lock:
            return self.robot_yaw
    def set_robot_yaw(self, robot_yaw):
        with self._lock:
            self.robot_yaw = robot_yaw
    def get_slope_angle(self):
        with self._lock:
            return self.slope_angle
    def set_slope_angle(self, slope_angle):
        with self._lock:
            self.slope_angle = slope_angle
    def get_policy_index(self):
        with self._lock:
            return self.policy_index
    def get_dom_rand_scale(self):
        with self._lock:
            return self.dom_rand_scale
    def stop(self):
        self._running = False
        self._thread.join()
def get_robot_yaw(mujoco_data):
    robot_quat = mujoco_data.qpos[3:7].copy()
    return math.atan2(2*(robot_quat[0]*robot_quat[3] + robot_quat[1]*robot_quat[2]), 
                      1 - 2*(pow(robot_quat[2], 2) + pow(robot_quat[3], 2)))
def mujoco_set_robot_yaw(mujoco_data, initial_quat, robot_yaw):
    w1, x1, y1, z1 = np.array([math.cos(robot_yaw/2), 0.0, 0.0, math.sin(robot_yaw/2)])
    w2, x2, y2, z2 = initial_quat.copy()
    mujoco_data.qpos[3:7] = [w1*w2 - x1*x2 - y1*y2 - z1*z2,
                             w1*x2 + x1*w2 + y1*z2 - z1*y2,
                             w1*y2 - x1*z2 + y1*w2 + z1*x2,
                             w1*z2 + x1*y2 - y1*x2 + z1*w2]
def mujoco_set_slope_angle(mujoco_model, mujoco_slope_id, mujoco_slope_ref_pos, slope_angle):
    if mujoco_model.geom_type[mujoco_slope_id] != mujoco.mjtGeom.mjGEOM_SPHERE:
        return
    sphere_radius = mujoco_model.geom_size[mujoco_slope_id, 0]
    slope_x_shift = sphere_radius*np.sin(slope_angle)
    slope_z_shift = sphere_radius*(1.0 - np.cos(slope_angle))
    mujoco_model.geom_pos[mujoco_slope_id, 0] = mujoco_slope_ref_pos[0] + slope_x_shift
    mujoco_model.geom_pos[mujoco_slope_id, 2] = mujoco_slope_ref_pos[2] + slope_z_shift
##################################################################################################################################
if __name__ == '__main__': main()





