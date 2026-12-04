"""Gymnasium API with synchronized visual observations and sparse success."""
import itertools
import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco
from .config import JOINT_NAMES, load_config
from .scene import build_scene

class SO101PickPlaceEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 20}

    def __init__(self, config_path=None, overrides=None, render_mode=None):
        super().__init__()
        self.cfg = load_config(config_path, overrides)
        if render_mode not in (None, "rgb_array", "human"):
            raise ValueError(f"Unsupported render_mode: {render_mode}")
        self.render_mode = render_mode
        self.metadata = dict(self.metadata, render_fps=self.cfg["physics"]["control_hz"])
        self.model = mujoco.MjModel.from_xml_string(build_scene(self.cfg))
        self.data = mujoco.MjData(self.model)
        self.joint_ids = np.array([self.model.joint(n).id for n in JOINT_NAMES])
        self.qpos_indices = self.model.jnt_qposadr[self.joint_ids].copy()
        self.dof_indices = self.model.jnt_dofadr[self.joint_ids].copy()
        self.actuator_ids = np.array([self.model.actuator(n).id for n in JOINT_NAMES])
        self.joint_ranges = self.model.jnt_range[self.joint_ids].copy()
        self.control_ranges = self.model.actuator_ctrlrange[self.actuator_ids].copy()
        lower = np.maximum(self.joint_ranges[:,0], self.control_ranges[:,0])
        upper = np.minimum(self.joint_ranges[:,1], self.control_ranges[:,1])
        self.action_space = spaces.Box(lower.astype(np.float32), upper.astype(np.float32))
        h,w = self.cfg["image"]["height"],self.cfg["image"]["width"]
        self.observation_space = spaces.Dict({
            "top_rgb": spaces.Box(0,255,(h,w,3),np.uint8),
            "wrist_rgb": spaces.Box(0,255,(h,w,3),np.uint8),
            # Contact dynamics allow small excursions beyond hard joint limits.
            "robot_state": spaces.Box(-np.inf,np.inf,(6,),np.float32)})
        self.frame_skip = round(1 / self.cfg["physics"]["control_hz"] / self.model.opt.timestep)
        self.control_dt = self.frame_skip * self.model.opt.timestep
        self.cube_body_id = self.model.body("cube").id
        cube_joint = self.model.joint("cube_free").id
        self.cube_qpos = int(self.model.jnt_qposadr[cube_joint])
        self.cube_dof = int(self.model.jnt_dofadr[cube_joint])
        self.cube_geom_id = self.model.geom("cube_geom").id
        self.table_geom_id = self.model.geom("table").id
        self.gripper_geom_ids = {
            i for i in range(self.model.ngeom)
            if self.model.geom(i).name.startswith(("fixed_jaw_", "moving_jaw_"))
            or self.model.geom_bodyid[i] == self.model.body("moving_jaw_so101_v1").id}
        self.robot_geom_ids = set(range(self.model.ngeom)) - {
            self.cube_geom_id, self.table_geom_id, self.model.geom("target_zone").id}
        self._renderer = None
        self._viewer = None
        self._steps = 0
        self._stable_steps = 0
        self._needs_reset = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qpos_indices] = self.cfg["robot"]["home"]
        self.data.ctrl[self.actuator_ids] = self.cfg["robot"]["home"]
        bounds = np.array([self.cfg["scene"]["spawn_x"], self.cfg["scene"]["spawn_y"]])
        xy = np.asarray(options.get("cube_xy", self.np_random.uniform(bounds[:,0],bounds[:,1])),dtype=float)
        if xy.shape != (2,) or np.any(xy < bounds[:,0]) or np.any(xy > bounds[:,1]):
            raise ValueError("cube_xy must lie inside the validated spawn rectangle")
        yaw = float(options.get("cube_yaw", self.np_random.uniform(-np.pi,np.pi)))
        z = self.cfg["scene"]["table_top"] + self.cfg["scene"]["cube_size"]/2 + 0.0005
        self.data.qpos[self.cube_qpos:self.cube_qpos+7] = [*xy,z,math.cos(yaw/2),0,0,math.sin(yaw/2)]
        mujoco.mj_forward(self.model,self.data)
        mujoco.mj_step(self.model,self.data,nstep=self.cfg["episode"]["settle_steps"])
        # The episode starts after settling, with every sensor observing t=0.
        self.data.time = 0.0
        self._steps = self._stable_steps = 0
        self._needs_reset = False
        obs = self._observation()
        return obs, self._info(self._success_metrics(), False)

    def step(self, action):
        if self._needs_reset:
            raise gym.error.ResetNeeded("Call reset() before stepping a new episode")
        raw = np.asarray(action,dtype=np.float64)
        if raw.shape != (6,) or not np.isfinite(raw).all():
            raise ValueError("action must contain six finite absolute joint angles in radians")
        clipped = np.clip(raw,self.action_space.low,self.action_space.high)
        self.data.ctrl[self.actuator_ids] = clipped
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model,self.data)
            mujoco.mj_forward(self.model,self.data)
            metrics = self._success_metrics()
            valid = all(metrics[k] for k in ("in_target","released","stable","supported"))
            self._stable_steps = self._stable_steps+1 if valid else 0
        self._steps += 1
        success = self._stable_steps*self.model.opt.timestep + 1e-10 >= self.cfg["reward"]["stable_seconds"]
        terminated = bool(success)
        truncated = bool(self._steps >= self.cfg["episode"]["max_steps"] and not terminated)
        self._needs_reset = terminated or truncated
        obs = self._observation()
        info = self._info(metrics, bool(np.any(clipped != raw)))
        info["is_success"] = bool(success)
        return obs, float(success), terminated, truncated, info

    def _contacts(self):
        pairs = []
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if self.cube_geom_id in (c.geom1,c.geom2) and c.dist <= 0:
                pairs.append(int(c.geom2 if c.geom1 == self.cube_geom_id else c.geom1))
        return pairs

    def _success_metrics(self):
        pos = self.data.xpos[self.cube_body_id]
        rotation = self.data.xmat[self.cube_body_id].reshape(3,3)
        half = self.cfg["scene"]["cube_size"]/2
        local = np.array(list(itertools.product([-half,half],repeat=3)))
        corners = local @ rotation.T + pos
        radial = np.linalg.norm(corners[:,:2] - self.cfg["scene"]["target_xy"],axis=1)
        contacts = self._contacts()
        cube_velocity = self.data.qvel[self.cube_dof:self.cube_dof+6]
        linear = float(np.linalg.norm(cube_velocity[:3]))
        angular = float(np.linalg.norm(cube_velocity[3:]))
        robot_contact = any(g in self.robot_geom_ids for g in contacts)
        released = (self.data.qpos[self.qpos_indices[-1]] >= self.cfg["robot"]["release_threshold"]
                    and not robot_contact)
        supported = (self.table_geom_id in contacts and
            abs(corners[:,2].min()-self.cfg["scene"]["table_top"]) <= self.cfg["reward"]["support_tolerance"])
        return {"in_target":bool(np.all(radial <= self.cfg["scene"]["target_radius"])),
                "released":bool(released),"supported":bool(supported),
                "stable":bool(linear <= self.cfg["reward"]["linear_speed"] and
                              angular <= self.cfg["reward"]["angular_speed"]),
                "cube_linear_speed":linear,"cube_angular_speed":angular,
                "robot_cube_contact":bool(robot_contact)}

    def _info(self, metrics, clipped):
        timestamp = float(self.data.time)
        return dict(metrics, is_success=False, sim_time=timestamp, step_count=self._steps,
                    stable_duration=self._stable_steps*self.model.opt.timestep,
                    observation_timestamps={"top_rgb":timestamp,"wrist_rgb":timestamp,"robot_state":timestamp},
                    action_clipped=clipped)

    def _observation(self):
        mujoco.mj_forward(self.model,self.data)
        top = self._image("top_cam")
        wrist = self._image("wrist_cam")
        if self.render_mode == "human":
            self.render()
        return {"top_rgb":top,"wrist_rgb":wrist,
                "robot_state":self.data.qpos[self.qpos_indices].astype(np.float32).copy()}

    def _image(self, camera):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model,height=self.cfg["image"]["height"],
                                            width=self.cfg["image"]["width"])
        self._renderer.update_scene(self.data,camera=camera)
        return self._renderer.render().copy()

    def render(self):
        if self.render_mode == "human":
            if self._viewer is None:
                import mujoco.viewer
                self._viewer = mujoco.viewer.launch_passive(self.model,self.data)
            self._viewer.sync()
            return None
        return self._image("top_cam")

    def diagnostics(self):
        """Privileged state for environment diagnostics / future experts only."""
        return {"cube_pose":self.data.qpos[self.cube_qpos:self.cube_qpos+7].copy(),
                "cube_velocity":self.data.qvel[self.cube_dof:self.cube_dof+6].copy(),
                "gripper_pose":self.data.site("gripperframe").xpos.copy(),
                "joint_ranges":self.joint_ranges.copy(),
                "actuator_control_ranges":self.control_ranges.copy(),
                "n_contacts":int(self.data.ncon)}

    def close(self):
        if self._viewer is not None:
            self._viewer.close(); self._viewer = None
        if self._renderer is not None:
            self._renderer.close(); self._renderer = None
