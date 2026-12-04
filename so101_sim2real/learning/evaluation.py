"""Physical task verification without expert state-machine labels."""
import itertools
import numpy as np
import mujoco
from so101_sim2real.env import SO101PickPlaceEnv

class PhysicalTaskMonitor:
    def __init__(self, env, config):
        self.env, self.cfg = env, config
        self.fixed_body = env.model.body("gripper").id
        self.moving_body = env.model.body("moving_jaw_so101_v1").id
        half = env.cfg["scene"]["cube_size"] / 2
        self.corners = np.array(list(itertools.product([-half, half], repeat=3)))
        self.grasped = self.lifted = self.placed = self.released = self.dropped = False
        self.numeric_failure = False
        self.grasp_streak = self.lift_streak = self.lost_streak = self.stable_duration = 0.
        self.loss_release_eligible = False
        self.bilateral = self.table_contact = False
        self.clearance = self.max_clearance = self.max_robot_penetration = self.max_cube_table_penetration = 0.
        self.first_grasp_time = self.first_lift_time = None
        self.samples = 0
        self.last_sample_time = float(env.data.time)
    def observe(self, metrics):
        env, data = self.env, self.env.data
        dt = float(data.time) - self.last_sample_time
        if dt <= 0:
            return
        self.last_sample_time = float(data.time)
        self.samples += 1
        self.numeric_failure |= (not all(np.isfinite(x).all() for x in (data.qpos, data.qvel, data.qacc))
                                 or bool(np.any(data.warning.number)))
        corners = self.corners @ data.xmat[env.cube_body_id].reshape(3,3).T + data.xpos[env.cube_body_id]
        self.clearance = float(corners[:,2].min() - env.cfg["scene"]["table_top"])
        self.max_clearance = max(self.max_clearance, self.clearance)
        self.max_cube_table_penetration = max(self.max_cube_table_penetration, -self.clearance)
        fixed_force = moving_force = 0.
        table = False
        for index in range(data.ncon):
            contact = data.contact[index]
            if contact.dist > 0:
                continue
            if env.cube_geom_id in (contact.geom1, contact.geom2):
                other = int(contact.geom2 if contact.geom1 == env.cube_geom_id else contact.geom1)
                table |= other == env.table_geom_id
                body = env.model.geom_bodyid[other]
                if body in (self.fixed_body, self.moving_body):
                    force = np.zeros(6)
                    mujoco.mj_contactForce(env.model, data, index, force)
                    if body == self.fixed_body:
                        fixed_force += max(0., float(force[0]))
                    else:
                        moving_force += max(0., float(force[0]))
            elif contact.geom1 in env.robot_geom_ids or contact.geom2 in env.robot_geom_ids:
                self.max_robot_penetration = max(self.max_robot_penetration, float(-contact.dist))
        self.bilateral = fixed_force >= self.cfg["grasp_contact_force_N"] and moving_force >= self.cfg["grasp_contact_force_N"]
        self.table_contact = table
        self.grasp_streak = self.grasp_streak + dt if self.bilateral else 0.
        if self.grasp_streak + 1e-9 >= self.cfg["grasp_hold_s"]:
            self.grasped = True
            if self.first_grasp_time is None:
                self.first_grasp_time = float(data.time)
        held_high = self.bilateral and not table and self.clearance >= self.cfg["lift_clearance_m"]
        self.lift_streak = self.lift_streak + dt if held_high else 0.
        if self.lift_streak + 1e-9 >= self.cfg["lift_hold_s"]:
            self.lifted = True
            if self.first_lift_time is None:
                self.first_lift_time = float(data.time)
        if self.lifted and metrics["in_target"] and metrics["supported"]:
            self.placed = True
        if self.lifted:
            if self.bilateral:
                self.lost_streak = 0.
            else:
                if self.lost_streak == 0.:
                    opening = data.ctrl[env.actuator_ids[-1]] >= env.cfg["robot"]["release_threshold"]
                    near_target = (metrics["in_target"] and
                                   self.clearance <= env.cfg["reward"]["support_tolerance"])
                    self.loss_release_eligible = self.placed or (near_target and opening)
                self.lost_streak += dt
                if not self.loss_release_eligible and self.lost_streak > self.cfg["drop_grace_s"]:
                    self.dropped = True
        stable_place = (self.lifted and metrics["in_target"] and metrics["supported"]
                        and metrics["released"] and metrics["stable"])
        self.stable_duration = self.stable_duration + dt if stable_place else 0.
        self.released |= bool(stable_place)
    def summary(self, environment_success=False):
        collision = (self.max_robot_penetration > self.cfg["severe_penetration_m"] or
                     self.max_cube_table_penetration > self.cfg["severe_penetration_m"])
        strict = (environment_success and self.grasped and self.lifted and self.placed
                  and self.released and not self.dropped and not self.numeric_failure
                  and not collision and self.stable_duration + 1e-9 >= self.env.cfg["reward"]["stable_seconds"])
        return {"strict_success": bool(strict), "environment_success": bool(environment_success),
                "grasped": bool(self.grasped), "lifted": bool(self.lifted),
                "placed_after_lift": bool(self.placed), "released_after_lift": bool(self.released),
                "dropped": bool(self.dropped), "numeric_failure": bool(self.numeric_failure),
                "severe_collision": bool(collision), "stable_duration_s": self.stable_duration,
                "max_cube_bottom_clearance_m": self.max_clearance,
                "max_robot_penetration_m": self.max_robot_penetration,
                "max_cube_table_penetration_m": self.max_cube_table_penetration,
                "first_grasp_time_s": self.first_grasp_time, "first_lift_time_s": self.first_lift_time,
                "physics_samples": self.samples}

class PolicyEvaluationEnv(SO101PickPlaceEnv):
    physical_monitor = None
    def _success_metrics(self):
        metrics = super()._success_metrics()
        if self.physical_monitor is not None:
            self.physical_monitor.observe(metrics)
        return metrics
    def reset(self, *, seed=None, options=None):
        self.physical_monitor = None
        return super().reset(seed=seed, options=options)
