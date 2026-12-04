import json
from pathlib import Path
import numpy as np
import pytest
import mujoco
import gymnasium as gym
from gymnasium.utils.env_checker import check_env
from so101_sim2real import SO101PickPlaceEnv
from so101_sim2real.config import ROOT,JOINT_NAMES
from so101_sim2real.diagnostics import solve_probe_pose,drive_probe,robot_penetration

OUT=ROOT/"artifacts"/"acceptance"
RESULTS={}

@pytest.fixture(scope="module")
def env():
    OUT.mkdir(parents=True,exist_ok=True)
    instance=SO101PickPlaceEnv(render_mode="rgb_array")
    yield instance
    instance.close()
    (OUT/"measurements.json").write_text(json.dumps(RESULTS,indent=2)+"\n")

def test_model_and_timing(env):
    obs,info=env.reset(seed=1)
    assert env.model.nu==6 and env.frame_skip==10
    assert env.model.opt.timestep==0.005
    for name,jid,aid in zip(JOINT_NAMES,env.joint_ids,env.actuator_ids):
        assert env.model.actuator_trnid[aid,0]==jid
    _,reward,terminated,truncated,after=env.step(obs["robot_state"])
    assert after["sim_time"]==pytest.approx(.05)
    assert set(after["observation_timestamps"].values())=={after["sim_time"]}
    assert reward==0 and not terminated and not truncated
    RESULTS["model"]={"nq":env.model.nq,"nv":env.model.nv,"nu":env.model.nu,
                      "physics_dt":env.model.opt.timestep,"frame_skip":env.frame_skip,
                      "joints":list(JOINT_NAMES),"joint_ranges_rad":env.joint_ranges.tolist(),
                      "control_ranges_rad":env.control_ranges.tolist()}

@pytest.mark.parametrize("index",range(6),ids=JOINT_NAMES)
def test_individual_actuators(env,index):
    obs,_=env.reset(seed=2)
    before=obs["robot_state"].copy()
    target=before.copy()
    delta=.20 if index<5 else -.50
    target[index]+=delta
    drive_probe(env,target,seconds=.8)
    drive_probe(env,target,seconds=.5)
    after=env.data.qpos[env.qpos_indices].copy()
    moved=float(after[index]-before[index])
    assert moved*delta>0 and abs(moved)>abs(delta)*.65
    assert abs(after[index]-target[index])<.05
    assert not robot_penetration(env)
    RESULTS.setdefault("actuators",{})[JOINT_NAMES[index]]={
        "command_delta":delta,"measured_delta":moved,
        "tracking_error":float(abs(after[index]-target[index]))}

def test_gripper_direction_and_free_closure(env):
    env.reset(seed=4)
    target=np.asarray(env.cfg["robot"]["home"],dtype=float)
    distances=[]
    angles=[]
    for value in [env.cfg["robot"]["gripper_open"],env.cfg["robot"]["gripper_closed"]]:
        target[-1]=value
        drive_probe(env,target,seconds=.8)
        drive_probe(env,target,seconds=.5)
        distances.append(float(np.linalg.norm(env.data.geom("fixed_jaw_sph_tip1").xpos-
                                             env.data.geom("moving_jaw_sph_tip1").xpos)))
        angles.append(float(env.data.qpos[env.qpos_indices[-1]]))
    assert distances[0]>distances[1]+.025
    RESULTS["gripper_free"]={"open_angle":angles[0],"closed_angle":angles[1],
                             "tip_distance_open_m":distances[0],"tip_distance_closed_m":distances[1]}

def test_dual_cameras_and_sync(env):
    obs,info=env.reset(seed=5)
    for name in ["top_rgb","wrist_rgb"]:
        assert obs[name].shape==(128,128,3) and obs[name].dtype==np.uint8
        assert obs[name].std()>10
    assert not np.array_equal(obs["top_rgb"],obs["wrist_rgb"])
    assert list(obs)==["top_rgb","wrist_rgb","robot_state"]
    assert env.observation_space.contains(obs)
    assert not any("cube" in key for key in obs)
    before=env.data.cam_xpos[env.model.camera("wrist_cam").id].copy()
    target=obs["robot_state"].copy(); target[0]+=.2
    env.step(target)
    after=env.data.cam_xpos[env.model.camera("wrist_cam").id].copy()
    assert np.linalg.norm(after-before)>.001
    RESULTS["cameras"]={"shape":[128,128,3],"dtype":"uint8",
                       "timestamp_keys":list(info["observation_timestamps"]),
                       "wrist_camera_displacement_m":float(np.linalg.norm(after-before))}
    small=SO101PickPlaceEnv(overrides={"image":{"width":160,"height":96}})
    try:
        obs,_=small.reset(seed=1)
        assert obs["top_rgb"].shape==(96,160,3)
    finally: small.close()

def test_seed_reproducibility(env):
    first,i1=env.reset(seed=123)
    p1=env.diagnostics()["cube_pose"]
    second,i2=env.reset(seed=123)
    p2=env.diagnostics()["cube_pose"]
    assert np.array_equal(p1,p2)
    for key in first: assert np.array_equal(first[key],second[key])
    assert i1==i2
    env.reset(seed=124)
    assert not np.array_equal(p1,env.diagnostics()["cube_pose"])
    RESULTS["seed_reproducibility"]={"seed":123,"pose_equal":True,"images_equal":True,"state_equal":True}

def test_fifty_resets_and_physical_workspace(env):
    rows=[]
    for seed in range(50):
        obs,_=env.reset(seed=1000+seed)
        cube=env.diagnostics()["cube_pose"]
        assert env.observation_space.contains(obs)
        assert not robot_penetration(env)
        height=env.cfg["scene"]["table_top"]+env.cfg["scene"]["cube_size"]*.7
        xyz=np.r_[cube[:2],height]
        solution=solve_probe_pose(env,xyz)
        assert solution["position_error"]<.002,solution
        assert solution["axis_error"]<.03,solution
        pre=solve_probe_pose(env,xyz+[0,0,.07],seed=solution["action"])
        drive_probe(env,pre["action"],seconds=.8)
        drive_probe(env,solution["action"],seconds=.8)
        drive_probe(env,solution["action"],seconds=.5)
        actual=env.data.site("gripperframe").xpos.copy()
        error=float(np.linalg.norm(actual-xyz))
        assert error<.008,(seed,error,actual,xyz)
        # A grasp probe can touch the cube; reject deep robot/table/self penetrations.
        bad=[c for c in robot_penetration(env) if c["geom1"]!="cube_geom" and c["geom2"]!="cube_geom"]
        assert not bad,(seed,bad)
        assert np.isfinite(env.data.qpos).all() and np.isfinite(env.data.qvel).all()
        rows.append({"seed":1000+seed,"cube_xy":cube[:2].tolist(),
                     "grasp_target":xyz.tolist(),"action_rad":solution["action"].tolist(),
                     "ik_error_m":solution["position_error"],"physical_error_m":error,
                     "actual_site":actual.tolist()})
    # Also validate the four rectangle corners and fixed target, beyond random samples.
    sc=env.cfg["scene"]
    boundary=[]
    for x in sc["spawn_x"]:
        for y in sc["spawn_y"]:
            sol=solve_probe_pose(env,[x,y,height])
            assert sol["position_error"]<.002 and sol["axis_error"]<.03
            boundary.append({"xy":[x,y],"error_m":sol["position_error"]})
    target=solve_probe_pose(env,[*sc["target_xy"],height])
    assert target["position_error"]<.002 and target["axis_error"]<.03
    RESULTS["workspace"]={"random_resets":len(rows),"max_physical_error_m":max(r["physical_error_m"] for r in rows),
                         "mean_physical_error_m":float(np.mean([r["physical_error_m"] for r in rows])),
                         "boundary_corners":boundary,"target_ik_error_m":target["position_error"]}
    (OUT/"workspace_samples.json").write_text(json.dumps(rows,indent=2)+"\n")

def test_gripper_cube_contact(env):
    env.reset(seed=8,options={"cube_xy":[.21,-.03],"cube_yaw":0})
    pose=env.diagnostics()["cube_pose"]
    z=env.cfg["scene"]["table_top"]+env.cfg["scene"]["cube_size"]*.7
    goal=solve_probe_pose(env,[*pose[:2],z])
    pre=solve_probe_pose(env,[*pose[:2],z+.07],seed=goal["action"])
    drive_probe(env,pre["action"],seconds=1)
    drive_probe(env,goal["action"],seconds=1)
    closed=goal["action"].copy(); closed[-1]=env.cfg["robot"]["gripper_closed"]
    maximum_contacts=0; maximum_force=0
    for _ in range(30):
        env.data.ctrl[env.actuator_ids]=closed
        mujoco.mj_step(env.model,env.data,nstep=env.frame_skip)
        jaw_contacts=[g for g in env._contacts() if g in env.gripper_geom_ids]
        maximum_contacts=max(maximum_contacts,len(jaw_contacts))
        for i in range(env.data.ncon):
            c=env.data.contact[i]
            if env.cube_geom_id in (c.geom1,c.geom2):
                force=np.zeros(6); mujoco.mj_contactForce(env.model,env.data,i,force)
                maximum_force=max(maximum_force,float(np.linalg.norm(force[:3])))
    assert maximum_contacts>=1
    assert maximum_force>0
    assert np.isfinite(env.data.qpos).all()
    RESULTS["gripper_cube_contact"]={"maximum_jaw_contacts":maximum_contacts,
                                    "maximum_contact_force_N":maximum_force,
                                    "actual_closed_angle":float(env.data.qpos[env.qpos_indices[-1]])}

def put_cube(env,xy,z_offset=0):
    idx=env.cube_qpos
    env.data.qpos[idx:idx+7]=[*xy,env.cfg["scene"]["table_top"]+
                             env.cfg["scene"]["cube_size"]/2+z_offset,1,0,0,0]
    env.data.qvel[env.cube_dof:env.cube_dof+6]=0
    mujoco.mj_forward(env.model,env.data)

@pytest.mark.parametrize("case",["not_released","outside","airborne","edge_overhang","moving","correct"])
def test_sparse_reward_cases(env,case):
    env.reset(seed=10)
    xy=np.array(env.cfg["scene"]["target_xy"],dtype=float)
    target=np.array(env.cfg["robot"]["home"],dtype=float)
    if case=="outside": xy+=np.array([.08,0])
    if case=="edge_overhang": xy+=np.array([env.cfg["scene"]["target_radius"]-.005,0])
    if case=="not_released":
        target[-1]=env.cfg["robot"]["gripper_closed"]
        drive_probe(env,target,seconds=.7)
    put_cube(env,xy,.06 if case=="airborne" else .0002)
    if case=="moving":
        env.data.qvel[env.cube_dof]=.15
        mujoco.mj_forward(env.model,env.data)
    first=None; final=None
    count=1 if case in ["airborne","moving"] else 16
    for _ in range(count):
        _,reward,term,trunc,info=env.step(target)
        if first is None: first=(reward,info["stable_duration"])
        final=(reward,term,info)
        if term or trunc: break
    assert first[0]==0
    if case=="correct":
        assert final[0]==1 and final[1] and final[2]["is_success"]
        assert final[2]["stable_duration"]>=env.cfg["reward"]["stable_seconds"]-1e-8
    else:
        assert final[0]==0 and not final[1]
    RESULTS.setdefault("reward",{})[case]={"reward":final[0],"terminated":final[1],
                                         "stable_duration":final[2]["stable_duration"],
                                         "in_target":final[2]["in_target"],
                                         "released":final[2]["released"],
                                         "supported":final[2]["supported"]}

def test_gymnasium_interface(env):
    check_env(env,skip_render_check=False)
    registered=gym.make("SO101PickPlace-v0",render_mode="rgb_array")
    try:
        obs,_=registered.reset(seed=2)
        assert registered.observation_space.contains(obs)
        registered.step(obs["robot_state"])
        assert registered.render().shape==(128,128,3)
    finally: registered.close()
    RESULTS["gymnasium"]={"check_env":"passed","registered_id":"SO101PickPlace-v0"}

def test_timeout(env):
    short=SO101PickPlaceEnv(overrides={"episode":{"max_steps":2}})
    try:
        obs,_=short.reset(seed=20)
        first=short.step(obs["robot_state"])
        second=short.step(obs["robot_state"])
        assert not first[3] and second[3] and not second[2] and second[1]==0
        with pytest.raises(gym.error.ResetNeeded): short.step(obs["robot_state"])
    finally: short.close()
    RESULTS["timeout"]={"limit":2,"truncated":True,"terminated":False}

def test_continuous_sixty_seconds(env):
    long=SO101PickPlaceEnv(overrides={"episode":{"max_steps":1201}})
    try:
        long.reset(seed=30)
        home=np.array(long.cfg["robot"]["home"],dtype=float)
        max_speed=0
        for step in range(1200):
            action=home.copy()
            action[:5]+=.06*np.sin(step*.015+np.arange(5))
            action[-1]=.45+.45*np.sin(step*.02)
            obs,reward,term,trunc,info=long.step(action)
            assert not term and not trunc and reward==0
            assert np.isfinite(long.data.qpos).all() and np.isfinite(long.data.qvel).all()
            assert long.observation_space.contains(obs)
            max_speed=max(max_speed,float(np.max(np.abs(long.data.qvel))))
        assert np.all(long.data.warning.number==0),long.data.warning.number
        RESULTS["continuous_stability"]={"control_steps":1200,"physics_steps":12000,
                                        "simulated_seconds":float(long.data.time),
                                        "mujoco_warnings":long.data.warning.number.tolist(),
                                        "max_absolute_velocity":max_speed}
    finally: long.close()
