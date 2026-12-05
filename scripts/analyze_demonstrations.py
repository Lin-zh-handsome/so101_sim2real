"""Dataset distributions, coverage and sample images; no policy training."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image,ImageDraw,ImageFont
from so101_sim2real.dataset import HDF5Demonstrations
from so101_sim2real.config import JOINT_NAMES

NAMES=("shoulder_pan（肩部水平旋转）","shoulder_lift（肩部俯仰）","elbow_flex（肘部）",
       "wrist_flex（腕部俯仰）","wrist_roll（腕部旋转）","gripper（夹爪）")
FONT=None
for path in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc","/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"]:
    if Path(path).exists():
        FONT=path;properties=font_manager.FontProperties(fname=path)
        font_manager.fontManager.addfont(path);plt.rcParams["font.family"]=properties.get_name()
        break
plt.rcParams["axes.unicode_minus"]=False

def describe(array):
    array=np.asarray(array,dtype=np.float64)
    return {"count":len(array),"min":array.min(axis=0).tolist(),"max":array.max(axis=0).tolist(),
            "mean":array.mean(axis=0).tolist(),"std":array.std(axis=0).tolist(),
            "quantiles":{str(q):np.quantile(array,q,axis=0).tolist() for q in [.01,.05,.5,.95,.99]}}

def main(task="pickplace"):
    parser=argparse.ArgumentParser();parser.add_argument("dataset",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    by_split={};entries=[]
    with HDF5Demonstrations(args.dataset) as reader:
        manifest=reader.manifest
        for episode_id in reader.episode_ids():
            g=reader.file["episodes"][episode_id];split=str(g.attrs["split"])
            action=g["actions"][:];state=g["observations/robot_state"][:]
            if task=="usb":
                result=json.loads(g.attrs["expert_result_json"])
                pose=g["diagnostics/entry"][0]
                yaw=result["initialization"]["alignment_yaw"]
            else:
                pose=g["diagnostics/cube_pose"][0]
                w,x,y,z=pose[3:];yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
            record={"episode_id":episode_id,"split":split,"seed":int(g.attrs["seed"]),
                    "length":len(action),"initial_xy":pose[:2].tolist(),"yaw_deg":float(np.degrees(yaw))}
            if task=="usb":
                init=result["initialization"]
                record.update(initial_xy_error=init["alignment_xy"],initial_actual_tip=init["actual_tip"],
                    insertion_depth_m=result["insertion_depth_m"],lateral_error_m=result["lateral_error_m"],
                    orientation_error_rad=result["orientation_error_rad"])
            entries.append(record)
            data=by_split.setdefault(split,{"actions":[],"states":[],"action_time_states":[],"differences":[]})
            data["actions"].append(action);data["states"].append(state)
            data["action_time_states"].append(state[:-1])
            data["differences"].append(action-state[1:])
        for split,data in by_split.items():
            for key in data:data[key]=np.concatenate(data[key],axis=0)
        summary={"episodes":len(entries),"split_counts":{s:sum(e["split"]==s for e in entries) for s in by_split},
                 "total_actions":sum(e["length"] for e in entries),"total_observations":sum(e["length"]+1 for e in entries),
                 "joint_names":list(JOINT_NAMES),"split_statistics":{}}
        for split,data in by_split.items():
            summary["split_statistics"][split]={"actions":describe(data["actions"]),"robot_state_all_observations":describe(data["states"]),
                                               "robot_state_action_time":describe(data["action_time_states"]),
                                               "mean_abs_action_minus_next_state":np.abs(data["differences"]).mean(axis=0).tolist()}
        length=np.array([e["length"] for e in entries]);xy=np.array([e["initial_xy"] for e in entries]);yaw=np.array([e["yaw_deg"] for e in entries])
        cfg=dict(manifest["environment_config"]["scene"])
        if task=="usb":
            uc=manifest["environment_config"]["usb"]
            cfg.update(spawn_x=uc["socket_x"],spawn_y=uc["socket_y"])
        coverage,_,_=np.histogram2d(xy[:,0],xy[:,1],bins=[np.linspace(*cfg["spawn_x"],5),np.linspace(*cfg["spawn_y"],5)])
        summary["trajectory_length"]={"min":int(length.min()),"max":int(length.max()),"mean":float(length.mean()),"std":float(length.std())}
        summary["initial_coverage"]={"x_min_max_m":[float(xy[:,0].min()),float(xy[:,0].max())],
                                     "y_min_max_m":[float(xy[:,1].min()),float(xy[:,1].max())],
                                     "yaw_min_max_deg":[float(yaw.min()),float(yaw.max())],
                                     "occupied_4x4_cells":int(np.sum(coverage>0)),"total_4x4_cells":16,
                                     "cell_counts":coverage.astype(int).tolist()}
        # Explicit training-only normalizer statistics; no validation/future-test leakage.
        train=by_split.get("train")
        if train is not None:
            normalizer={"scope":"training episodes only; states at action timestamps",
                        "joint_names":list(JOINT_NAMES),"actions":describe(train["actions"]),
                        "robot_state":describe(train["action_time_states"])}
            (args.output/"normalization_train_only.json").write_text(json.dumps(normalizer,indent=2)+"\n")
        for key,title,name in [("actions","动作标签分布（实际执行器指令）","action_distributions.png"),
                               ("states","机器人关节状态分布","state_distributions.png")]:
            fig,axes=plt.subplots(2,3,figsize=(14,7),constrained_layout=True)
            for joint,ax in enumerate(axes.flat):
                for split,color in [("train","tab:blue"),("validation","tab:orange")]:
                    if split in by_split:
                        ax.hist(by_split[split][key][:,joint],bins=40,density=True,alpha=.5,label="训练集" if split=="train" else "验证集",color=color)
                ax.set_title(NAMES[joint]);ax.set_xlabel("位置 / rad（弧度）");ax.set_ylabel("概率密度")
            axes[0,0].legend();fig.suptitle(title);fig.savefig(args.output/name,dpi=150);plt.close(fig)
        fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
        for split,color in [("train","tab:blue"),("validation","tab:orange")]:
            subset=[e for e in entries if e["split"]==split]
            if not subset:continue
            label="训练集" if split=="train" else "验证集"
            axes[0].hist([e["length"] for e in subset],bins=np.arange(length.min()-.5,length.max()+1.5),alpha=.6,label=label,color=color)
            axes[1].scatter([e["initial_xy"][0]*100 for e in subset],[e["initial_xy"][1]*100 for e in subset],s=17,alpha=.7,label=label,color=color)
            axes[2].hist([e["yaw_deg"] for e in subset],bins=np.linspace(-3,3,13) if task=="usb" else np.linspace(-180,180,13),alpha=.6,label=label,color=color)
        axes[0].set(xlabel="轨迹控制步数",ylabel="轨迹数",title="轨迹长度")
        axes[1].set(xlabel="X / cm（厘米）",ylabel="Y / cm（厘米）",title="母口位置覆盖" if task=="usb" else "方块初始位置覆盖")
        axes[1].set_xlim(np.asarray(cfg["spawn_x"])*100);axes[1].set_ylim(np.asarray(cfg["spawn_y"])*100);axes[1].grid(alpha=.2)
        axes[2].set(xlabel="初始旋转角 / °",ylabel="轨迹数",title="初始偏航误差" if task=="usb" else "方块初始朝向")
        axes[0].legend();axes[1].legend();axes[2].legend()
        fig.savefig(args.output/"trajectory_and_coverage.png",dpi=150);plt.close(fig)
        sample_ids=[reader.episode_ids("train")[0],reader.episode_ids("train")[90],reader.episode_ids("validation")[0]]
        samples=[]
        text_font=ImageFont.truetype(FONT,13) if FONT else ImageFont.load_default(size=13)
        for episode_id in sample_ids:
            g=reader.file["episodes"][episode_id]
            if task=="usb":
                phases=g["diagnostics/phase"].asstr()[:]
                indices=[int(np.flatnonzero(phases=="approach")[-1])+1,
                    int(np.flatnonzero(phases=="align")[-1])+1,
                    int(np.flatnonzero(g["diagnostics/insertion_depth_m"][:]>=.002)[0])]
                labels=["接近","对准","插入"]
            else:
                lifted=np.flatnonzero(g["diagnostics/grasp_lift_verified"][:])
                indices=[0,int(lifted[0]),len(g["actions"])];labels=["初始观测","真实抬升","最终观测"]
            height,width=g["observations/top_rgb"].shape[1:3];pitch=height+22
            image=Image.new("RGB",(2*width,3*pitch),(22,25,32));draw=ImageDraw.Draw(image)
            for row,(index,label) in enumerate(zip(indices,labels)):
                image.paste(Image.fromarray(g["observations/top_rgb"][index]),(0,row*pitch+22))
                image.paste(Image.fromarray(g["observations/wrist_rgb"][index]),(width,row*pitch+22))
                draw.text((4,row*pitch+3),f"{label}  t={g['observations/timestamp'][index]:.2f}s",font=text_font,fill="white")
            filename=f"sample_{episode_id}.png";image.save(args.output/filename)
            samples.append({"episode_id":episode_id,"seed":int(g.attrs["seed"]),"split":str(g.attrs["split"]),
                            "observation_indices":indices,"file":filename})
        first=reader.file["episodes"][sample_ids[0]]
        close_indices=np.flatnonzero(first["diagnostics/phase"].asstr()[:]==("insert" if task=="usb" else "close"))
        t=int(close_indices[-1])
        summary["action_label_example"]={"episode_id":sample_ids[0],"step":t,"phase":"insert" if task=="usb" else "close",
                                        "actual_gripper_command_rad":float(first["actions"][t,5]),
                                        "next_measured_gripper_position_rad":float(first["observations/robot_state"][t+1,5])}
        summary["samples"]=samples
    (args.output/"statistics.json").write_text(json.dumps(summary,indent=2)+"\n")
    (args.output/"episode_index.json").write_text(json.dumps(entries,indent=2)+"\n")
    print("STATISTICS",json.dumps({k:summary[k] for k in ["episodes","split_counts","total_actions","total_observations","trajectory_length","initial_coverage","action_label_example"]}),flush=True)
if __name__=="__main__":main()
