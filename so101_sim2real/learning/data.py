"""Episode-safe windows for the official Stanford image diffusion policy."""
from pathlib import Path
import json
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

RGB_KEYS = ("top_rgb", "wrist_rgb")
OBS_KEYS = RGB_KEYS + ("robot_state",)

def prepare_cache(dataset_path, cache_dir):
    dataset_path, cache_dir = Path(dataset_path).resolve(), Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    index_path = cache_dir / "index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
        if index["source_dataset"] != str(dataset_path):
            raise ValueError("Cache belongs to a different dataset")
        return index
    with h5py.File(dataset_path, "r") as source:
        manifest = json.loads(source.attrs["manifest_json"])
        entries, action_offset, obs_offset = [], 0, 0
        for item in manifest["episodes"]:
            group = source["episodes"][item["episode_id"]]
            length = len(group["actions"])
            entries.append({"episode_id": item["episode_id"], "seed": int(item["seed"]),
                            "split": item["split"], "length": length,
                            "action_offset": action_offset, "obs_offset": obs_offset})
            action_offset += length
            obs_offset += length + 1
        width = manifest["environment_config"]["image"]["width"]
        height = manifest["environment_config"]["image"]["height"]
        arrays = {key: np.lib.format.open_memmap(
                    cache_dir / (key + ".npy"), mode="w+", dtype=np.uint8,
                    shape=(obs_offset, height, width, 3)) for key in RGB_KEYS}
        arrays["robot_state"] = np.lib.format.open_memmap(
            cache_dir / "robot_state.npy", mode="w+", dtype=np.float32, shape=(obs_offset, 6))
        arrays["action"] = np.lib.format.open_memmap(
            cache_dir / "action.npy", mode="w+", dtype=np.float32, shape=(action_offset, 6))
        for entry in entries:
            group = source["episodes"][entry["episode_id"]]
            t, o, a = entry["length"], entry["obs_offset"], entry["action_offset"]
            for key in OBS_KEYS:
                arrays[key][o:o+t+1] = group["observations"][key][:]
            arrays["action"][a:a+t] = group["actions"][:].astype(np.float32)
        for array in arrays.values():
            array.flush()
        del arrays
        index = {"source_dataset": str(dataset_path), "manifest": manifest, "episodes": entries,
                 "actions": action_offset, "observations": obs_offset,
                 "image_scaling": "uint8 cache; divide by 255 once in prepare_batch"}
    index_path.write_text(json.dumps(index, indent=2) + "\n")
    return index

class EpisodeWindows(Dataset):
    def __init__(self, cache_dir, split, horizon=16, n_obs_steps=2, n_action_steps=8):
        self.cache_dir = Path(cache_dir)
        self.index = json.loads((self.cache_dir / "index.json").read_text())
        self.entries = [entry for entry in self.index["episodes"] if entry["split"] == split]
        self.horizon, self.n_obs_steps, self.n_action_steps = horizon, n_obs_steps, n_action_steps
        self.arrays = {key: np.load(self.cache_dir / (key + ".npy"), mmap_mode="r")
                       for key in OBS_KEYS + ("action",)}
        # Official SequenceSampler convention: pad_before=To-1, pad_after=Ta-1.
        # Current t is window_start+To-1; predicted action index To-1 is a_t.
        self.locations = [(i, t) for i, entry in enumerate(self.entries)
                          for t in range(entry["length"] - horizon + n_action_steps + n_obs_steps - 1)]
    def __len__(self):
        return len(self.locations)
    def __getitem__(self, index):
        episode_index, t = self.locations[index]
        entry = self.entries[episode_index]
        length = entry["length"]
        start = t - self.n_obs_steps + 1
        obs_ids = np.clip(np.arange(start, start + self.n_obs_steps), 0, length)
        action_ids = np.clip(np.arange(start, start + self.horizon), 0, length - 1)
        obs = {}
        for key in RGB_KEYS:
            images = self.arrays[key][entry["obs_offset"] + obs_ids]
            obs[key] = torch.from_numpy(np.ascontiguousarray(np.moveaxis(images, -1, 1)))
        obs["robot_state"] = torch.from_numpy(
            self.arrays["robot_state"][entry["obs_offset"] + obs_ids].copy())
        actions = self.arrays["action"][entry["action_offset"] + action_ids].copy()
        return {"obs": obs, "action": torch.from_numpy(actions)}
    def normalization_arrays(self):
        if any(entry["split"] != "train" for entry in self.entries):
            raise ValueError("Only training episodes may fit normalization")
        actions, states = [], []
        for entry in self.entries:
            a, o, length = entry["action_offset"], entry["obs_offset"], entry["length"]
            actions.append(self.arrays["action"][a:a+length])
            states.append(self.arrays["robot_state"][o:o+length])
        return {"action": np.concatenate(actions), "robot_state": np.concatenate(states)}

def prepare_batch(batch, device):
    obs = {}
    for key in RGB_KEYS:
        if batch["obs"][key].dtype != torch.uint8:
            raise TypeError("RGB must enter preprocessing as uint8; avoid double scaling")
        obs[key] = batch["obs"][key].to(device, non_blocking=True).float().div_(255.)
    obs["robot_state"] = batch["obs"]["robot_state"].to(device, non_blocking=True)
    return {"obs": obs, "action": batch["action"].to(device, non_blocking=True)}

def observation_batch(histories, device):
    obs = {}
    for key in RGB_KEYS:
        array = np.stack([[frame[key] for frame in history] for history in histories])
        obs[key] = torch.from_numpy(np.ascontiguousarray(np.moveaxis(array, -1, 2)))
    obs["robot_state"] = torch.from_numpy(
        np.stack([[frame["robot_state"] for frame in history] for history in histories]).astype(np.float32))
    dummy = {"obs": obs, "action": torch.zeros(len(histories), 1, 6)}
    return prepare_batch(dummy, device)["obs"]
