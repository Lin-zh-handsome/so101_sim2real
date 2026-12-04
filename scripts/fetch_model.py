"""Fetch only the pinned Apache-2.0 SO101 model directory, not all Menagerie assets."""
from pathlib import Path
import urllib.request,json,concurrent.futures
root=Path(__file__).resolve().parents[1]
revision="3abca2e302625cec9429c49806121ea2855cef81"
manifest=json.loads((root/"vendor/MANIFEST.json").read_text())
def download(item):
    dest=root/"vendor"/item["path"]
    if dest.exists() and dest.stat().st_size==item["size"]:
        return
    url=f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{revision}/{item['path']}"
    error=None
    for opener in (urllib.request.build_opener(),urllib.request.build_opener(urllib.request.ProxyHandler({}))):
        try:
            request=urllib.request.Request(url,headers={"User-Agent":"so101-p1"})
            data=opener.open(request,timeout=40).read()
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(data)
            print("Model resource:",item["path"],flush=True)
            return
        except Exception as exc: error=exc
    raise RuntimeError(f"Could not fetch {item['path']}: {error}") from error
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(download,manifest))
(root/"vendor/UPSTREAM.json").write_text(json.dumps({
    "repository":"https://github.com/google-deepmind/mujoco_menagerie",
    "path":"robotstudio_so101","commit":revision,"license":"Apache-2.0",
    "files":len(manifest)},indent=2)+"\n")
print("UPSTREAM_READY",revision,flush=True)
