"""Download the DROID REAL-lab "setup room" holdout (102 episodes listed in data/droid_holdout_setup_room.json)
from the public DROID raw 1.0.1 bucket: trajectory.h5, metadata_*.json and the mono MP4s (no SVO, no stereo).

    python fetch_holdout.py --index data/droid_holdout_setup_room.json --dst /workspace/rj/droid_raw/1.0.1
"""
import argparse, concurrent.futures as cf, json, os, re, time, urllib.parse, urllib.request

API = "https://storage.googleapis.com/storage/v1/b/gresearch/o"
BASE = "https://storage.googleapis.com/gresearch/"
PREFIX = "robotics/droid_raw/1.0.1/"


def list_episode(ep):
    items, tok = [], None
    while True:
        q = {"prefix": PREFIX + ep.rstrip("/") + "/", "fields": "nextPageToken,items(name,size)"}
        if tok:
            q["pageToken"] = tok
        d = json.load(urllib.request.urlopen(API + "?" + urllib.parse.urlencode(q)))
        items += d.get("items", [])
        tok = d.get("nextPageToken")
        if not tok:
            return [i for i in items if not re.search(r"SVO|stereo.*\.mp4$", i["name"])]


def fetch(item, dst):
    out = os.path.join(dst, item["name"][len(PREFIX):])
    if os.path.exists(out) and os.path.getsize(out) == int(item["size"]):
        return 0
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for attempt in range(6):  # retry transient network errors (Phase 7: one BrokenPipe mid-download)
        try:
            urllib.request.urlretrieve(BASE + urllib.parse.quote(item["name"]), out + ".part")
            if os.path.getsize(out + ".part") == int(item["size"]):
                break
        except OSError as e:
            print(f"  retry {attempt + 1} {item['name']}: {e!r}", flush=True)
        time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError(f"download failed: {item['name']}")
    os.replace(out + ".part", out)
    return int(item["size"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", required=True)
    p.add_argument("--dst", required=True)
    a = p.parse_args()
    eps = [e["ep"] for e in json.load(open(a.index))]
    with cf.ThreadPoolExecutor(16) as ex:
        items = [i for lst in ex.map(list_episode, eps) for i in lst]
    total = sum(int(i["size"]) for i in items)
    print(f"{len(eps)} episodes, {len(items)} files, {total / 1e9:.1f} GB", flush=True)
    with cf.ThreadPoolExecutor(16) as ex:
        got = sum(ex.map(lambda i: fetch(i, a.dst), items))
    print(f"downloaded {got / 1e9:.1f} GB (rest already present)", flush=True)


if __name__ == "__main__":
    main()
