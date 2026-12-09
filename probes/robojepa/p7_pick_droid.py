"""Phase 7: pick the DROID replay pool and the DROID validation split (fixed before any training).

Source: the public DROID raw 1.0.1 bucket. `manifest.json` there lists 38,250 success episodes from all labs. We
shuffle it with a fixed seed, read each candidate's own metadata json, and keep it if:
  * it is not the Phase 1 holdout (REAL lab, building "setup room"), so it was in RoboJEPA's training data;
  * trajectory_length >= 300 raw frames (20 s; Phase 1 lost 5 holdout episodes shorter than 192 video frames);
  * its two mono MP4s for the cameras Phase 1 uses (ext "left" and wrist) and trajectory.h5 are present.
Kept episodes fill the replay pool first, then validation. Window counts use Phase 1's definition: 14-frame windows
at stride 1 over 0.8 s steps, steps = min(224, (L - 1) // 12 + 1), windows = steps - 13.
Targets: replay >= 2000 windows, validation >= 400 windows.

    python p7_pick_droid.py            # writes data/droid_p7_replay.json and data/droid_p7_val.json
"""
import concurrent.futures as cf, json, os, random, urllib.parse, urllib.request

API = "https://storage.googleapis.com/storage/v1/b/gresearch/o"
BASE = "https://storage.googleapis.com/gresearch/"
PREFIX = "robotics/droid_raw/1.0.1/"
SEED = 7
HERE = os.path.dirname(os.path.abspath(__file__))
TARGETS = [("replay", 2000), ("val", 400)]


def windows(L):
    return max(0, min(224, (L - 1) // 12 + 1) - 13)


def main():
    man = json.load(urllib.request.urlopen(BASE + PREFIX + "manifest.json"))
    # bucket folder names are the manifest's (colons kept: only the REAL lab uses underscores)
    eps = sorted({p["path"].split("r2d2_full_raw/")[1].rsplit("/", 1)[0] for p in man})
    holdout = {e["ep"] for e in json.load(open(os.path.join(HERE, "data", "droid_holdout_setup_room.json")))}
    random.Random(SEED).shuffle(eps)
    out = {k: [] for k, _ in TARGETS}
    ti, tried, skipped = 0, 0, {}

    def look(ep):
        """(listing, metadata) of one candidate, or (None, reason)."""
        q = {"prefix": PREFIX + ep + "/", "fields": "items(name,size)"}
        items = json.load(urllib.request.urlopen(API + "?" + urllib.parse.urlencode(q), timeout=30)).get("items", [])
        names = {i["name"][len(PREFIX) + len(ep) + 1:]: int(i["size"]) for i in items}
        meta_name = next((n for n in names if n.startswith("metadata_")), None)
        if meta_name is None or "trajectory.h5" not in names:
            return None, "no_meta_or_h5"
        m = json.load(urllib.request.urlopen(BASE + urllib.parse.quote(PREFIX + ep + "/" + meta_name), timeout=30))
        return (names, m), None

    with cf.ThreadPoolExecutor(16) as ex:
        for c0 in range(0, len(eps), 64):
            if ti == len(TARGETS):
                break
            chunk = [e for e in eps[c0:c0 + 64]]
            res = list(ex.map(lambda e: (None, "holdout") if e in holdout else look(e), chunk))
            for ep, (got, why) in zip(chunk, res):
                if ti == len(TARGETS):
                    break
                tried += 1
                if got is None:
                    skipped[why] = skipped.get(why, 0) + 1
                    continue
                names, m = got
                if m.get("lab") == "REAL" and m.get("building") == "setup room":
                    skipped["setup_room"] = skipped.get("setup_room", 0) + 1
                    continue
                L = int(m.get("trajectory_length") or 0)
                if L < 300:
                    skipped["short"] = skipped.get("short", 0) + 1
                    continue
                need = [os.path.basename(m.get(k) or "") for k in ("left_mp4_path", "wrist_mp4_path")]
                if not all(need) or not all(f"recordings/MP4/{n}" in names for n in need):
                    skipped["missing_mp4"] = skipped.get("missing_mp4", 0) + 1
                    continue
                size = sum(v for n, v in names.items() if "SVO" not in n and "stereo" not in n)
                name, target = TARGETS[ti]
                out[name].append({"uuid": m["uuid"], "lab": m["lab"], "building": m.get("building"),
                                  "success": m.get("success"), "trajectory_length": L,
                                  "current_task": m.get("current_task"), "scene_id": m.get("scene_id"), "ep": ep,
                                  "bytes": size, "windows_p1_def": windows(L)})
                if sum(e["windows_p1_def"] for e in out[name]) >= target:
                    ti += 1
            print(f"  read {tried}, kept {[len(out[k]) for k, _ in TARGETS]}, skipped {skipped}", flush=True)
    for name, _ in TARGETS:
        lst = out[name]
        json.dump(lst, open(os.path.join(HERE, "data", f"droid_p7_{name}.json"), "w"), indent=1)
        labs = sorted({e["lab"] for e in lst})
        print(f"{name}: {len(lst)} episodes, {sum(e['windows_p1_def'] for e in lst)} windows (Phase 1 def), "
              f"{sum(e['bytes'] for e in lst) / 1e9:.2f} GB, labs {labs}")
    print(f"candidates read {tried}, skipped {skipped}")


if __name__ == "__main__":
    main()
