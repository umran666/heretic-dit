import modal

app = modal.App("inspect-all-volumes")
vol_pareto = modal.Volume.from_name("heretic-pareto-volume")
vol_pixart = modal.Volume.from_name("heretic-pixart-validation-volume")

@app.function(volumes={"/pareto": vol_pareto, "/pixart": vol_pixart})
def inspect_volumes():
    import os
    res = {}
    for vname, vpath in [("pareto", "/pareto"), ("pixart", "/pixart")]:
        flist = []
        for root, dirs, files in os.walk(vpath):
            for f in files:
                p = os.path.join(root, f)
                rel = os.path.relpath(p, vpath).replace("\\", "/")
                flist.append((rel, os.path.getsize(p)))
        res[vname] = flist
    return res

@app.local_entrypoint()
def main():
    res = inspect_volumes.remote()
    for vname, flist in res.items():
        print(f"=== {vname} (count={len(flist)}) ===")
        for f, sz in flist[:30]:
            print(f"  {f} ({sz} bytes)")
        if len(flist) > 30:
            print(f"  ... and {len(flist)-30} more")

if __name__ == "__main__":
    main()
