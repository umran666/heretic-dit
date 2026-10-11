import subprocess

def check():
    cids = {
        "SD 1.4 COCO": "ta-01M4DYQTP7YPNMNT7GZAN1F1GR",
        "PixArt COCO": "ta-01M4DYTFJBKEQAHVXM44Y89CPR",
    }
    for name, cid in cids.items():
        print(f"=== {name} ({cid}) ===")
        res = subprocess.run(["modal", "container", "logs", cid], capture_output=True, text=True, encoding="utf-8")
        lines = [l for l in res.stdout.splitlines() if l.strip()]
        if lines:
            print("\n".join(lines[-10:]))
        else:
            print("No output / starting up.")
        print()

if __name__ == "__main__":
    check()
