import subprocess

def inspect_proc(cid):
    cmd = ["modal", "container", "exec", cid, "--", "python", "-c", "import os; print('PIDs:', [p for p in os.listdir('/proc') if p.isdigit()])"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    print(f"[{cid}] {res.stdout.strip() if res.stdout else res.stderr.strip()}")

def main():
    print("Inspecting PIDs:")
    inspect_proc("ta-01M4DYQTP7YPNMNT7GZAN1F1GR") # SD 1.4
    inspect_proc("ta-01M4DYTFJBKEQAHVXM44Y89CPR") # PixArt

if __name__ == "__main__":
    main()
