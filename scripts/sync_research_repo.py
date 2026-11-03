#!/usr/bin/env python3
"""
Bidirectional Synchronization Tool between local Diffusion_Ablate and private GitHub research repository (Diffusion_Ablate_Research).

Features:
- --status: Check sync status and git diffs between local findings and the research repo.
- --push "message": Syncs local research_finds.md/research_finds -> research repo, runs verification, commits & pushes to GitHub.
- --pull: Pulls latest findings from research repo into Diffusion_Ablate, runs local test verification.
"""

import os
import sys
import shutil
import hashlib
import subprocess
import argparse

LOCAL_WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESEARCH_REPO = os.path.abspath(os.path.join(LOCAL_WORKSPACE, "..", "Diffusion_Ablate_Research"))

def compute_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def check_paths():
    if not os.path.exists(RESEARCH_REPO):
        print(f"[ERROR] Research repository not found at {RESEARCH_REPO}", file=sys.stderr)
        sys.exit(1)

def run_cmd(cmd, cwd=None):
    res = subprocess.run(cmd, cwd=cwd, shell=True, capture_output=True, text=True, encoding="utf-8")
    return res

def sync_push(commit_msg: str):
    check_paths()
    print("[SYNC] Synchronizing local research_finds.md -> research_finds...")
    src_md = os.path.join(LOCAL_WORKSPACE, "research_finds.md")
    src_twin = os.path.join(LOCAL_WORKSPACE, "research_finds")
    
    with open(src_md, "rb") as f_in, open(src_twin, "wb") as f_out:
        f_out.write(f_in.read())

    dst_md = os.path.join(RESEARCH_REPO, "research_finds.md")
    dst_twin = os.path.join(RESEARCH_REPO, "research_finds")

    shutil.copy2(src_md, dst_md)
    shutil.copy2(src_twin, dst_twin)
    print(f"  [OK] Copied files to {RESEARCH_REPO}")

    # Run verification in research repo
    verify_script = os.path.join(RESEARCH_REPO, "verify_integrity.py")
    res = run_cmd(f"python {verify_script}", cwd=RESEARCH_REPO)
    if res.returncode != 0:
        print(f"[FAIL] Integrity check failed in research repo:\n{res.stderr}\n{res.stdout}", file=sys.stderr)
        sys.exit(1)
    print("  [OK] Integrity verification passed.")

    # Git commit and push in research repo
    run_cmd("git add research_finds.md research_finds", cwd=RESEARCH_REPO)
    commit_res = run_cmd(f'git commit -m "{commit_msg}"', cwd=RESEARCH_REPO)
    if "nothing to commit" in commit_res.stdout or "nothing to commit" in commit_res.stderr:
        print("[INFO] No new changes to commit in research repo.")
    else:
        print(f"  [OK] Committed: {commit_res.stdout.strip()}")
        push_res = run_cmd("git push origin main", cwd=RESEARCH_REPO)
        if push_res.returncode != 0:
            print(f"[ERROR] Failed to push to GitHub:\n{push_res.stderr}", file=sys.stderr)
        else:
            print("  [OK] Successfully pushed to origin main!")
            print("  [OK] Pushed successfully to private GitHub repository (umran666/Diffusion_Ablate_Research).")

def sync_pull():
    check_paths()
    print("[SYNC] Pulling latest changes from remote research repo...")
    pull_res = run_cmd("git pull origin main", cwd=RESEARCH_REPO)
    print(f"  {pull_res.stdout.strip()}")
    if pull_res.returncode != 0:
        print(f"[ERROR] git pull failed:\n{pull_res.stderr}", file=sys.stderr)
        sys.exit(1)

    src_md = os.path.join(RESEARCH_REPO, "research_finds.md")
    src_twin = os.path.join(RESEARCH_REPO, "research_finds")
    dst_md = os.path.join(LOCAL_WORKSPACE, "research_finds.md")
    dst_twin = os.path.join(LOCAL_WORKSPACE, "research_finds")

    shutil.copy2(src_md, dst_md)
    shutil.copy2(src_twin, dst_twin)
    print(f"  [OK] Updated local files in {LOCAL_WORKSPACE}")

    # Run local test suite check
    test_res = run_cmd("pytest tests/test_provenance_integrity.py", cwd=LOCAL_WORKSPACE)
    if test_res.returncode == 0:
        print("  [OK] Local provenance tests passed cleanly.")
    else:
        print(f"[WARNING] Local tests flagged an issue:\n{test_res.stdout}")

def sync_status():
    check_paths()
    src_md = os.path.join(LOCAL_WORKSPACE, "research_finds.md")
    dst_md = os.path.join(RESEARCH_REPO, "research_finds.md")
    src_h = compute_sha256(src_md)
    dst_h = compute_sha256(dst_md)

    print(f"Local Diffusion_Ablate:        {src_h}")
    print(f"Research Repo (local clone):   {dst_h}")
    if src_h == dst_h:
        print("[OK] Files are in complete parity.")
    else:
        print("! Differences detected between local workspace and research repo clone.")

    # Check git status of research repo
    git_st = run_cmd("git status --short", cwd=RESEARCH_REPO)
    if git_st.stdout.strip():
        print(f"\nUncommitted changes in research repo:\n{git_st.stdout.strip()}")
    else:
        print("\nResearch repo working tree is clean.")

def main():
    parser = argparse.ArgumentParser(description="Synchronize research findings with private GitHub repo.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--status", action="store_true", help="Check parity status between workspaces.")
    group.add_argument("--push", metavar="MESSAGE", help="Sync local findings to research repo and push to GitHub.")
    group.add_argument("--pull", action="store_true", help="Pull latest findings from research repo into local workspace.")

    args = parser.parse_args()
    if args.status:
        sync_status()
    elif args.push:
        sync_push(args.push)
    elif args.pull:
        sync_pull()

if __name__ == "__main__":
    main()
