"""Install official trajectory assets and compile the released aggregation ops."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

ASSETS={
 'path_1024.npy':'97ff2e843c264fa15a38a6a3920985fd4bdb8f387ef409b2a97d44eb5c88f9c1',
 'velocity_256.npy':'acfaa8699401a20283c2744f7ea4beb4f8c734f3a3f145ca0366a3ba6abae2ee',
 'trajectory_1024_256.npz':'94868f922fcd7ac3a027057476ddf630948c908053fec483d8936e84b2ad8683'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--assets-only',action='store_true');args=p.parse_args()
    root=Path(__file__).resolve().parents[1];assets=root/'data/sparsedrive';assets.mkdir(parents=True,exist_ok=True)
    for name,digest in ASSETS.items():
        path=assets/name
        if not path.exists():
            tmp=path.with_suffix('.download')
            urllib.request.urlretrieve('https://huggingface.co/wenchaosun/SparseDriveV2/resolve/main/'+name,tmp)
            tmp.replace(path)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError(f'Invalid asset: {path}')
    (assets/'manifest.json').write_text(json.dumps(ASSETS,indent=2)+'\n')
    if not args.assets_only:
        ops=root/'navsim/agents/drive_jepa_perception_based/outcome_planner/vendor/sparsedrive/ops'
        env=dict(os.environ);env.setdefault('MAX_JOBS','4')
        subprocess.run([sys.executable,'setup.py','build_ext','--inplace'],cwd=ops,env=env,check=True)
    print('Official assets verified; no external model weights installed.',flush=True)


if __name__=='__main__':main()
