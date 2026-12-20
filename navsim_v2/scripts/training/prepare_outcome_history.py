"""Build causal frame links from observed log metadata, without loading images."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import numpy as np
from pyquaternion import Quaternion


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--logs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cache-root',type=Path,required=True)
    args=p.parse_args()
    frames={};manifest={}
    logs=[p for p in sorted(args.logs.glob('*.pkl')) if (args.cache_root/p.stem).is_dir()]
    for i,path in enumerate(logs):
        raw=path.read_bytes();manifest[path.name]=hashlib.sha256(raw).hexdigest()
        rows=pickle.loads(raw)
        cached={p.name for p in (args.cache_root/path.stem).iterdir()}
        ordered=sorted(rows,key=lambda r:r['timestamp'])
        for previous,current in zip(ordered,ordered[1:]):
            if current['token'] not in cached or previous['token'] not in cached:continue
            dt=(current['timestamp']-previous['timestamp'])/1e6
            if abs(dt-.5)>.02:continue
            yaw=Quaternion(current['ego2global_rotation']).yaw_pitch_roll[0]
            previous_yaw=Quaternion(previous['ego2global_rotation']).yaw_pitch_roll[0]
            offset=np.asarray(previous['ego2global_translation'][:2])-np.asarray(current['ego2global_translation'][:2])
            c,s=np.cos(yaw),np.sin(yaw)
            heading=np.arctan2(np.sin(previous_yaw-yaw),np.cos(previous_yaw-yaw))
            frames[current['token']]=dict(previous=previous['token'],log=path.stem,dt=dt,
                previous_to_current=[float(c*offset[0]+s*offset[1]),float(-s*offset[0]+c*offset[1]),float(heading)])
        if i%10==0:print(f'logs {i+1}/{len(logs)}, pairs {len(frames)}',flush=True)
    if not frames:raise ValueError('No adjacent .5s log frames')
    result=dict(version=1,description='Observed-pose and timestamp metadata only; no future supervision',
                source_logs_sha256=manifest,frames=frames)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=args.output.with_suffix('.tmp');tmp.write_text(json.dumps(result));tmp.replace(args.output)
    print(f'Wrote {len(frames)} causal frame links to {args.output}',flush=True)


if __name__=='__main__':main()
