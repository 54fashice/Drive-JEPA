"""Causal observed-frame pairs and exact simulator extended-comfort labels."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from navsim.planning.training.dataset import load_feature_target_from_pickle, CacheLoadError


class CausalHistoryDataset(Dataset):
    def __init__(self, source, index_path):
        self.source=source
        index=json.loads(Path(index_path).read_text())['frames']
        tokens=set(source.tokens)
        self.links={k:v for k,v in index.items() if k in tokens and v['previous'] in tokens}
        self.tokens=source.tokens
        print(f'[OutcomePlanner] causal cached pairs {len(self.links)}/{len(source)}',flush=True)
        if not self.links: raise ValueError('No adjacent observed-frame pairs in this split')

    def __len__(self): return len(self.source)

    def __getitem__(self,index):
        features,targets=self.source[index]
        token=targets['token']; link=self.links.get(token)
        previous=features
        if link:
            previous={}
            try:
                directory=self.source._valid_cache_paths[link['previous']]
                for builder in self.source._feature_builders:
                    previous.update(load_feature_target_from_pickle(directory/(builder.get_unique_name()+'.gz')))
            except CacheLoadError:
                link=None;previous=features

        # This planner reads the two cropped ViT frames, not the unused full
        # four-camera tensor. Keep IPC/memory proportional to actual inputs.
        features={k:v for k,v in features.items() if k != "camera_feature"}
        keys=('camera_feature_1','camera_feature_2','lidar2img','ego_status')
        features['previous_features']={k:previous[k] for k in keys}
        features['history_valid']=torch.tensor(link is not None)
        features['previous_to_current']=torch.tensor(link['previous_to_current'] if link else [0.,0.,0.],dtype=torch.float32)
        targets=dict(targets)
        targets['previous_token']=link['previous'] if link else token
        return features,targets


def align_previous(paths,pose):
    """Previous t+.5..4 plan -> current t+0..3.5; no invented final endpoint."""
    c,s=pose[:,2].cos(),pose[:,2].sin()
    xy=paths[...,:2]
    x=c[:,None]*xy[...,0]-s[:,None]*xy[...,1]+pose[:,None,0]
    y=s[:,None]*xy[...,0]+c[:,None]*xy[...,1]+pose[:,None,1]
    h=paths[...,2]+pose[:,None,2]
    return torch.stack((x,y,torch.atan2(h.sin(),h.cos())),-1)


def extended_comfort_labels(args):
    """Official LQR / bicycle simulation and official two-frame EC criterion."""
    from ..score_module.compute_navsim_score import load_metric_cache, before_score_proposals
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import ego_is_two_frame_extended_comfort
    current_path,previous_path,paths,previous_plan=args
    current=load_metric_cache(current_path); previous=load_metric_cache(previous_path)
    dt=current.timepoint.time_s-previous.timepoint.time_s
    if abs(dt-.5)>.02: raise ValueError(f'History must be the preceding 0.5s frame: {dt}')
    current_states=before_score_proposals(current,paths,current.ego_state)[1:]
    previous_states=before_score_proposals(previous,previous_plan[None],previous.ego_state)[1]
    overlap=int(round(dt/.1))
    first=np.broadcast_to(previous_states[None,overlap:],current_states[:,:-overlap].shape)
    second=current_states[:,:-overlap]
    return ego_is_two_frame_extended_comfort(first,second,np.arange(second.shape[1])*.1).astype(np.float32)
