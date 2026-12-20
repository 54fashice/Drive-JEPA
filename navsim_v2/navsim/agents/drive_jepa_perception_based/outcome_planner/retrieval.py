"""SparseDriveV2's released two-stage factorized retrieval, adapted to ViT grids."""
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .vendor.sparsedrive.custom_decoder import CustomTransformerDecoderLayer


class FactorizedRetriever(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        root = Path(config.vocabulary_dir)
        self.register_buffer('path_vocab', torch.from_numpy(np.load(root/'path_1024.npy')).float(), persistent=False)
        self.register_buffer('vel_vocab', torch.from_numpy(np.load(root/'velocity_256.npy')).float(), persistent=False)
        with np.load(root/'trajectory_1024_256.npz') as data:
            self.register_buffer('traj_vocab', torch.from_numpy(data['trajectory']).float(), persistent=False)
            self.register_buffer('traj_mask', torch.from_numpy(data['trajectory_mask']).float(), persistent=False)
        if self.path_vocab.shape != (1024,50,3) or self.vel_vocab.shape != (256,8):
            raise ValueError('Use the released NAVSIM path and velocity vocabulary')
        d, ff = config.tf_d_model, config.tf_d_ffn
        official = SimpleNamespace(d_model=d, d_ffn=ff, num_head=8, dropout=0.,
            num_levels=1, cams=('cam_f0',), len_path=50, num_learnable_pts=2,
            fix_height=(0.,-.25,-.5,.25,.5), decoder_num_layers=2,
            path_filter_num=(128,20), velocity_filter_num=(64,10),
            dataset_version='v2', metrics=('nc','dac','ddc','tlc','ttc','ep','lk','hc'))
        if config.retrieval_layers != 2:
            raise ValueError('Retain the released two-stage retrieval architecture')
        self.path_pos_embed = nn.Sequential(nn.Linear(150,ff),nn.ReLU(),nn.Linear(ff,d))
        self.vel_pos_embed = nn.Sequential(nn.Linear(8,ff),nn.ReLU(),nn.Linear(ff,d))
        self.layers = nn.ModuleList([CustomTransformerDecoderLayer(8,d,ff,official,i) for i in range(2)])
        # Predicted tubelet grids have no candidate-camera calibration. Read them
        # using cross-attention, never project them as current-view feature maps.
        self.future_reader = nn.MultiheadAttention(d,8,batch_first=True)
        self.future_norm = nn.LayerNorm(d)

    @staticmethod
    def camera_metadata(observed, features):
        b, _, d = observed.shape
        fmap = observed.float().transpose(1,2).reshape(b,1,d,16,32)
        projection = features['lidar2img'][:,1:2].float().clone()
        # Cache matrices use raw pixels * .4. The ViT sees a 28px top/bottom
        # crop resized from 1920x1024 to 512x256; account for BOTH transforms.
        projection[:,:,0] *= 512.0/(1920.0*.4)
        projection[:,:,1] -= 28.0*.4*projection[:,:,2]
        projection[:,:,1] *= 256.0/(1024.0*.4)
        return dict(feature_maps=[fmap], projection_mat=projection,
                    image_wh=projection.new_tensor([512.,256.]).view(1,1,2).expand(b,1,2))

    def forward(self, observed, future, ego, features):
        b = len(observed)
        p = self.path_vocab[None].expand(b,-1,-1,-1)
        v = self.vel_vocab[None].expand(b,-1,-1)
        pe, ve = self.path_pos_embed(p.flatten(-2)), self.vel_pos_embed(v)
        joined = torch.cat((pe,ve),1)
        joined = self.future_norm(joined + self.future_reader(joined,future,future,need_weights=False)[0])
        pe,ve = joined.split((p.shape[1],v.shape[1]),1)
        values = (pe,ve,p,v,self.traj_vocab[None].expand(b,-1,-1,-1,-1),
                  self.traj_mask[None].expand(b,-1,-1,-1))
        metadata = self.camera_metadata(observed,features)
        trace=[]
        # The official geometry branch explicitly operates in float32.
        with torch.autocast(device_type=observed.device.type, enabled=False):
            values=tuple(x.float() for x in values)
            for layer in self.layers:
                if self.training and torch.is_grad_enabled():
                    values,output,_ = checkpoint(layer,*values,metadata,ego.float(),None,use_reentrant=False)
                else:
                    values,output,_ = layer(*values,metadata,ego.float(),None)
                trace.append(output)
        candidates=output['trajectories']
        logits=output['traj_scores']
        # Use BOTH composition and metric heads to choose the 32 proposals.
        metric_logits=torch.stack(list(output['metric_logit'].values()),-1)
        prob=metric_logits.sigmoid()
        utility=(prob[...,:4].clamp_min(1e-5).log().sum(-1)
                 + ((5*prob[...,4]+5*prob[...,5]+2*prob[...,6]+2*prob[...,7])/14).clamp_min(1e-5).log())
        rank=logits.log_softmax(1)+utility
        ids=rank.topk(self.config.retrieval_candidates,1).indices
        paths=candidates.gather(1,ids[...,None,None].expand(-1,-1,8,3))
        return paths,dict(trace=trace, composed=candidates, logits=logits,
                          metric_logits=metric_logits, selected_indices=ids)

    @staticmethod
    def soft_imitation(scores, distance, scale):
        targets=(-distance.detach()*scale).softmax(1)
        return -(targets*scores.float().log_softmax(1)).sum(1).mean()

    def losses(self, info, trajectory):
        # Official geometric target: points at 1m arclength intervals. A stop
        # masks the unobserved geometric suffix, rather than inventing a path.
        origin=trajectory.new_zeros(len(trajectory),1,2)
        xy=torch.cat((origin,trajectory[...,:2]),1)
        lengths=(xy[:,1:]-xy[:,:-1]).norm(dim=-1)
        cumulative=F.pad(lengths.cumsum(1),(1,0))
        samples=torch.arange(1,51,device=xy.device,dtype=xy.dtype)[None].expand(len(xy),-1)
        index=torch.searchsorted(cumulative.contiguous(),samples.contiguous()).clamp(1,8)
        left=cumulative.gather(1,index-1); right=cumulative.gather(1,index)
        alpha=((samples-left)/(right-left).clamp_min(1e-4)).clamp(0,1)
        path=xy.gather(1,(index-1)[...,None].expand(-1,-1,2))*(1-alpha[...,None])+xy.gather(1,index[...,None].expand(-1,-1,2))*alpha[...,None]
        mask=samples<=cumulative[:,-1:]
        velocity=lengths/.5
        total=trajectory.new_zeros(())
        for stage in info['trace']:
            error=(stage['path_vocab'][...,:2]-path[:,None]).square().sum(-1)
            distance=(error*mask[:,None]).sum(-1)/mask.sum(-1,keepdim=True).clamp_min(1)
            path_loss=self.soft_imitation(stage['path_scores'],distance,4.*50)
            # No path direction exists for an entirely stopped target.
            if not mask.any(): path_loss=path_loss*0
            vel_loss=self.soft_imitation(stage['vel_scores'],(stage['vel_vocab']-velocity[:,None]).abs().sum(-1),4.)
            total=total+path_loss+vel_loss
        distance=(info['composed'][...,:2]-trajectory[:,None,:,:2]).square().sum((-1,-2))
        return total+self.soft_imitation(info['logits'],distance,4.)
