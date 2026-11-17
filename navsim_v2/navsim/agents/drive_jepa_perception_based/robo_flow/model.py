import torch
import copy
from torch import nn
from torch.nn import functional as F
from ..drive_jepa_model import DriveJEPAModel
from .backbone import RoboFlowEncoder, encode_state
from .flow import RewardFlow
from .outcome import OutcomeScorer


class RoboFlowModel(DriveJEPAModel):
    backbone_class = RoboFlowEncoder

    def __init__(self, config):
        if config.rollout_steps != 2 or config.proposal_num != 32:
            raise ValueError("This experiment requires two steps and 32 deployed candidates")
        super().__init__(config)
        self.register_buffer("robo_flow_format_version", torch.tensor(2))
        self.register_buffer("training_epoch", torch.tensor(0))
        self.scorer = OutcomeScorer(config)
        if config.reward_flow_enabled:
            self.reward_flow = RewardFlow(config)
            self.flow_coordinate_query = nn.Sequential(nn.Linear(4, config.tf_d_model),
                nn.LayerNorm(config.tf_d_model), nn.GELU(), nn.Linear(config.tf_d_model, config.tf_d_model))
        # EMA downstream teacher only. Shared observed/predicted memory avoids a
        # second visual encoder or a second autoregressive world-model rollout.
        self.distill_teacher = nn.ModuleDict({
            'scorer': copy.deepcopy(self.scorer),
            'hist_encoding': copy.deepcopy(self.hist_encoding),
            'init_feature': copy.deepcopy(self.init_feature),
            'future_cross_attn': copy.deepcopy(self.future_cross_attn),
            'trajectory_head': copy.deepcopy(self._trajectory_head),
        }).requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        self._backbone.target_encoder.eval()
        self.distill_teacher.eval()
        return self

    @property
    def distillation_factor(self):
        epoch = int(self.training_epoch)
        return min(1.0, max(0.0, (epoch - self._config.distill_warmup_epochs + 1) /
                            max(1, self._config.distill_ramp_epochs)))

    @torch.no_grad()
    def update_distillation_teacher(self):
        momentum = self._config.distill_ema_momentum
        for name, teacher in self.distill_teacher.items():
            student = self._trajectory_head if name == 'trajectory_head' else getattr(self, name)
            source = student.state_dict()
            for key, value in teacher.state_dict().items():
                if value.is_floating_point():
                    value.lerp_(source[key], 1-momentum)
                else:
                    value.copy_(source[key])

    @torch.no_grad()
    def teacher_reference(self, features, prediction):
        teacher = self.distill_teacher
        future = prediction['future_memory'].detach()
        image = prediction['image_context']
        # The geometric refiner only reads the first tensor plus calibration metadata.
        image = (image[0].detach(), *image[1:])
        bev = teacher['hist_encoding'](features['ego_status'][:, -1])[:, None] + teacher['init_feature'].weight[None]
        bev = teacher['future_cross_attn'](bev, future)
        for refiner in teacher['trajectory_head']:
            bev, paths = refiner(bev, image)
        return paths

    @staticmethod
    def pool_context(tokens):
        batch, _, dim = tokens.shape
        return F.avg_pool2d(tokens.transpose(1, 2).reshape(batch, dim, 16, 32), 2).flatten(2).transpose(1, 2)

    def forward(self, features):
        metadata = dict(features)
        metadata["lidar2img"] = metadata["lidar2img"][:, 1:2]
        video = torch.stack((self.transform(features["camera_feature_2"]),
                             self.transform(features["camera_feature_1"])), 1)
        image = self._backbone(video, img_metas=metadata)
        raw = self._backbone._last_raw_tokens
        future, states = self._backbone.rollout(raw, features["ego_status"])
        projected = self._backbone.future_projector(future)
        future_tokens = projected.flatten(1, 2)
        ego = self.hist_encoding(features["ego_status"][:, -1])
        bev = ego[:, None] + self.init_feature.weight[None]
        # Future features now affect coordinate generation as well as the original scorer.
        bev = self.future_cross_attn(bev, future_tokens)
        proposal_list = []
        for refiner in self._trajectory_head:
            bev, paths = refiner(bev, image)
            proposal_list.append(paths)
        native = paths
        bev = self.future_cross_attn(bev, future_tokens)
        observed = self._backbone.projector(raw)
        context = torch.cat([self.pool_context(observed)] +
                            [self.pool_context(projected[:, i]) for i in range(2)], 1)
        flow_context = None
        if self._config.reward_flow_enabled:
            query = bev.reshape(len(video), 32, 8, -1).mean(2)
            paths = self.reward_flow.sample(query, context, native)
            if self.training:
                # Native area auxiliary head reads geometry at generated poses.
                # The outcome scorer has its own trajectory query, so deployment
                # can omit this auxiliary-only spatial read without changing scores.
                bev = bev + self.flow_coordinate_query(self.reward_flow.norm_odo(paths)).flatten(1, 2)
                bev = self._trajectory_head[-1].Bev_refiner(paths, bev, image)
            flow_context = (query, context)
        logits, agents, areas, semantic, agent_states, agent_labels = self.scorer(
            paths, bev, scene_features=context, ego=ego)
        scores = logits[..., -1].sigmoid()
        if features.get("past_ego_simulated_states") is not None:
            scores = self.calibrate_score(features, paths, scores)
        index = scores.argmax(-1)
        result = dict(proposals=paths, proposal_list=proposal_list, native_proposals=native,
            pred_logit=logits, pred_agents_states=agents, pred_area_logit=areas,
            bev_semantic_map=semantic, agent_states=agent_states, agent_labels=agent_labels,
            pdm_score=scores, trajectory=paths[torch.arange(len(video), device=paths.device), index],
            z_pred=future[:, 0], rollout_latents=future, rollout_states=states)
        if self.training:
            result["rollout_context"] = raw
            result["flow_context"] = flow_context
            result['outcome_context'] = (context, ego)
            result['future_memory'] = future_tokens
            result['image_context'] = image
        return result

    @torch.no_grad()
    def encode_future_targets(self, features, targets):
        images = targets["camera_feature_future_seq"][:, :2]
        if images.shape[1] != 2:
            raise ValueError("Two real future-frame slots are required")
        # Each pair is encoded separately; batching shares one encoder invocation.
        pairs = torch.stack((torch.stack((features["camera_feature_1"], images[:, 0]), 1),
                             torch.stack((images[:, 0], images[:, 1]), 1)), 1)
        batch = len(pairs)
        pairs = self.transform(pairs.reshape(batch*2, 2, 3, 256, 512)).transpose(1, 2)
        return self._backbone.encode_target_video(pairs).reshape(batch, 2, 512, 1024)

    def world_losses(self, features, targets, prediction, teacher=None):
        required = ("camera_feature_future_seq", "has_future_frame_seq",
                    "future_ego_status_seq", "has_future_ego_status_seq")
        if any(k not in targets for k in required):
            raise ValueError("Use audited future4 caches; legacy one-future caches are insufficient")
        if teacher is None:
            teacher = self.encode_future_targets(features, targets)
        visual_valid = targets["has_future_frame_seq"][:, :2].bool().cumprod(1).bool()
        state_valid = targets["has_future_ego_status_seq"][:, :2].bool().cumprod(1).bool()
        desired_state = encode_state(targets["future_ego_status_seq"][:, :2])
        # Teacher-forced branch exists only inside the loss, never policy forward.
        prev = encode_state(features["ego_status"][:, -2:-1])
        now = encode_state(features["ego_status"][:, -1:])
        tf_latents, tf_states = self._backbone.next_latents(
            torch.cat((prediction["rollout_context"][:, None], teacher[:, :1]), 1),
            torch.cat((prev, now), 1), torch.cat((now, desired_state[:, :1]), 1))
        def average(value, valid):
            value = value.reshape(*valid.shape, -1).mean(-1)
            return (value*valid).sum()/valid.sum().clamp_min(1)
        ar = average(F.smooth_l1_loss(prediction["rollout_latents"].float(), teacher.float(), reduction="none"), visual_valid)
        tf = average(F.smooth_l1_loss(tf_latents.float(), teacher.float(), reduction="none"), visual_valid & state_valid)
        raw = prediction["rollout_states"].float()
        state = average(F.smooth_l1_loss(raw[..., :8], desired_state[..., :8], reduction="none"), state_valid)
        state_tf = average(F.smooth_l1_loss(tf_states[..., :8].float(), desired_state[..., :8], reduction="none"), state_valid & visual_valid)
        labels = desired_state[..., 8:].argmax(-1)
        valid_command = state_valid & (desired_state[..., 8:].sum(-1)>0)
        command = average(F.cross_entropy(raw[..., 8:].reshape(-1,4), labels.reshape(-1), reduction="none").reshape_as(labels), valid_command)
        w = self._config.rollout_teacher_weight
        return dict(pred_aux_loss=(1-w)*ar+w*tf, rollout_autoregressive_loss=ar.detach(),
            rollout_teacher_loss=tf.detach(), rollout_state_loss=(state+state_tf)*0.5,
            rollout_command_loss=command, rollout_valid_fraction=visual_valid.float().mean(),
            rollout_target_std=teacher.detach().float().std(dim=(0,1,2)).mean(),
            rollout_prediction_std=prediction["rollout_latents"].detach().float().std(dim=(0,1,2)).mean())

    def realized_future_loss(self, targets, prediction, teacher):
        memory, ego = prediction['outcome_context']
        # Execute the factual GT query on its own, never among deployment queries.
        # As in World4Scorer, this anchor trains the candidate predictor/readout;
        # outcome supervision still reaches the online visual/world features.
        _, states = self.scorer.score_candidates(targets['trajectory'][:, None], memory.detach(), ego.detach())
        estimate = self.scorer.future_predictor.realized_head(states[:, 0]).float()
        desired = teacher[:, -1].float().mean(1).detach()
        valid = targets['has_future_frame_seq'][:, :2].bool().all(1)
        loss = 1-F.cosine_similarity(estimate, desired, dim=-1)
        return (loss*valid).sum()/valid.sum().clamp_min(1)

