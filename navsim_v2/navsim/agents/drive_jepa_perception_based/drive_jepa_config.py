from dataclasses import dataclass
from typing import Tuple

import numpy as np
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.common.maps.abstract_map import SemanticMapLayer


@dataclass
class DriveJEPAConfig:
    b2d: bool = False

    ref_num: int=4

    traj_bev: bool=True
    traj_proposal_query: bool=True

    double_score: bool=False

    agent_pred: bool=True
    area_pred: bool=True

    bev_map: bool=False
    bev_agent: bool=False

    proposal_num: int = 32
    point_cloud_range = [-32, -32, -2.0, 32, 32, 6.0]
    num_points_in_pillar: int=4

    half_length: float= 2.588 +0.25 #small buffer for safety
    half_width: float =1.1485 +0.1
    rear_axle_to_center: float = 1.461
    lidar_height: float = 0

    num_poses: int=8
    command_num: int=4

    # Transformer
    tf_d_model: int = 256
    tf_d_ffn: int = 1024
    tf_num_layers: int = 3
    tf_num_head: int = 8
    tf_dropout: float = 0
    num_bev_layers: int=1
    image_architecture: str = "resnet34"

    # loss weights
    trajectory_weight: float = 1
    inter_weight: float =  0
    sub_score_weight: int = 0
    final_score_weight: int = 1
    pred_ce_weight: int = 1
    pred_l1_weight: int = 0.1
    pred_area_weight: int = 2
    prev_weight: int = 0.1
    agent_class_weight: float = 1.0
    agent_box_weight: float = 0.1
    bev_semantic_weight: float = 1.0

    # Predictor auxiliary loss (action-conditioned future-frame latent prediction)
    use_predictor: bool = False
    pred_aux_weight: float = 1.0

    # Predictor temporal config: grid_depth = predictor_num_frames // predictor_tubelet_size.
    # With predictor_num_frames=4, tubelet_size=2 → 2 temporal slots: context = slot 0 (t0,t1), target = slot 1 (t1,t2).
    predictor_num_frames: int = 4
    predictor_tubelet_size: int = 2

    # Action / state condition for predictor (ego_status is 11-dim).
    action_dim: int = 11

    # EMA momentum for the target encoder (a la BYOL / V-JEPA). 0.996 follows the VJEPA recipe.
    target_ema_momentum: float = 0.996

    # Predictor feature injection into planning
    use_predictor_features: bool = False  # inject predictor's predicted future tokens into BEV cross-attention
    use_scorer_future: bool = False  # scorer attends to future tokens before scoring proposals

    # Trajectory-conditioned future latent adapter. This injects predicted
    # future latent into every refinement stage so future information can shape
    # proposal generation, not only final scoring.
    use_future_proposal_adapter: bool = False
    future_adapter_every_stage: bool = True
    future_adapter_use_delta: bool = True
    future_adapter_dropout: float = 0.0

    # ---- A: Multi-expert scorer (gtrs-style) ----
    # Replace the single 6-way MLP head in Scorer with 6 independent metric heads
    # plus an extra imitation (imi) head used for trajectory-imitation cross-entropy.
    # When False, behavior is identical to the original single-MLP scorer.
    use_multi_expert_scorer: bool = False
    # When True, the trajectory pick & pdm_score returned by the model are derived
    # from a gtrs-style log-space weighted aggregation of the 6 sub-score logits,
    # instead of sigmoid(pred_logit[..., -1]). Requires use_multi_expert_scorer=True.
    use_log_space_pdm: bool = False
    # Weight for trajectory imitation cross-entropy on the imi head (and per-stage
    # selectors when use_topk_refine=True). 0.0 disables the loss.
    trajectory_imi_weight: float = 0.0

    # ---- D: Top-k cascade refinement (gtrs-style coarse-to-fine) ----
    # When True, refiners are *not* weight-shared and each stage operates on a
    # decreasing number of proposals selected by a per-stage scorer.
    use_topk_refine: bool = False
    # Number of proposals kept at each refinement stage. The first entry must
    # equal `proposal_num`. Length must be == ref_num.
    topk_schedule: Tuple[int, ...] = (32, 16, 8, 8)

    #others
    trajectory_sampling: TrajectorySampling = TrajectorySampling(time_horizon=4, interval_length=0.5)

    lidar_architecture: str = "resnet34"

    latent: bool = False
    latent_rad_thresh: float = 4 * np.pi / 9

    max_height_lidar: float = 100.0
    pixels_per_meter: float = 4.0
    hist_max_per_pixel: int = 5

    lidar_min_x: float = -32
    lidar_max_x: float = 32
    lidar_min_y: float = -32
    lidar_max_y: float = 32

    lidar_split_height: float = 0.2
    use_ground_plane: bool = False

    # new
    lidar_seq_len: int = 1

    camera_width: int = 1024
    camera_height: int = 256
    lidar_resolution_width = 256
    lidar_resolution_height = 256

    img_vert_anchors: int = 256 // 32
    img_horz_anchors: int = 1024 // 32
    lidar_vert_anchors: int = 256 // 32
    lidar_horz_anchors: int = 256 // 32

    block_exp = 4
    n_layer = 2  # Number of transformer layers used in the vision backbone
    n_head = 4
    n_scale = 4
    embd_pdrop = 0.1
    resid_pdrop = 0.1
    attn_pdrop = 0.1
    # Mean of the normal distribution initialization for linear layers in the GPT
    gpt_linear_layer_init_mean = 0.0
    # Std of the normal distribution initialization for linear layers in the GPT
    gpt_linear_layer_init_std = 0.02
    # Initial weight of the layer norms in the gpt.
    gpt_layer_norm_init_weight = 1.0

    perspective_downsample_factor = 1
    transformer_decoder_join = True
    detect_boxes = True
    use_bev_semantic = True
    use_semantic = False
    use_depth = False
    add_features = True

    # detection
    num_bounding_boxes: int = 30

    # BEV mapping
    bev_semantic_classes = {
        1: ("polygon", [SemanticMapLayer.LANE, SemanticMapLayer.INTERSECTION]),  # road
        2: ("polygon", [SemanticMapLayer.WALKWAYS]),  # walkways
        3: ("linestring", [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR]),  # centerline
        4: (
            "box",
            [
                TrackedObjectType.CZONE_SIGN,
                TrackedObjectType.BARRIER,
                TrackedObjectType.TRAFFIC_CONE,
                TrackedObjectType.GENERIC_OBJECT,
            ],
        ),  # static_objects
        5: ("box", [TrackedObjectType.VEHICLE]),  # vehicles
        6: ("box", [TrackedObjectType.PEDESTRIAN]),  # pedestrians
    }

    bev_pixel_width: int = lidar_resolution_width
    bev_pixel_height: int = lidar_resolution_height // 2
    bev_pixel_size: float = 0.25

    num_bev_classes = 7
    bev_features_channels: int = 64
    bev_down_sample_factor: int = 4
    bev_upsample_factor: int = 2

    @property
    def bev_semantic_frame(self) -> Tuple[int, int]:
        return (self.bev_pixel_height, self.bev_pixel_width)

    @property
    def bev_radius(self) -> float:
        values = [self.lidar_min_x, self.lidar_max_x, self.lidar_min_y, self.lidar_max_y]
        return max([abs(value) for value in values])
