from dataclasses import dataclass
from ..drive_jepa_config import DriveJEPAConfig


@dataclass
class RoboFlowConfig(DriveJEPAConfig):
    use_robo_flow: bool = True
    use_predictor: bool = True
    use_predictor_features: bool = True
    use_scorer_future: bool = True
    rollout_steps: int = 2
    rollout_width: int = 512
    rollout_depth: int = 12
    rollout_patch_size: int = 2
    rollout_teacher_weight: float = 0.5
    rollout_state_weight: float = 0.1
    rollout_command_weight: float = 0.05
    reward_flow_enabled: bool = True
    reward_flow_layers: int = 4
    reward_flow_steps: int = 20
    reward_flow_weight: float = 1.0
    reward_flow_cfg_scale: float = 5.0
    reward_flow_anchor_count: int = 16
    reward_flow_seed: int = 1717
    sub_score_weight: float = 1.0
    outcome_layers: int = 4
    outcome_visual_weight: float = 0.1
    bank_score_weight: float = 1.0
    coverage_weight: float = 0.25
    distill_weight: float = 0.25
    distill_stability_weight: float = 0.05
    distill_ema_momentum: float = 0.99
    distill_warmup_epochs: int = 2
    distill_ramp_epochs: int = 2
    distill_min_score: float = 0.7
    distill_max_score_error: float = 0.15
    distill_enrichment_margin: float = 0.0

