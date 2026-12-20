"""Complete retrieval / outcome / repair planner, with the existing world model."""
import os
from dataclasses import dataclass
from pathlib import Path
from ..robo_flow.config import RoboFlowConfig


@dataclass
class OutcomePlannerConfig(RoboFlowConfig):
    use_outcome_planner: bool = True
    evaluation_selection: str = "native"
    reward_flow_enabled: bool = False
    proposal_num: int = 64
    retrieval_candidates: int = 32
    retrieval_layers: int = 2
    retrieval_weight: float = 1.0
    retrieval_outcome_weight: float = 0.5
    refinement_weight: float = 1.0
    improvement_weight: float = 0.25
    pairwise_weight: float = 0.25
    listwise_weight: float = 0.25
    temporal_weight: float = 0.25
    temporal_selection_weight: float = 0.1
    repair_radius: float = 8.0
    pair_margin: float = 0.02
    history_dropout: float = 0.2
    score_component_mix: float = 0.5
    bank_score_weight: float = 0.5
    vocabulary_dir: str = str(Path(__file__).resolve().parents[4] / 'data/sparsedrive')
    history_index: str = os.path.join(os.environ.get('NAVSIM_EXP_ROOT', 'exp'),
                                     'Drive-JEPA-cache/outcome_planner_history.json')
    ecfr_d_model: int = 256
    ecfr_num_layers: int = 2
    ecfr_num_heads: int = 8
    ecfr_dropout: float = 0.0
    ecfr_max_ds: float = 5.0
    ecfr_max_dl: float = 2.0
    ecfr_max_dpsi: float = 0.35
    trajectory_displacement_x_mean: float = 0.0
    trajectory_displacement_x_scale: float = 10.0
    trajectory_displacement_y_mean: float = 0.0
    trajectory_displacement_y_scale: float = 5.0
