"""Future supervision in the current ego frame, never policy inputs."""
import cv2
import numpy as np
import torch
from torchvision.transforms.functional import to_tensor
from ..drive_jepa_features import DriveJEPATargetBuilder


class RoboFlowTargetBuilder(DriveJEPATargetBuilder):
    def compute_targets(self, scene):
        result = super().compute_targets(scene)
        steps = self._config.rollout_steps
        images = torch.zeros(steps, 3, 256, 512)
        states = torch.zeros(steps, 11)
        image_valid = torch.zeros(steps, dtype=torch.uint8)
        state_valid = torch.zeros(steps, dtype=torch.uint8)
        start = scene.scene_metadata.num_history_frames
        # Scene supplies future SE2 relative to the last observed ego pose.
        poses = result['trajectory']
        for step in range(steps):
            if start + step >= len(scene.frames):
                continue
            frame = scene.frames[start + step]
            camera = frame.cameras.cam_f0.image
            if camera is not None:
                images[step] = to_tensor(cv2.resize(camera[28:-28], (512, 256)))
                image_valid[step] = 1
            ego = frame.ego_status
            if ego is not None:
                values = np.concatenate((poses[step].numpy(), ego.ego_velocity,
                                         ego.ego_acceleration, ego.driving_command))
                if values.shape != (11,) or not np.isfinite(values).all():
                    raise ValueError('Future ego status must have eleven finite fields')
                states[step] = torch.as_tensor(values, dtype=torch.float32)
                state_valid[step] = 1
        result.update(camera_feature_future_seq=images, has_future_frame_seq=image_valid,
                      future_ego_status_seq=states, has_future_ego_status_seq=state_valid)
        return result
