"""Sample the real cache contract and record deterministic split identities."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from navsim.planning.training.dataset import load_feature_target_from_pickle


def audit_datasets(train, validation, output):
    if (len(train), len(validation)) != (85109, 18179):
        raise ValueError(f'Unexpected full dataset sizes: {len(train)}, {len(validation)}')
    result = {'splits': {}, 'cache_checks': []}
    for name, data in (('train', train), ('validation', validation)):
        result['splits'][name] = dict(count=len(data), sha256=hashlib.sha256('\n'.join(data.tokens).encode()).hexdigest())
        indices = np.random.default_rng(0).choice(len(data), 32, replace=False)
        complete = 0
        for index in indices:
            token = data.tokens[index]
            item = load_feature_target_from_pickle(data._valid_cache_paths[token]/'pad_target.gz')
            images = item['camera_feature_future_seq'][:2]
            states = item['future_ego_status_seq'][:2]
            valid_image = item['has_future_frame_seq'][:2].bool()
            valid_state = item['has_future_ego_status_seq'][:2].bool()
            if images.shape != (2,3,256,512) or states.shape != (2,11):
                raise ValueError(f'Incorrect future cache shape: {token}')
            if not torch.isfinite(images).all() or not torch.isfinite(states).all():
                raise ValueError(f'Nonfinite future cache: {token}')
            torch.testing.assert_close(states[valid_state,:3].double(), item['trajectory'][:2][valid_state].double(), atol=1e-4, rtol=1e-4)
            commands = states[valid_state,7:]
            if not (((commands == 0) | (commands == 1)).all() and (commands.sum(-1) <= 1).all()):
                raise ValueError(f'Invalid command category: {token}')
            complete += int((valid_state & valid_image).all())
        if not complete:
            raise ValueError(f'No complete future pairs in {name} audit')
        result['cache_checks'].append(dict(split=name, audited=len(indices), complete_two_step_targets=complete))
    Path(output).write_text(json.dumps(result, indent=2)+'\n')
    print('[RoboFlow] future cache audit', result['cache_checks'], flush=True)
