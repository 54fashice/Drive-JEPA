from typing import Any, Optional, Tuple
from pathlib import Path
import logging
import os

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers.wandb import WandbLogger
from pytorch_lightning.loggers import CSVLogger

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import SceneFilter
from navsim.common.dataloader import SceneLoader
from navsim.planning.training.dataset import CacheOnlyDataset, Dataset
from navsim.planning.training.agent_lightning_module import AgentLightningModule

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/training"
CONFIG_NAME = "default_training"


def _normalize_ckpt_path(ckpt_path: Any) -> Optional[str]:
    """Treat null and empty strings as disabled checkpoint options."""
    if ckpt_path is None:
        return None

    ckpt_path = str(ckpt_path).strip()
    return ckpt_path or None


def load_model_weights_from_checkpoint(lightning_module: AgentLightningModule, ckpt_path: str) -> None:
    """
    Load only the LightningModule state_dict from a checkpoint.

    This initializes all trainable weights from ckpt_path while leaving optimizer,
    scheduler, epoch, and global step in a fresh-training state.
    """
    logger.info(f"Loading model weights from checkpoint: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint

    if not isinstance(state_dict, dict):
        raise ValueError(f"Checkpoint at {ckpt_path} does not contain a valid state_dict.")

    lightning_module.load_state_dict(state_dict, strict=True)


def build_datasets(cfg: DictConfig, agent: AbstractAgent) -> Tuple[Dataset, Dataset]:
    """
    Builds training and validation datasets from omega config
    :param cfg: omegaconf dictionary
    :param agent: interface of agents in NAVSIM
    :return: tuple for training and validation dataset
    """
    train_scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    if train_scene_filter.log_names is not None:
        train_scene_filter.log_names = [
            log_name for log_name in train_scene_filter.log_names if log_name in cfg.train_logs
        ]
    else:
        train_scene_filter.log_names = cfg.train_logs

    val_scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    if val_scene_filter.log_names is not None:
        val_scene_filter.log_names = [log_name for log_name in val_scene_filter.log_names if log_name in cfg.val_logs]
    else:
        val_scene_filter.log_names = cfg.val_logs

    data_path = Path(cfg.navsim_log_path)
    sensor_blobs_path = Path(cfg.sensor_blobs_path)
    synthetic_scenes_path = Path(cfg.synthetic_scenes_path)

    train_scene_loader = SceneLoader(
        sensor_blobs_path=sensor_blobs_path,
        data_path=data_path,
        synthetic_scenes_path=synthetic_scenes_path,
        scene_filter=train_scene_filter,
        sensor_config=agent.get_sensor_config(),
    )

    val_scene_loader = SceneLoader(
        sensor_blobs_path=sensor_blobs_path,
        data_path=data_path,
        synthetic_scenes_path=synthetic_scenes_path,
        scene_filter=val_scene_filter,
        sensor_config=agent.get_sensor_config(),
    )

    train_data = Dataset(
        scene_loader=train_scene_loader,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        cache_path=cfg.cache_path,
        force_cache_computation=cfg.force_cache_computation,
    )

    val_data = Dataset(
        scene_loader=val_scene_loader,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        cache_path=cfg.cache_path,
        force_cache_computation=cfg.force_cache_computation,
    )

    return train_data, val_data


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Main entrypoint for training an agent.
    :param cfg: omegaconf dictionary
    """

    torch.set_float32_matmul_precision("high")

    pl.seed_everything(cfg.seed, workers=True)
    logger.info(f"Global Seed set to {cfg.seed}")

    logger.info(f"Path where all results are stored: {cfg.output_dir}")

    logger.info("Building Agent")
    agent: AbstractAgent = instantiate(cfg.agent)

    logger.info("Building Lightning Module")
    lightning_module = AgentLightningModule(
        agent=agent,
    )

    resume_ckpt_path = _normalize_ckpt_path(cfg.get("resume_ckpt_path"))
    load_ckpt_path = _normalize_ckpt_path(cfg.get("load_ckpt_path"))
    if resume_ckpt_path and load_ckpt_path:
        raise ValueError("Only one of resume_ckpt_path and load_ckpt_path can be set.")
    if load_ckpt_path:
        load_model_weights_from_checkpoint(lightning_module, load_ckpt_path)

    if cfg.use_cache_without_dataset:
        logger.info("Using cached data without building SceneLoader")
        assert (
            not cfg.force_cache_computation
        ), "force_cache_computation must be False when using cached data without building SceneLoader"
        assert (
            cfg.cache_path is not None
        ), "cache_path must be provided when using cached data without building SceneLoader"
        train_data = CacheOnlyDataset(
            cache_path=cfg.cache_path,
            feature_builders=agent.get_feature_builders(),
            target_builders=agent.get_target_builders(),
            log_names=cfg.train_logs,
        )
        val_data = CacheOnlyDataset(
            cache_path=cfg.cache_path,
            feature_builders=agent.get_feature_builders(),
            target_builders=agent.get_target_builders(),
            log_names=cfg.val_logs,
        )
    else:
        logger.info("Building SceneLoader")
        train_data, val_data = build_datasets(cfg, agent)

    robo_flow = getattr(agent._config, 'use_robo_flow', False) if hasattr(agent, '_config') else False
    if robo_flow:
        train_data.tokens.sort()
        val_data.tokens.sort()
        agent.validate_training_tokens(train_data.tokens + val_data.tokens)
        if int(os.environ.get('LOCAL_RANK', 0)) == 0:
            from navsim.agents.drive_jepa_perception_based.robo_flow.audit import audit_datasets
            audit_datasets(train_data, val_data, Path(cfg.output_dir)/'data_audit.json')

    prepare = getattr(agent, 'prepare_datasets', None)
    if prepare is not None:
        train_data, val_data = prepare(train_data, val_data)

    print("Building Datasets")
    train_dataloader = DataLoader(train_data, **cfg.dataloader.params, shuffle=True, drop_last=True)
    print(f"Num training samples: {len(train_data)}")
    val_dataloader = DataLoader(val_data, **cfg.dataloader.params, shuffle=False, drop_last=True)
    print(f"Num val samples: {len(val_data)}")

    print('Building swanlab logger')
    log_config = {
        'agent': OmegaConf.to_container(cfg.agent, resolve=True),
        'trainer': OmegaConf.to_container(cfg.trainer, resolve=True)
    }
    wandb_logger = WandbLogger(name=cfg.experiment_name, save_dir=cfg.output_dir + '/wandb', project='navsim')
    wandb_logger.log_hyperparams(log_config)

    checkpoint_cb = ModelCheckpoint(
        dirpath=cfg.output_dir + "/checkpoints/",
        save_top_k=1,
        monitor='val/score_epoch',
        filename='best_{epoch}',
        mode="max",
        save_last=True,
    )
    lr_monitor = LearningRateMonitor(logging_interval='step')
    callbacks = agent.get_training_callbacks() + [checkpoint_cb, lr_monitor]

    logger.info("Building Trainer")
    loggers = [wandb_logger, CSVLogger(cfg.output_dir, name='csv')] if robo_flow else wandb_logger
    plugins = None
    if robo_flow and cfg.trainer.params.precision == '16-mixed':
        from pytorch_lightning.plugins.precision import MixedPrecision
        plugins = [MixedPrecision('16-mixed', 'cuda', scaler=torch.amp.GradScaler('cuda', init_scale=1.0))]
    trainer_params = dict(cfg.trainer.params)
    if plugins is not None:
        trainer_params.pop('precision')
    trainer = pl.Trainer(**trainer_params, logger=loggers, callbacks=callbacks, plugins=plugins)

    logger.info("Starting Training")
    if resume_ckpt_path:
        logger.info(f"Resuming training from checkpoint: {resume_ckpt_path}")
    trainer.fit(
        model=lightning_module,
        train_dataloaders=train_dataloader,
        val_dataloaders=val_dataloader,
        ckpt_path=resume_ckpt_path,
    )


if __name__ == "__main__":
    main()
