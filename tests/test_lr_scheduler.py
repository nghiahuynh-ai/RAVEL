import csv
import sys
from functools import partial
from pathlib import Path

import pytest
import torch
from torch.optim.lr_scheduler import LinearLR, SequentialLR

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

hydra = pytest.importorskip("hydra")
lightning = pytest.importorskip("lightning")

from momovoice.models.baselightningmodule import BaseLightningClass
from momovoice.utils.lr_scheduler import fast_forward, linear_warmup_decay


def _optimizer(lr=1e-4):
    return torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=lr)


def _lrs(scheduler, steps):
    out = []
    for _ in range(steps):
        out.append(scheduler.get_last_lr()[0])
        scheduler.optimizer.step()
        scheduler.step()
    return out


def test_matches_f5_sequential_linear_lr():
    warmup, total = 7, 20
    f5_opt = _optimizer()
    f5 = SequentialLR(
        f5_opt,
        schedulers=[
            LinearLR(f5_opt, start_factor=1e-8, end_factor=1.0, total_iters=warmup),
            LinearLR(f5_opt, start_factor=1.0, end_factor=1e-8, total_iters=total - warmup),
        ],
        milestones=[warmup],
    )
    ours = linear_warmup_decay(_optimizer(), warmup_steps=warmup, total_steps=total)
    torch.testing.assert_close(_lrs(ours, total + 3), _lrs(f5, total + 3), rtol=1e-6, atol=1e-14)


def test_shape_endpoints():
    scheduler = linear_warmup_decay(_optimizer(1e-4), warmup_steps=4, total_steps=12)
    lrs = _lrs(scheduler, 14)
    assert lrs[0] == pytest.approx(1e-12)
    assert lrs[4] == pytest.approx(1e-4)
    assert max(lrs) == pytest.approx(1e-4)
    assert lrs[12] == pytest.approx(1e-12) and lrs[13] == pytest.approx(1e-12)


def test_rejects_horizon_inside_warmup():
    with pytest.raises(ValueError):
        linear_warmup_decay(_optimizer(), warmup_steps=10, total_steps=10)


def test_fast_forward_matches_stepping():
    stepped = linear_warmup_decay(_optimizer(), warmup_steps=5, total_steps=30)
    _lrs(stepped, 11)
    jumped = linear_warmup_decay(_optimizer(), warmup_steps=5, total_steps=30)
    fast_forward(jumped, 11)
    assert jumped.get_last_lr() == pytest.approx(stepped.get_last_lr())
    assert jumped.optimizer.param_groups[0]["lr"] == pytest.approx(stepped.optimizer.param_groups[0]["lr"])
    assert _lrs(jumped, 5) == pytest.approx(_lrs(stepped, 5))


class _TinyModule(BaseLightningClass):
    def __init__(self, optimizer, scheduler=None):
        super().__init__()
        self.save_hyperparameters(logger=False)
        self.layer = torch.nn.Linear(2, 1)
        self.seen_lrs = []

    def training_step(self, batch, batch_idx):
        self.seen_lrs.append(self.trainer.optimizers[0].param_groups[0]["lr"])
        return self.layer(batch[0]).pow(2).mean()

    def validation_step(self, batch, batch_idx):
        pass

    def on_validation_epoch_end(self):
        pass


def _fit(module, max_steps, tmp_path, ckpt_path=None):
    data = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.randn(64, 2)), batch_size=1)
    trainer = lightning.Trainer(
        max_steps=max_steps,
        max_epochs=-1,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        limit_val_batches=0,
        default_root_dir=tmp_path,
    )
    trainer.fit(module, data, ckpt_path=ckpt_path, weights_only=False)
    return trainer


def _scheduler_cfg(warmup):
    # The object Hydra hands MoMoVoice for configs/model/scheduler/linear_warmup_decay.yaml.
    return hydra.utils.instantiate(
        {
            "scheduler": {
                "_target_": "momovoice.utils.lr_scheduler.linear_warmup_decay",
                "_partial_": True,
                "warmup_steps": warmup,
                "total_steps": None,
            },
            "lightning_args": {"interval": "step", "frequency": 1},
        }
    )


def test_total_steps_from_trainer_and_resume_without_scheduler_state(tmp_path):
    adam = partial(torch.optim.Adam, lr=1e-3)
    old = _TinyModule(adam, scheduler=None)
    trainer = _fit(old, 6, tmp_path)
    ckpt = tmp_path / "old.ckpt"
    trainer.save_checkpoint(ckpt)
    assert torch.load(ckpt, weights_only=False)["lr_schedulers"] == []

    new = _TinyModule(adam, scheduler=_scheduler_cfg(warmup=4))
    _fit(new, 16, tmp_path, ckpt_path=ckpt)

    reference = linear_warmup_decay(torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=1e-3), 4, 16)
    expected = _lrs(reference, 16)[6:]
    assert new.seen_lrs == pytest.approx(expected)


def test_unbounded_training_is_rejected(tmp_path):
    module = _TinyModule(partial(torch.optim.Adam, lr=1e-3), scheduler=_scheduler_cfg(warmup=4))
    with pytest.raises(ValueError, match="training has no end"):
        _fit(module, -1, tmp_path)


def test_lr_monitor_logs_scheduler_lr(tmp_path):
    from hydra import compose, initialize_config_dir
    from lightning.pytorch.loggers import CSVLogger

    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base="1.3"):
        cfg = compose(config_name="train.yaml", overrides=["experiment=vivoice-dolly"])
    monitor = hydra.utils.instantiate(cfg.callbacks.lr_monitor)

    module = _TinyModule(partial(torch.optim.Adam, lr=1e-3), scheduler=_scheduler_cfg(warmup=2))
    data = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.randn(8, 2)), batch_size=1)
    trainer = lightning.Trainer(
        max_steps=6,
        accelerator="cpu",
        logger=CSVLogger(tmp_path),
        callbacks=[monitor],
        log_every_n_steps=1,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        limit_val_batches=0,
    )
    trainer.fit(module, data)
    rows = list(csv.DictReader(open(Path(trainer.logger.log_dir) / "metrics.csv")))
    logged = [float(r["learning_rate"]) for r in rows if r.get("learning_rate")]
    assert logged == pytest.approx(module.seen_lrs)
