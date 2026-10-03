import sys
from pathlib import Path
from types import SimpleNamespace

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from momovoice.models.baselightningmodule import BaseLightningClass  # noqa: E402


class _RecordingLogger:
    def __init__(self):
        self.images = []
        self.audios = []

    def log_image(self, key, images, step):
        self.images.append((key, images, step))

    def log_audio(self, key, audios, sample_rate, step):
        self.audios.append((key, audios, sample_rate, step))


class _Vocoder:
    def decode(self, mel):
        return torch.ones(mel.shape[0], mel.shape[-1] * 2)


class _ValidationGenerationModule(BaseLightningClass):
    def __init__(self, supported_modes=("parallel", "streaming")):
        super().__init__()
        self.generator = SimpleNamespace(_VALID_MODES=supported_modes)
        self.sample_rate = 24000
        self.validation_generation_samples = 1
        self.validation_generation_steps = 2
        self.synthesis_modes = []
        self._vocoder = _Vocoder()

    def synthesise(self, x, x_lengths, n_timesteps, spk_vectors, style_vectors, generation_mode):
        self.synthesis_modes.append((generation_mode, n_timesteps, x.shape[-1]))
        return {
            "mel": torch.ones(1, 3, 4),
            "phoneme_condition": torch.ones(1, 2, 4),
            "attn": torch.ones(1, 1, 3, 4),
        }

    def _get_validation_vocoder(self):
        return self._vocoder


def _batch():
    return {
        "x": torch.tensor([[1, 2, 0]]),
        "x_lengths": torch.tensor([2]),
        "y": torch.ones(1, 3, 4),
        "spk_vectors": torch.ones(1, 2),
        "style_vectors": torch.ones(1, 2),
    }


def _attach_trainer(module, logger):
    module._validation_sample_batch = _batch()
    module._trainer = SimpleNamespace(  # pylint: disable=protected-access
        is_global_zero=True,
        val_dataloaders=[_batch()],
        loggers=[logger],
        current_epoch=1,
        global_step=12,
    )


def test_validation_generation_logs_parallel_and_streaming_media():
    module = _ValidationGenerationModule()
    logger = _RecordingLogger()
    _attach_trainer(module, logger)

    module.on_validation_end()

    assert module.synthesis_modes == [("parallel", 2, 2), ("streaming", 2, 2)]
    assert {key for key, _, _ in logger.images} == {
        "generation/parallel/0/mel",
        "generation/parallel/0/phoneme_condition",
        "generation/parallel/0/alignment",
        "generation/streaming/0/mel",
        "generation/streaming/0/phoneme_condition",
        "generation/streaming/0/alignment",
    }
    assert {key for key, _, _, _ in logger.audios} == {
        "generation/parallel/0/audio",
        "generation/streaming/0/audio",
    }
    assert all(sample_rate == [24000] for _, _, sample_rate, _ in logger.audios)
    assert all(step == 12 for _, _, _, step in logger.audios)


def test_validation_generation_skips_unsupported_streaming_mode():
    module = _ValidationGenerationModule(supported_modes=())

    assert module._validation_generation_modes() == ("parallel",)
