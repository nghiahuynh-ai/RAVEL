import torch
import torchaudio
mel_transform_cache = {}


def mel_spectrogram_torchaudio(
    audio,
    sample_rate=24000,
    n_fft=1024,
    hop_length=256,
    n_mels=100,
    padding="center",
):
    if padding not in ["center", "same"]:
        raise ValueError("Padding must be 'center' or 'same'.")
    if torch.min(audio) < -1.0:
        print("min value is ", torch.min(audio))
    if torch.max(audio) > 1.0:
        print("max value is ", torch.max(audio))

    if len(audio.shape) == 1:
        audio = audio.unsqueeze(0)

    key = (
        sample_rate,
        n_fft,
        hop_length,
        n_mels,
        padding,
        str(audio.device),
    )
    if key not in mel_transform_cache:
        mel_transform_cache[key] = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            center=padding == "center",
            power=1,
        ).to(audio.device)

    mel_spec = mel_transform_cache[key]
    if padding == "same":
        pad = mel_spec.win_length - mel_spec.hop_length
        audio = torch.nn.functional.pad(audio, (pad // 2, pad // 2), mode="reflect")

    mel = mel_spec(audio)
    mel = torch.log(torch.clip(mel, min=1e-7))
    return mel
