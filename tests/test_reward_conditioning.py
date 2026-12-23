import sys
from pathlib import Path

import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from momovoice.models.components.reward_conditioning import RewardConditioning, validate_reward_bins  # noqa: E402


def test_independent_quantiles_preserve_quality_direction_and_do_not_mix_rewards():
    conditioning = RewardConditioning(num_bins=4).fit([0.0, 0.1, 0.2, 0.3], [1.0, 2.0, 3.0, 4.0])

    bins = conditioning([0.0, 0.1, 0.2, 0.3], [1.0, 2.0, 3.0, 4.0])

    assert bins.tolist() == [[3, 0], [2, 1], [1, 2], [0, 3]]
    assert bins.dtype == torch.long
    # Changing MOS leaves WER conditioning intact, even with conflicting scores.
    reversed_mos = conditioning([0.0, 0.1, 0.2, 0.3], [4.0, 3.0, 2.0, 1.0])
    assert torch.equal(reversed_mos[:, 0], bins[:, 0])
    assert reversed_mos[:, 1].tolist() == [3, 2, 1, 0]


def test_fixed_boundaries_make_bins_independent_of_batch_peers():
    conditioning = RewardConditioning(num_bins=4).fit([0.0, 0.1, 0.2, 0.3], [1.0, 2.0, 3.0, 4.0])
    edges_before = conditioning.bin_edges.clone()

    alone = conditioning([0.15], [2.5])
    with_different_peers = conditioning([5.0, 0.15, 0.0], [0.0, 2.5, 10.0])

    assert torch.equal(alone[0], with_different_peers[1])
    assert torch.equal(edges_before, conditioning.bin_edges)


def test_raw_wer_above_one_is_not_clipped():
    conditioning = RewardConditioning(num_bins=4).fit([0.0, 1.0, 2.0, 3.0], [3.0] * 4)

    bins = conditioning([0.0, 1.0, 2.0, 3.0], [3.0] * 4)

    assert bins[:, 0].tolist() == [3, 2, 1, 0]


def test_ties_use_consistent_right_boundary_without_artificial_rank_splitting():
    conditioning = RewardConditioning(num_bins=4).fit([0.0] * 8, [3.4] * 8)

    bins = conditioning([0.0, 0.0, 0.1], [3.4, 3.4, 3.0])

    assert bins.tolist() == [[3, 3], [3, 3], [0, 0]]
    assert conditioning.bin_edges[0].tolist() == [0.0] * 3


def test_calibration_persists_through_real_checkpoint_roundtrip(tmp_path):
    conditioning = RewardConditioning(num_bins=4).fit([0.0, 0.1, 0.2, 0.3], [1.0, 2.0, 3.0, 4.0])
    path = tmp_path / "reward_bins.pt"
    torch.save(conditioning.state_dict(), path)
    restored = RewardConditioning(num_bins=4)

    restored.load_state_dict(torch.load(path, weights_only=True))

    assert bool(restored.calibrated)
    assert set(restored.state_dict()) == {"bin_edges", "calibrated"}
    assert torch.equal(restored([0.0, 0.2], [2.0, 4.0]), conditioning([0.0, 0.2], [2.0, 4.0]))
    assert list(restored.parameters()) == []


def test_explicit_edges_allow_inference_without_training_metadata():
    conditioning = RewardConditioning(num_bins=3, bin_edges=[[-0.5, -0.1], [2.0, 4.0]])

    assert bool(conditioning.calibrated)
    assert conditioning([0.8, 0.3, 0.0], [1.0, 3.0, 5.0]).tolist() == [[0, 0], [1, 1], [2, 2]]


def test_score_inputs_are_detached_and_output_stays_on_input_device():
    conditioning = RewardConditioning(num_bins=3).fit([0.0, 0.2, 0.4], [1.0, 3.0, 5.0])
    wer = torch.tensor([0.0, 0.4], requires_grad=True)
    mos = torch.tensor([1.0, 5.0], requires_grad=True)

    bins = conditioning(wer, mos)

    assert bins.device == wer.device
    assert not bins.requires_grad
    assert wer.grad is None and mos.grad is None
    assert not conditioning.bin_edges.requires_grad


def test_forward_requires_explicit_calibration():
    conditioning = RewardConditioning(num_bins=4)

    with pytest.raises(RuntimeError, match="not calibrated"):
        conditioning([0.1], [3.0])


@pytest.mark.parametrize("num_bins", [1, 0, -2, 2.5, True])
def test_invalid_bin_counts_are_rejected(num_bins):
    with pytest.raises(ValueError, match="num_bins"):
        RewardConditioning(num_bins=num_bins)


@pytest.mark.parametrize("edges", [[[0.0], [1.0]], [[0.0, -1.0], [1.0, 2.0]], [[0.0, float("nan")], [1.0, 2.0]]])
def test_invalid_explicit_edges_are_rejected(edges):
    with pytest.raises(ValueError, match="bin_edges"):
        RewardConditioning(num_bins=3, bin_edges=edges)


@pytest.mark.parametrize(
    "wer,mos",
    [
        (None, [3.0]),
        ([0.1], None),
        ([], []),
        ([0.1], [3.0, 4.0]),
        ([[0.1]], [[3.0]]),
        ([float("nan")], [3.0]),
        ([0.1], [float("inf")]),
    ],
)
def test_invalid_score_vectors_are_rejected(wer, mos):
    conditioning = RewardConditioning(num_bins=3)

    with pytest.raises(ValueError):
        conditioning.fit(wer, mos)
    assert not bool(conditioning.calibrated)


def _metadata(count):
    return [
        [f"{index}.wav", "speaker.npy", "style.npy", "text", str(index / 10), str(1 + index / 10)]
        for index in range(count)
    ]


def test_metadata_calibration_accepts_field_lists_and_raw_lines_without_file_reads():
    metadata = _metadata(5)
    rows = [metadata[0], *("|".join(row) for row in metadata[1:])]
    conditioning = RewardConditioning(num_bins=4).fit_metadata(rows)
    direct = RewardConditioning(num_bins=4).fit(
        [index / 10 for index in range(5)], [1 + index / 10 for index in range(5)]
    )

    assert torch.equal(conditioning.bin_edges, direct.bin_edges)


def test_metadata_subsampling_is_deterministic_and_samples_beyond_prefix():
    metadata = _metadata(1000)
    first = RewardConditioning(num_bins=4).fit_metadata(iter(metadata), max_samples=20, seed=17)
    second = RewardConditioning(num_bins=4).fit_metadata(iter(metadata), max_samples=20, seed=17)
    different_seed = RewardConditioning(num_bins=4).fit_metadata(iter(metadata), max_samples=20, seed=18)

    assert torch.equal(first.bin_edges, second.bin_edges)
    assert not torch.equal(first.bin_edges, different_seed.bin_edges)
    # The first 20 rows have MOS below 3.0; a representative reservoir does not.
    assert first.bin_edges[1].min() > 3.0


@pytest.mark.parametrize(
    "row,message",
    [
        (["a.wav", "speaker.npy", "style.npy", "text"], "Missing WER/MOS"),
        (["a.wav", "speaker.npy", "style.npy", "text", "0.1"], "Invalid calibration metadata"),
        (["a.wav", "speaker.npy", "style.npy", "text", "bad", "3.0"], "Invalid WER"),
        (["a.wav", "speaker.npy", "style.npy", "text", "0.1", "nan"], "Invalid MOS"),
        (["a.wav", "speaker.npy", "style.npy", "", "0.1", "3.0"], "Invalid calibration metadata"),
    ],
)
def test_metadata_rejects_missing_malformed_or_nonfinite_scores(row, message):
    conditioning = RewardConditioning(num_bins=4)

    with pytest.raises(ValueError, match=message):
        conditioning.fit_metadata([row])


def test_unsampled_metadata_is_still_validated():
    rows = _metadata(10) + [["bad.wav", "speaker.npy", "style.npy", "text", "inf", "3.0"]]

    with pytest.raises(ValueError, match="row 11"):
        RewardConditioning(num_bins=4).fit_metadata(rows, max_samples=1)


def test_metadata_requires_nonempty_iterable_and_positive_sample_limit():
    conditioning = RewardConditioning(num_bins=4)
    with pytest.raises(ValueError, match="empty metadata"):
        conditioning.fit_metadata([])
    with pytest.raises(ValueError, match="iterable"):
        conditioning.fit_metadata("train.txt")
    with pytest.raises(ValueError, match="max_samples"):
        conditioning.fit_metadata(_metadata(2), max_samples=0)


def test_explicit_inference_bins_are_validated_and_cast_to_long():
    conditioning = RewardConditioning(num_bins=4)

    bins = conditioning.validate_bins(torch.tensor([[3, 2], [1, 0]], dtype=torch.int32), 2, "cpu")

    assert bins.dtype == torch.long
    assert bins.tolist() == [[3, 2], [1, 0]]


def test_shared_inference_bin_pair_broadcasts_to_every_sample():
    bins = validate_reward_bins([3, 2], num_bins=4, batch_size=3, device="cpu")

    assert bins.tolist() == [[3, 2], [3, 2], [3, 2]]
    assert torch.equal(bins, RewardConditioning(num_bins=4).validate_bins([3, 2], 3, "cpu"))


@pytest.mark.parametrize(
    "bins",
    [
        None,
        [[3, 2]],
        [[-1, 2], [0, 1]],
        [[4, 2], [0, 1]],
        [[1.0, 2.0], [0.0, 1.0]],
        [[True, False], [False, True]],
        [True, 1],
    ],
)
def test_invalid_explicit_inference_bins_are_rejected(bins):
    with pytest.raises(ValueError, match="[Bb]ins"):
        RewardConditioning(num_bins=4).validate_bins(bins, 2, "cpu")
