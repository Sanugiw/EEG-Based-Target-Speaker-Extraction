"""Run the REVE EEG encoder on AASD windows."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel

from Encoder.reve_preprocessing import (
	NORMALIZATION_MODES,
	SOURCE_HZ,
	extract_window,
	preprocess_trials,
	seconds_to_samples,
	validate_window_seconds,
)
from transfomer_model.data_utils import load_subject_mat, subject_windows


DEFAULT_CHANNELS = [
	"FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F5", "F3", "F1", "FZ",
	"F2", "F4", "F6", "F8", "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2",
	"FC4", "FC6", "FT8", "T7", "C5", "C3", "C1", "CZ", "C2", "C4",
	"C6", "T8", "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6",
	"TP8", "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8",
	"PO7", "PO5", "PO3", "POZ", "PO4", "PO6", "PO8", "CB1", "O1", "OZ",
	"O2", "CB2",
]

POSITION_APPROXIMATIONS = {"CB1": "I1", "CB2": "I2"}


def parse_channels(value):
	"""Parse a comma-separated channel list or a JSON file containing one."""
	path = Path(value)
	if path.is_file():
		channels = json.loads(path.read_text())
	else:
		channels = [item.strip() for item in value.split(",") if item.strip()]
	if not isinstance(channels, list) or not all(isinstance(item, str) for item in channels):
		raise ValueError("channels must be a comma-separated list or JSON string list")
	return channels


def load_positions(pos_bank, channels):
	"""Resolve channel positions, using inferior-occipital estimates for CB1/CB2."""
	available = set(pos_bank.get_all_positions())
	position_names = []
	approximations = []
	for channel in channels:
		position_name = channel
		if channel not in available:
			position_name = POSITION_APPROXIMATIONS.get(channel)
		if position_name is None or position_name not in available:
			raise ValueError(f"REVE has no position for channel {channel!r}")
		position_names.append(position_name)
		if position_name != channel:
			approximations.append(f"{channel}->{position_name}")

	positions = pos_bank(position_names)
	return positions, approximations


def move_to_device(value, device):
	if isinstance(value, torch.Tensor):
		return value.to(device)
	if isinstance(value, dict):
		return {key: move_to_device(item, device) for key, item in value.items()}
	if isinstance(value, (list, tuple)):
		return type(value)(move_to_device(item, device) for item in value)
	return value


def load_aasd_windows(
	data_root,
	subject,
	trial,
	channels,
	window_seconds,
	window_stride_seconds,
	transition_buffer_seconds,
	max_windows,
	normalization="subject",
):
	"""Load labelled windows from one AASD subject/trial."""
	mat_path = Path(data_root) / subject / f"{subject}.mat"
	data, events = load_subject_mat(str(mat_path))
	if len(channels) != data.shape[0]:
		raise ValueError(
			f"{mat_path} contains {data.shape[0]} channels, but {len(channels)} names were supplied"
		)

	window_samples = seconds_to_samples(window_seconds, SOURCE_HZ, "window_seconds")
	stride_samples = seconds_to_samples(
		window_stride_seconds, SOURCE_HZ, "window_stride_seconds"
	)
	transition_buffer_samples = round(transition_buffer_seconds * SOURCE_HZ)
	records = subject_windows(
		data,
		events,
		n_trials=data.shape[2],
		trial_len=data.shape[1],
		window_samples=window_samples,
		stride=stride_samples,
		transition_buffer_samples=transition_buffer_samples,
	)
	records = [record for record in records if record["trial"] == trial]
	if not records:
		raise ValueError(f"no labelled windows found for {subject} trial {trial}")

	if max_windows:
		records = records[:max_windows]
	preprocessed_trial = preprocess_trials(data, [trial], normalization)[trial]
	windows = []
	labels = []
	for record in records:
		windows.append(
			extract_window(
				preprocessed_trial, record["start"], window_samples, normalization
			)
		)
		labels.append(record["label"])
	if not windows:
		raise ValueError("no complete windows available for the requested settings")
	return torch.from_numpy(np.stack(windows)), labels


def main():
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--data-root", default="dataset/eeg")
	parser.add_argument("--subject", default="S1")
	parser.add_argument("--trial", type=int, default=1)
	parser.add_argument(
		"--channels",
		default=None,
		help="comma-separated names or JSON file; defaults to the AASD 62-channel mapping",
	)
	parser.add_argument(
		"--window-seconds",
		type=float,
		default=4.0,
		help="whole seconds; REVE turns each second into one temporal patch",
	)
	parser.add_argument(
		"--window-stride-seconds",
		type=float,
		default=None,
		help="default: same as --window-seconds",
	)
	parser.add_argument(
		"--transition-buffer-seconds",
		type=float,
		default=0.0,
		help="exclude this duration immediately after each attention switch",
	)
	parser.add_argument("--max-windows", type=int, default=1, help="0 means all windows")
	parser.add_argument(
		"--normalization",
		choices=NORMALIZATION_MODES,
		default="subject",
		help="z-score statistics: whole subject recording (as in REVE pretraining), trial, or window",
	)
	parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
	parser.add_argument(
		"--model-revision", default=None, help="optional brain-bzh/reve-base commit or tag"
	)
	parser.add_argument(
		"--positions-revision",
		default=None,
		help="optional brain-bzh/reve-positions commit or tag",
	)
	args = parser.parse_args()

	if args.trial < 1:
		parser.error("--trial must be at least 1")
	if args.max_windows < 0:
		parser.error("--max-windows must be non-negative")
	if not np.isfinite(args.transition_buffer_seconds) or args.transition_buffer_seconds < 0:
		parser.error("--transition-buffer-seconds must be a non-negative finite number")
	window_stride_seconds = (
		args.window_seconds
		if args.window_stride_seconds is None else args.window_stride_seconds
	)
	try:
		patches, dropped_samples = validate_window_seconds(args.window_seconds)
		seconds_to_samples(window_stride_seconds, SOURCE_HZ, "window_stride_seconds")
	except ValueError as exc:
		parser.error(str(exc))

	channels = DEFAULT_CHANNELS if args.channels is None else parse_channels(args.channels)
	device = torch.device(args.device)
	if device.type == "cuda" and not torch.cuda.is_available():
		parser.error("CUDA was requested but is not available")
	eeg, labels = load_aasd_windows(
		args.data_root,
		args.subject,
		args.trial,
		channels,
		args.window_seconds,
		window_stride_seconds,
		args.transition_buffer_seconds,
		args.max_windows,
		args.normalization,
	)
	position_model_kwargs = {"trust_remote_code": True}
	if args.positions_revision:
		position_model_kwargs["revision"] = args.positions_revision
	pos_bank = AutoModel.from_pretrained(
		"brain-bzh/reve-positions", **position_model_kwargs
	)
	positions, approximations = load_positions(pos_bank, channels)
	positions = positions.unsqueeze(0).expand(eeg.size(0), -1, -1)
	positions = move_to_device(positions, device)
	model_kwargs = {"trust_remote_code": True}
	if args.model_revision:
		model_kwargs["revision"] = args.model_revision
	model = AutoModel.from_pretrained("brain-bzh/reve-base", **model_kwargs).to(device)
	model.eval()

	with torch.inference_mode():
		outputs = model(eeg.to(device), pos=positions)
		latent_z = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs
	if isinstance(latent_z, (list, tuple)):
		latent_z = latent_z[-1]

	print(f"EEG input: {tuple(eeg.shape)}")
	print(f"Channels: {len(channels)}")
	print(f"Normalization: {args.normalization}")
	print(f"REVE patches per channel: {patches} (tail samples dropped: {dropped_samples})")
	if approximations:
		print(f"Position approximations: {', '.join(approximations)}")
	print(f"Labels: {labels}")
	print(f"Latent representation: {tuple(latent_z.shape)}")
	print(f"Latent mean/std: {latent_z.mean().item():.6f} / {latent_z.std().item():.6f}")
	print(f"Latent L2 norm per window: {latent_z.flatten(1).norm(dim=1).cpu().tolist()}")


if __name__ == "__main__":
	main()

