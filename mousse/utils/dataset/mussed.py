from pathlib import Path

import torch
import torchaudio
import torch.nn.functional as F
from torch.utils.data import Dataset

from mousse.configs import config


_LOCAL_SCP_BASE = str(Path(__file__).resolve().parent / "scp")
_SPLIT_PREFIXES = {"train": "tr", "dev": "cv", "test": "tt"}


def _read_manifest(path, audio_root):
    return [
        str(Path(audio_root) / line.strip())
        for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _load_mono(source):
    wav, sr = torchaudio.load(source)
    if sr != config.audio.sample_rate:
        wav = torchaudio.functional.resample(wav, sr, config.audio.sample_rate)
    return wav.mean(0, keepdim=True)


class MussedDataset(Dataset):
    def __init__(
        self,
        cache_path: str,
        n_src: int = 2,
        subset: str = "test",
        mode: str = "min",
        collate_fn=None,
        scp_base_dir: str = _LOCAL_SCP_BASE,
        audio_root: str = ".",
    ):
        self.n_src = n_src
        self.processor = collate_fn
        self.visual = False
        folder_name = f"{n_src}spk"

        if subset not in _SPLIT_PREFIXES:
            raise ValueError(f"Unknown dataset subset: {subset!r}")
        prefix = _SPLIT_PREFIXES[subset]

        self.scp_dir = Path(scp_base_dir) / folder_name

        mix_scp_path = self.scp_dir / f"{prefix}_mix_clean.scp"
        print(f"[DATA] Loading mixture manifest: {mix_scp_path}")
        self.mix_lines = _read_manifest(mix_scp_path, audio_root)
        self.src_scp_lists = [
            _read_manifest(self.scp_dir / f"{prefix}_s{i}.scp", audio_root)
            for i in range(1, n_src + 1)
        ]

        self.total_samples = len(self.mix_lines)
        if not self.total_samples or any(len(paths) != self.total_samples for paths in self.src_scp_lists):
            raise ValueError(f"Expected matching nonempty {subset} mixture and source manifests in {self.scp_dir}")

        print(f"[DATA] {self.total_samples} samples (n_src={n_src}, subset={subset})")

    def __len__(self):
        return self.total_samples

    def __getitem__(self, idx):
        mix_path = self.mix_lines[idx]
        source_paths = [paths[idx] for paths in self.src_scp_lists]
        wav = _load_mono(mix_path)
        mix_len = wav.shape[-1]
        synced = []
        for path in source_paths:
            source = _load_mono(path)[..., :mix_len]
            synced.append(F.pad(source, (0, mix_len - source.shape[-1])))

        return {
            "wav": wav,
            "targets": torch.cat(synced, dim=0),
            "n_src": self.n_src,
            "mix_path": mix_path,
            "src_paths": source_paths,
        }

    def _do_spectogram(self, src):
        from mousse.utils.audio import spectogram
        return spectogram(
            src,
            config.audio.n_fft,
            config.audio.n_mels,
            config.audio.hop_size,
            config.audio.win_size,
            config.audio.mel_norm,
            config.audio.mel_scale,
            config.audio.sample_rate,
        )

    def collate(self, batch):
        batch = [b for b in batch if b is not None]
        if not batch:
            return None

        max_frames = 0
        mix_list, tgt_list = [], []

        for item in batch:
            mix_wav = item["wav"]        # [1, T]
            mix_spec = self._do_spectogram(mix_wav).squeeze(0).transpose(-1, -2)  # [F, n_mels]

            tgt_specs = [
                self._do_spectogram(source.unsqueeze(0)).squeeze(0).transpose(-1, -2)
                for source in item["targets"]
            ]
            tgt_list.append(torch.cat(tgt_specs, dim=0))

            repeated_mix = mix_spec.repeat(self.n_src, 1)          # [n_src*F, n_mels]

            max_frames = max(max_frames, repeated_mix.shape[0])
            mix_list.append(repeated_mix)

        def stack_and_pad(items):
            return torch.stack([F.pad(item, (0, 0, 0, max_frames - item.shape[0])) for item in items])

        mix_tensor = stack_and_pad(mix_list)
        tgt_tensor = stack_and_pad(tgt_list)
        mix_paths = [item.get("mix_path", "") for item in batch]
        src_paths = [item.get("src_paths", []) for item in batch]

        return mix_tensor, tgt_tensor, mix_paths, src_paths
