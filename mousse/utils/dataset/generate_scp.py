"""Build MuSSeD SCP manifests from local WAV paths and metadata."""

import argparse
import json
from pathlib import Path


SPLIT_PREFIXES = {"train": "tr", "dev": "cv", "test": "tt"}


def _mixture_paths(audio_root, split, group, mix_manifest):
    if mix_manifest is None:
        raw_dir = audio_root / split / group / "raw"
        return [path.relative_to(audio_root) for path in sorted(raw_dir.glob("*.wav"))]

    paths = []
    for line in mix_manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        path = Path(line.strip())
        if path.is_absolute():
            path = path.relative_to(audio_root)
        if ".." in path.parts:
            raise ValueError(f"Mixture path leaves the audio root in {mix_manifest}: {path}")
        paths.append(path)
    return paths


def _group_manifests(audio_root, metadata_root, split, group, n_src, prefix, mix_scp_dir):
    mix_name = f"{prefix}_mix_clean.scp"
    mix_manifest = mix_scp_dir / group / mix_name if mix_scp_dir is not None else None
    mixtures = _mixture_paths(audio_root, split, group, mix_manifest)
    if not mixtures:
        raise ValueError(f"No mixture WAVs listed for {split}/{group}")

    metadata_dir = metadata_root / split / group / "metadata"
    if not metadata_dir.is_dir():
        metadata_dir = metadata_root / group / "metadata" / split

    sources = [[] for _ in range(n_src)]
    for mixture in mixtures:
        if not (audio_root / mixture).is_file():
            raise FileNotFoundError(f"Mixture WAV is missing: {mixture}")
        meta_path = metadata_dir / f"{mixture.stem}.json"
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        speakers = metadata.get("speakers", [])
        if (metadata.get("mixture_id") != mixture.stem
                or metadata.get("speaker_count") != n_src or len(speakers) != n_src):
            raise ValueError(f"Metadata does not match {split}/{group}/{mixture.stem}")
        for column, speaker in zip(sources, speakers):
            wav_path = Path(speaker["wav_path"])
            if wav_path.is_absolute() or ".." in wav_path.parts:
                raise ValueError(f"Expected a split-relative wav_path in {meta_path}")
            source = Path(split) / wav_path
            if not (audio_root / source).is_file():
                raise FileNotFoundError(f"Source WAV is missing: {source} (mixture {mixture.stem})")
            column.append(source)

    return {mix_name: mixtures, **{f"{prefix}_s{i}.scp": paths for i, paths in enumerate(sources, 1)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-root", type=Path, required=True,
                        help="Local root containing the train, dev and test WAV directories")
    parser.add_argument("--metadata-root", type=Path,
                        help="Root containing the metadata JSONs (default: --audio-root)")
    parser.add_argument("--mix-scp-dir", type=Path,
                        help="Existing mixture manifest root to preserve its row order")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for the generated SCP files")
    args = parser.parse_args()
    audio_root = args.audio_root.resolve()
    metadata_root = args.metadata_root or audio_root

    manifests = {}
    try:
        for n_src in (2, 3, 4):
            group = f"{n_src}spk"
            for split, prefix in SPLIT_PREFIXES.items():
                files = _group_manifests(audio_root, metadata_root, split, group, n_src, prefix, args.mix_scp_dir)
                manifests.update({args.out_dir / group / name: paths for name, paths in files.items()})
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Could not generate SCP manifests: {exc}\n")

    for manifest, paths in manifests.items():
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text("".join(f"{path.as_posix()}\n" for path in paths), encoding="utf-8")
    print(f"Wrote {len(manifests)} SCP manifests to {args.out_dir}")


if __name__ == "__main__":
    main()
