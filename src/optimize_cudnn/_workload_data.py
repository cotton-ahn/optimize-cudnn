"""Prepare reproducible benchmark splits and cache image resizing on disk."""

from __future__ import annotations

import errno
import hashlib
import os
import shutil
import tempfile
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from PIL import Image, __version__ as pillow_version
from torch.utils.data import Dataset, Subset

_IMAGE_CACHE_VERSION = "2"
_WIKITEXT_BASE_URL = (
    "https://raw.githubusercontent.com/pytorch/examples/acc295dc7b90714f1bf47f06004fc19a7fe235c4"
    "/word_language_model/data/wikitext-2"
)
_WIKITEXT_SHA256 = {
    "train": "9e9fa1ad55b1c2c95b08e37dd8e653f638fac2c6de904b79e813611eefbc985f",
    "test": "d790b833ef8cf03a90db7bf1271b7520b83c45ce07ba3c1a9699df81e239eca0",
}
# Official Oxford-IIIT Pet split lists. A local subset remains usable for
# screening even when no explicit sample limit was supplied.
_OXFORD_SHA256 = {
    "trainval": "408f3f609481b939c94634169e6413414b733a3faeba440cbdcc5c02142eebdc",
    "test": "a5454003774ffe01f4f322756d3ba5495bae21cb30bb217ab285dbfa2bef245c",
}
_VOCAB_SIZE = 4096
_UNKNOWN, _EOS = "<unk>", "<eos>"

Sample = tuple[Image.Image, Image.Image | int]


def complete_splits(task: str, data_dir: Path) -> bool:
    """Check whether local split definitions correspond to the benchmark."""
    if task == "classification":
        # CIFAR100 verifies the official files before preparing a fixed-size split.
        return True
    if task == "segmentation":
        root = _oxford_root(data_dir) / "annotations"
        expected = _OXFORD_SHA256
        pattern = "{}.txt"
    else:
        root = _wikitext_root(data_dir)
        expected = _WIKITEXT_SHA256
        pattern = "wiki.{}.tokens"
    return all(
        hashlib.sha256((root / pattern.format(split)).read_bytes()).hexdigest() == checksum
        for split, checksum in expected.items()
    )


def _subset_indices(length: int, limit: int | None, seed: int) -> np.ndarray:
    if length < 1:
        raise ValueError("A benchmark data split must contain at least one sample.")
    if limit is None or limit >= length:
        return np.arange(length)
    return np.sort(np.random.default_rng(seed).choice(length, size=limit, replace=False))


def _source_signature(paths: Iterable[Path]) -> bytes:
    digest = hashlib.sha256()
    for path in paths:
        stat = path.stat()
        digest.update(os.fsencode(path.resolve()))
        digest.update(f"\0{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    return digest.digest()


class CachedImages(Dataset):
    """Read only the samples the current batch needs from a preprocessed split."""

    def __init__(
        self, path: Path, label: str, fingerprint: str, count: int, segmentation: bool
    ) -> None:
        self.path = path
        self.label = label
        self.fingerprint = fingerprint
        self.count = count
        self.segmentation = segmentation
        self.images = None
        self.targets = None

    def __len__(self) -> int:
        return self.count

    def __getstate__(self) -> dict:
        # A spawned DataLoader worker can reopen the same files directly.
        return {**self.__dict__, "images": None, "targets": None}

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor | int]:
        if self.images is None or self.targets is None:
            self.images = np.load(self.path / "images.npy", mmap_mode="r", allow_pickle=False)
            self.targets = np.load(self.path / "targets.npy", mmap_mode="r", allow_pickle=False)
        image = torch.from_numpy(self.images[index].copy()).float()
        image.div_(127.5).sub_(1)
        target = self.targets[index]
        if self.segmentation:
            return image, torch.from_numpy(target.astype(np.int64))
        return image, int(target)


def _reserve_file(path: Path) -> None:
    if not hasattr(os, "posix_fallocate"):
        return
    with path.open("r+b") as file:
        try:
            os.posix_fallocate(file.fileno(), 0, path.stat().st_size)
        except OSError as error:
            if error.errno not in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL):
                raise


def _prepare_image_split(
    cache_dir: Path,
    label: str,
    shape: tuple[int, int],
    indices: np.ndarray,
    source_files: Iterable[Path],
    samples: Callable[[], Iterator[Sample]],
    segmentation: bool = False,
) -> CachedImages:
    height, width = shape
    count = len(indices)
    digest = hashlib.sha256(_source_signature(source_files))
    digest.update(f"{_IMAGE_CACHE_VERSION}:{pillow_version}:{label}:{height}:{width}".encode())
    digest.update(indices.astype("<i8", copy=False).tobytes())
    directory = f"{label}-{height}x{width}-{digest.hexdigest()[:20]}"
    path = cache_dir / directory
    image_shape = (count, 3, height, width)
    mask_shape = (count, height, width) if segmentation else (count,)
    cache_dir.mkdir(parents=True, exist_ok=True)
    # This also serializes free-space reservation when multiple matrix workers
    # share a cache directory.
    with FileLock(str(cache_dir / ".prepare.lock")):
        if path.is_dir():
            try:
                fingerprint = (path / "sha256").read_text(encoding="ascii").strip()
                for filename, expected in (("images.npy", image_shape), ("targets.npy", mask_shape)):
                    array = np.load(path / filename, mmap_mode="r", allow_pickle=False)
                    if array.shape != expected or array.dtype != np.uint8:
                        raise ValueError(f"Invalid array in {filename}.")
                if len(fingerprint) != 64 or len(bytes.fromhex(fingerprint)) != 32:
                    raise ValueError("Invalid content fingerprint.")
            except (OSError, ValueError) as error:
                raise RuntimeError(f"Invalid prepared split at {path}. Choose another cache directory.") from error
            return CachedImages(path, label, fingerprint, count, segmentation)
        required = count * (3 * height * width + (height * width if segmentation else 1)) + 4096
        if shutil.disk_usage(cache_dir).free < required:
            raise OSError(
                f"{cache_dir} needs at least {required} free bytes for {label} at {height}x{width}. "
                "Set a different cache directory or reduce the sample limit."
            )
        with tempfile.TemporaryDirectory(prefix=".prepare-", dir=cache_dir) as tmp:
            temporary = Path(tmp)
            images = np.lib.format.open_memmap(
                temporary / "images.npy", mode="w+", dtype=np.uint8, shape=image_shape
            )
            targets = np.lib.format.open_memmap(
                temporary / "targets.npy", mode="w+", dtype=np.uint8, shape=mask_shape
            )
            _reserve_file(temporary / "images.npy")
            _reserve_file(temporary / "targets.npy")
            content = hashlib.sha256(f"{label}:{height}:{width}:{count}".encode())
            written = 0
            for index, (image, target) in enumerate(samples()):
                image = image.convert("RGB")
                if image.size != (width, height):
                    image = image.resize((width, height), Image.Resampling.BILINEAR)
                pixels = np.asarray(image)
                content.update(pixels)
                images[index] = pixels.transpose(2, 0, 1)
                if segmentation:
                    if not isinstance(target, Image.Image):
                        raise TypeError("A segmentation sample must provide a PIL trimap.")
                    if target.size != (width, height):
                        target = target.resize((width, height), Image.Resampling.NEAREST)
                    trimap = np.asarray(target)
                    mask = np.full((height, width), 255, dtype=np.uint8)
                    mask[trimap == 1] = 1
                    mask[trimap == 2] = 0
                    targets[index] = mask
                    content.update(mask)
                else:
                    targets[index] = target
                    content.update(bytes((target,)))
                written += 1
            if written != count:
                raise RuntimeError(f"{label} yielded {written} samples, expected {count}.")
            images.flush()
            targets.flush()
            del images, targets
            fingerprint = content.hexdigest()
            (temporary / "sha256").write_text(fingerprint + "\n", encoding="ascii")
            # Moving the completed directory publishes the pair together.
            temporary.rename(path)
    return CachedImages(path, label, fingerprint, count, segmentation)


def _cifar_splits(
    data_dir: Path, cache_dir: Path, shape: tuple[int, int], seed: int,
    train_limit: int | None, eval_limit: int | None, download: bool,
) -> tuple[CachedImages, CachedImages]:
    from torchvision.datasets import CIFAR100

    raw = data_dir / "cifar-100-python"
    raw_files = tuple(raw / name for name in ("train", "test", "meta"))
    if not all(path.is_file() for path in raw_files):
        if not download:
            raise FileNotFoundError(f"Expected CIFAR-100 train, test, and meta files in {raw}.")
        data_dir.mkdir(parents=True, exist_ok=True)
        with FileLock(str(data_dir / ".cifar100-download.lock")):
            if not all(path.is_file() for path in raw_files):
                CIFAR100(str(data_dir), train=True, download=True)

    def prepare(train: bool, limit: int | None) -> CachedImages:
        split = "train" if train else "test"
        indices = _subset_indices(50_000 if train else 10_000, limit, seed)

        def samples() -> Iterator[Sample]:
            dataset = CIFAR100(str(data_dir), train=train)
            for index in indices:
                yield dataset[int(index)]

        return _prepare_image_split(
            cache_dir, f"cifar100-{split}", shape, indices, raw_files, samples
        )

    return prepare(True, train_limit), prepare(False, eval_limit)


def _oxford_root(data_dir: Path) -> Path:
    return data_dir if (data_dir / "annotations" / "trainval.txt").is_file() else data_dir / "oxford-iiit-pet"


def _oxford_splits(
    data_dir: Path, cache_dir: Path, shape: tuple[int, int], seed: int,
    train_limit: int | None, eval_limit: int | None, download: bool,
) -> tuple[CachedImages, CachedImages]:
    raw = _oxford_root(data_dir)
    split_files = tuple(raw / "annotations" / f"{split}.txt" for split in ("trainval", "test"))
    if not all(path.is_file() for path in split_files):
        if not download or raw == data_dir:
            raise FileNotFoundError(f"Expected Oxford-IIIT Pet images and annotations in {raw}.")
        from torchvision.datasets import OxfordIIITPet

        data_dir.mkdir(parents=True, exist_ok=True)
        with FileLock(str(data_dir / ".oxford-pet-download.lock")):
            if not all(path.is_file() for path in split_files):
                OxfordIIITPet(str(data_dir), split="trainval", target_types="segmentation", download=True)

    def identifiers(split_file: Path) -> list[str]:
        rows = split_file.read_text(encoding="utf-8").splitlines()
        ids = [row.split()[0] for row in rows if row.strip() and not row.lstrip().startswith("#")]
        if any(Path(image_id).name != image_id or image_id in (".", "..") for image_id in ids):
            raise ValueError(f"Invalid Oxford-IIIT Pet sample name in {split_file}.")
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate Oxford-IIIT Pet sample in {split_file}.")
        return ids

    train_ids, test_ids = map(identifiers, split_files)
    if not set(train_ids).isdisjoint(test_ids):
        raise ValueError("Oxford-IIIT Pet trainval and test sets overlap.")

    def prepare(split_file: Path, ids: list[str], limit: int | None) -> CachedImages:
        indices = _subset_indices(len(ids), limit, seed)
        files = [
            (raw / "images" / f"{ids[index]}.jpg", raw / "annotations" / "trimaps" / f"{ids[index]}.png")
            for index in indices
        ]

        def samples() -> Iterator[Sample]:
            for image_path, mask_path in files:
                with Image.open(image_path) as image, Image.open(mask_path) as target:
                    yield image, target

        source_files = (split_file, *(file for pair in files for file in pair))
        return _prepare_image_split(
            cache_dir, f"oxford-pet-{split_file.stem}", shape, indices, source_files, samples, True
        )

    return prepare(split_files[0], train_ids, train_limit), prepare(split_files[1], test_ids, eval_limit)


def image_splits(
    task: str, data_dir: Path, cache_dir: Path, shape: tuple[int, int], seed: int,
    train_limit: int | None, eval_limit: int | None, download: bool,
) -> tuple[CachedImages, CachedImages]:
    prepare = _oxford_splits if task == "segmentation" else _cifar_splits
    return prepare(data_dir, cache_dir, shape, seed, train_limit, eval_limit, download)


def _download_wikitext(data_dir: Path) -> None:
    destination = data_dir / "wikitext-2"
    destination.mkdir(parents=True, exist_ok=True)
    with FileLock(str(data_dir / ".wikitext2-download.lock")):
        with tempfile.TemporaryDirectory(prefix=".download-", dir=destination) as tmp:
            temporary = Path(tmp)
            for split, expected in _WIKITEXT_SHA256.items():
                filename = f"wiki.{split}.tokens"
                if (destination / filename).is_file():
                    continue
                source = f"{_WIKITEXT_BASE_URL}/{split}.txt"
                output = temporary / filename
                with urllib.request.urlopen(source, timeout=60) as response, output.open("wb") as file:
                    shutil.copyfileobj(response, file)
                if hashlib.sha256(output.read_bytes()).hexdigest() != expected:
                    raise ValueError(f"WikiText-2 {split} download did not match its pinned SHA-256.")
                output.replace(destination / filename)


def _words(path: Path) -> Iterator[str]:
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            if line.strip():
                yield from line.split()
                yield _EOS


class NextTokens(Dataset):
    def __init__(self, tokens: torch.Tensor, sequence_length: int) -> None:
        self.tokens = tokens
        self.sequence_length = sequence_length

    def __len__(self) -> int:
        return max(0, (len(self.tokens) - 1) // self.sequence_length)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = index * self.sequence_length
        stop = start + self.sequence_length
        return self.tokens[start:stop], self.tokens[start + 1:stop + 1]


def _wikitext_root(data_dir: Path) -> Path:
    return data_dir if (data_dir / "wiki.train.tokens").is_file() else data_dir / "wikitext-2"


def language_splits(
    data_dir: Path, sequence_length: int, seed: int, train_limit: int | None,
    eval_limit: int | None, download: bool,
) -> tuple[Dataset, Dataset, int, str]:
    raw = _wikitext_root(data_dir)
    train_file, eval_file = (raw / f"wiki.{split}.tokens" for split in ("train", "test"))
    if not (train_file.is_file() and eval_file.is_file()):
        if not download or raw == data_dir:
            raise FileNotFoundError(f"Expected wiki.train.tokens and wiki.test.tokens in {raw}.")
        _download_wikitext(data_dir)

    if train_file.stat().st_size == eval_file.stat().st_size and train_file.read_bytes() == eval_file.read_bytes():
        raise ValueError("WikiText-2 train and test files are identical.")
    counts = Counter(_words(train_file))
    frequent = sorted(
        (word for word in counts if word not in (_UNKNOWN, _EOS)),
        key=lambda word: (-counts[word], word),
    )[: _VOCAB_SIZE - 2]
    vocabulary = {word: index for index, word in enumerate((_UNKNOWN, _EOS, *frequent))}
    content = hashlib.sha256(f"wikitext2-word4096-v1:{sequence_length}\0".encode())
    content.update("\n".join(vocabulary).encode())

    def prepare(file: Path, limit: int | None) -> Dataset:
        token_ids = np.fromiter((vocabulary.get(word, 0) for word in _words(file)), dtype=np.int64)
        dataset = NextTokens(torch.from_numpy(token_ids), sequence_length)
        if len(dataset) == 0:
            raise ValueError(f"{file} lacks enough tokens for sequence length {sequence_length}.")
        content.update(f"\0{len(token_ids)}\0".encode())
        content.update(token_ids.astype("<i8", copy=False))
        if limit is None or limit >= len(dataset):
            return dataset
        indices = _subset_indices(len(dataset), limit, seed)
        content.update(f":{len(indices)}:".encode())
        content.update(indices.astype("<i8", copy=False))
        return Subset(dataset, indices)

    train = prepare(train_file, train_limit)
    evaluation = prepare(eval_file, eval_limit)
    return train, evaluation, len(vocabulary), f"wikitext2-word4096-train-test:{content.hexdigest()}"
