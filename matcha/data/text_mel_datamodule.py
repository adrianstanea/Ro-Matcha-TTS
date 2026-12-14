import random
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from lightning import LightningDataModule
from torch.utils.data.dataloader import DataLoader

from matcha.data.word_features import SafetensorsWordFeatureStore, check_item, stack_word_features
from matcha.text import text_to_sequence
from matcha.utils.audio import mel_spectrogram
from matcha.utils.model import fix_len_compatibility, normalize
from matcha.utils.utils import intersperse
from ro_tts_data.contracts import read_manifest_rows


def parse_filelist(filelist_path, split_char="|"):
    with open(filelist_path, encoding="utf-8") as f:
        filepaths_and_text = [line.strip().split(split_char) for line in f]
    return filepaths_and_text


class TextMelDataModule(LightningDataModule):
    def __init__(  # pylint: disable=unused-argument
        self,
        name,
        train_filelist_path,
        valid_filelist_path,
        batch_size,
        num_workers,
        pin_memory,
        cleaners,
        add_blank,
        n_spks,
        n_fft,
        n_feats,
        sample_rate,
        hop_length,
        win_length,
        f_min,
        f_max,
        data_statistics,
        seed,
        load_durations,
        stress_mode=None,
        speaker_map=None,
        word_features=None,
        stress_labels=None,
        stress_labels_source=None,
        with_ids=False,
    ):
        """``speaker_map`` (R1-spk, manifests only): speaker -> id (``ro_tts_data.speakers.SpeakerMap.index``),
        passed by the engine path at instantiation, not set in the Hydra data config.

        ``word_features`` (H3.1 B1, manifests only): the validated ``data.word_features`` block
        (``matcha.engine_config.WordFeaturesData``); its ``train_shard``/``valid_shard`` are read by utterance id
        and must carry its ``cache_key``. None (every other arm) changes nothing.

        ``stress_labels`` (S2, research/26 A4 and A15; manifests only): the validated ``data.stress_labels`` block
        (``matcha.engine_config.StressLabelsData``, ``{sidecar, sha256}``). The sidecar is read once in ``setup``
        (its sha256 checked) and both datasets take their factorised stress ids from its word labels; every manifest
        utterance must be in it. ``stress_labels_source`` (``espeak_legacy``, tests and gates only) keeps espeak-ng's
        stress; it is validated by ``MatchaRunConfig`` and changes nothing here.

        ``with_ids`` (SPK base training only, manifests only; passed by the engine path like ``speaker_map``): each item
        carries its manifest ``id`` and the collate adds ``ids``, from which the adapter draws x_ref. False (every other
        arm and run) changes nothing."""
        super().__init__()

        # this line allows to access init params with 'self.hparams' attribute
        # also ensures init params will be stored in ckpt
        self.save_hyperparameters(logger=False)

    def setup(self, stage: str | None = None):  # pylint: disable=unused-argument
        """Load data. Set variables: `self.data_train`, `self.data_val`, `self.data_test`.

        This method is called by lightning with both `trainer.fit()` and `trainer.test()`, so be
        careful not to execute things like random split twice!
        """
        # load and split datasets only if not loaded already
        wf = self.hparams.word_features
        stores = (None, None)
        labels = None
        if self.hparams.stress_labels is not None:
            from ro_tts_frontend.s2_labels import StressLabelStore  # pylint: disable=import-outside-toplevel

            labels = StressLabelStore.load(self.hparams.stress_labels["sidecar"], self.hparams.stress_labels["sha256"])
        if wf is not None:
            stores = tuple(
                SafetensorsWordFeatureStore(wf[k], cache_key=wf["cache_key"]) for k in ("train_shard", "valid_shard")
            )

        self.trainset = TextMelDataset(  # pylint: disable=attribute-defined-outside-init
            self.hparams.train_filelist_path,
            self.hparams.n_spks,
            self.hparams.cleaners,
            self.hparams.add_blank,
            self.hparams.n_fft,
            self.hparams.n_feats,
            self.hparams.sample_rate,
            self.hparams.hop_length,
            self.hparams.win_length,
            self.hparams.f_min,
            self.hparams.f_max,
            self.hparams.data_statistics,
            self.hparams.seed,
            self.hparams.load_durations,
            stress_mode=self.hparams.stress_mode,
            speaker_ids=self.hparams.speaker_map,
            word_store=stores[0],
            stress_labels=labels,
            with_ids=self.hparams.with_ids,
        )
        self.validset = TextMelDataset(  # pylint: disable=attribute-defined-outside-init
            self.hparams.valid_filelist_path,
            self.hparams.n_spks,
            self.hparams.cleaners,
            self.hparams.add_blank,
            self.hparams.n_fft,
            self.hparams.n_feats,
            self.hparams.sample_rate,
            self.hparams.hop_length,
            self.hparams.win_length,
            self.hparams.f_min,
            self.hparams.f_max,
            self.hparams.data_statistics,
            self.hparams.seed,
            self.hparams.load_durations,
            stress_mode=self.hparams.stress_mode,
            speaker_ids=self.hparams.speaker_map,
            word_store=stores[1],
            stress_labels=labels,
            with_ids=self.hparams.with_ids,
        )

    def train_dataloader(self):
        if self.trainset.manifest:
            # Round 1-3: order depends only on (seed, epoch) and can resume mid-epoch; worker seeds
            # come from a private generator so iterator creation never moves the global RNG.
            from ro_tts_train import ResumableBatchSampler  # pylint: disable=import-outside-toplevel

            self.train_sampler = ResumableBatchSampler(
                len(self.trainset), self.hparams.batch_size, seed=self.hparams.seed or 0, drop_last=True
            )
            pos = getattr(self, "train_sampler_position", None)
            if pos:
                self.train_sampler.resume_at(pos["epoch"], pos["consumed"])
            return DataLoader(
                dataset=self.trainset,
                batch_sampler=self.train_sampler,
                num_workers=self.hparams.num_workers,
                pin_memory=self.hparams.pin_memory,
                collate_fn=TextMelBatchCollate(self.hparams.n_spks),
                generator=torch.Generator().manual_seed(self.hparams.seed or 0),
            )
        return DataLoader(
            dataset=self.trainset,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=True,
            collate_fn=TextMelBatchCollate(self.hparams.n_spks),
            drop_last=True,  # Add this line to drop the last incomplete batch
        )

    def val_dataloader(self):
        return DataLoader(
            dataset=self.validset,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            collate_fn=TextMelBatchCollate(self.hparams.n_spks),
            drop_last=True,
        )

    def teardown(self, stage: str | None = None):
        """Clean up after fit or test."""
        pass  # pylint: disable=unnecessary-pass

    def state_dict(self):
        """Extra things to save to checkpoint."""
        return {}

    def load_state_dict(self, state_dict: dict[str, Any]):
        """Things to do when loading checkpoint."""
        pass  # pylint: disable=unnecessary-pass


class TextMelDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        filelist_path,
        n_spks,
        cleaners,
        add_blank=True,
        n_fft=1024,
        n_mels=80,
        sample_rate=22050,
        hop_length=256,
        win_length=1024,
        f_min=0.0,
        f_max=8000,
        data_parameters=None,
        seed=None,
        load_durations=False,
        stress_mode=None,
        speaker_ids=None,
        word_store=None,
        stress_labels=None,
        with_ids=False,
    ):
        # S2 (research/26 A4 and A15): `stress_labels` (ro_tts_frontend.s2_labels.StressLabelStore) gives each
        # manifest row's factorised stress ids (0-3, 3 unknown) from its A4′ word labels (tokens unchanged); every row
        # must be in it. None: espeak-ng's.
        # H3.1 B1: `word_store` (matcha.data.word_features.WordFeatureStore) gives each manifest row's contextual
        # word features and per-token word index by the row's `id`; None (every other arm) changes nothing.
        if word_store is not None and not str(filelist_path).endswith(".jsonl"):
            raise ValueError("word features are keyed by utterance id: they need a .jsonl manifest")
        self.word_store = word_store
        # Round 1-3: a `.jsonl` manifest (packages/ro_tts_data) carries frozen phonemes from the shared
        # frontend (packages/ro_tts_frontend); `stress_mode` is none | factorised | marks. Legacy
        # `path|text` filelists keep the original cleaner path.
        # R1-spk: with n_spks > 1 a manifest's `speaker` column is mapped through `speaker_ids`
        # (speaker -> id, ro_tts_data.speakers.SpeakerMap.index); an unknown speaker is refused here.
        self.manifest = str(filelist_path).endswith(".jsonl")
        if self.manifest:
            if (n_spks > 1) != (speaker_ids is not None):
                raise ValueError(f"manifest datasets need speaker ids exactly when n_spks > 1 (n_spks={n_spks})")
            # A6: rows validated by the shared manifest contract (a bad row is refused, naming <path>:<line>);
            # exclude_unset keeps each dict key-identical to the JSON line (optional keys left out stay out).
            self.filepaths_and_text = [
                r.model_dump(exclude_unset=True) for r in read_manifest_rows(Path(filelist_path))
            ]
            self.stress_mode = stress_mode or "none"
            if speaker_ids is not None:
                unknown = {row["speaker"] for row in self.filepaths_and_text} - speaker_ids.keys()
                if unknown:
                    raise ValueError(f"{len(unknown)} speaker(s) of {filelist_path} are not in the speaker map")
        else:
            self.filepaths_and_text = parse_filelist(filelist_path)
            self.stress_mode = None
        if stress_labels is not None:
            if not self.manifest or self.stress_mode != "factorised":
                raise ValueError("A4′ stress labels need a .jsonl manifest and stress_mode factorised")
            stress_labels.check_manifest(self.filepaths_and_text)  # a missing utterance raises here
        self.stress_labels = stress_labels
        # SPK: `with_ids` adds each manifest row's `id` to its item (the collate then adds `ids`); manifests only.
        if with_ids and not self.manifest:
            raise ValueError("utterance ids need a .jsonl manifest")
        self.with_ids = with_ids
        self.n_spks = n_spks
        self.speaker_ids = speaker_ids
        self.cleaners = cleaners
        self.add_blank = add_blank
        self.n_fft = n_fft
        self.n_mels = n_mels
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.win_length = win_length
        self.f_min = f_min
        self.f_max = f_max
        self.load_durations = load_durations

        if data_parameters is not None:
            self.data_parameters = data_parameters
        else:
            self.data_parameters = {"mel_mean": 0, "mel_std": 1}
        # A6: a private generator per dataset, still keyed on data.seed: the same permutation as
        # random.seed(seed); random.shuffle(...), without reseeding the global RNG.
        random.Random(seed).shuffle(self.filepaths_and_text)

    def get_datapoint(self, filepath_and_text):
        if self.manifest:
            from ro_tts_frontend import encode  # pylint: disable=import-outside-toplevel

            row = filepath_and_text
            if self.stress_labels is not None:
                enc = self.stress_labels.encode(
                    row["id"], row["phonemes"], row["text"], add_blank=self.add_blank, blank_id=0
                )
            else:
                enc = encode(
                    row["phonemes"], row["text"], stress_mode=self.stress_mode, add_blank=self.add_blank, blank_id=0
                )
            text = torch.IntTensor(enc.tokens)
            point = {
                "x": text,
                "y": self.get_mel(row["audio"]),
                "spk": self.speaker_ids[row["speaker"]] if self.speaker_ids is not None else None,
                "filepath": row["audio"],
                "x_text": enc.phonemes,
                "durations": self.get_durations(row["audio"], text) if self.load_durations else None,
                "stress": torch.LongTensor(enc.stress),
            }
            if self.with_ids:
                point["id"] = row["id"]
            if self.word_store is not None:
                feats, idx = self.word_store.get(row["id"])
                check_item(row["id"], feats, idx, self.word_store.dim, n_tokens=len(enc.tokens))
                point["word_feats"], point["word_idx"] = feats, idx
            return point
        if self.n_spks > 1:
            filepath, spk, text = (
                filepath_and_text[0],
                int(filepath_and_text[1]),
                filepath_and_text[2],
            )
        else:
            filepath, text = filepath_and_text[0], filepath_and_text[1]
            spk = None

        text, cleaned_text = self.get_text(text, add_blank=self.add_blank)
        mel = self.get_mel(filepath)

        durations = self.get_durations(filepath, text) if self.load_durations else None

        return {"x": text, "y": mel, "spk": spk, "filepath": filepath, "x_text": cleaned_text, "durations": durations}

    def get_durations(self, filepath, text):
        filepath = Path(filepath)
        data_dir, name = filepath.parent.parent, filepath.stem

        try:
            dur_loc = data_dir / "durations" / f"{name}.npy"
            durs = torch.from_numpy(np.load(dur_loc).astype(int))

        except FileNotFoundError as e:
            raise FileNotFoundError(
                f"Tried loading the durations but durations didn't exist at {dur_loc}, make sure you've generate the "
                "durations first using: python matcha/utils/get_durations_from_trained_model.py \n"
            ) from e

        assert len(durs) == len(text), f"Length of durations {len(durs)} and text {len(text)} do not match"

        return durs

    def get_mel(self, filepath):
        # soundfile instead of torchaudio.load: same float32, channels-first output, and the NGC
        # PyTorch image has no torchaudio build matching its torch.
        audio, sr = sf.read(filepath, dtype="float32", always_2d=True)
        audio = torch.from_numpy(audio.T.copy())
        assert sr == self.sample_rate
        mel = mel_spectrogram(
            audio,
            self.n_fft,
            self.n_mels,
            self.sample_rate,
            self.hop_length,
            self.win_length,
            self.f_min,
            self.f_max,
            center=False,
        ).squeeze()
        mel = normalize(mel, self.data_parameters["mel_mean"], self.data_parameters["mel_std"])
        return mel

    def get_text(self, text, add_blank=True):
        text_norm, cleaned_text = text_to_sequence(text, self.cleaners)
        if self.add_blank:
            text_norm = intersperse(text_norm, 0)
        text_norm = torch.IntTensor(text_norm)
        return text_norm, cleaned_text

    def __getitem__(self, index):
        datapoint = self.get_datapoint(self.filepaths_and_text[index])
        return datapoint

    def __len__(self):
        return len(self.filepaths_and_text)


class TextMelBatchCollate:
    def __init__(self, n_spks):
        self.n_spks = n_spks

    def __call__(self, batch):
        B = len(batch)
        y_max_length = max([item["y"].shape[-1] for item in batch])  # pylint: disable=consider-using-generator
        y_max_length = fix_len_compatibility(y_max_length)
        x_max_length = max([item["x"].shape[-1] for item in batch])  # pylint: disable=consider-using-generator
        n_feats = batch[0]["y"].shape[-2]

        y = torch.zeros((B, n_feats, y_max_length), dtype=torch.float32)
        x = torch.zeros((B, x_max_length), dtype=torch.long)
        durations = torch.zeros((B, x_max_length), dtype=torch.long)
        has_stress = batch[0].get("stress") is not None
        stress = torch.zeros((B, x_max_length), dtype=torch.long) if has_stress else None

        y_lengths, x_lengths = [], []
        spks = []
        filepaths, x_texts = [], []
        for i, item in enumerate(batch):
            y_, x_ = item["y"], item["x"]
            y_lengths.append(y_.shape[-1])
            x_lengths.append(x_.shape[-1])
            y[i, :, : y_.shape[-1]] = y_
            x[i, : x_.shape[-1]] = x_
            spks.append(item["spk"])
            filepaths.append(item["filepath"])
            x_texts.append(item["x_text"])
            if has_stress:
                stress[i, : item["stress"].shape[-1]] = item["stress"]
            if item["durations"] is not None:
                durations[i, : item["durations"].shape[-1]] = item["durations"]

        y_lengths = torch.tensor(y_lengths, dtype=torch.long)
        x_lengths = torch.tensor(x_lengths, dtype=torch.long)
        spks = torch.tensor(spks, dtype=torch.long) if self.n_spks > 1 else None

        return (
            {
                "x": x,
                "x_lengths": x_lengths,
                "y": y,
                "y_lengths": y_lengths,
                "spks": spks,
                "filepaths": filepaths,
                "x_texts": x_texts,
                "durations": durations if not torch.eq(durations, 0).all() else None,
                "stress": stress,
            }
            | self._word_features(batch, x_max_length)
            | self._ids(batch)
        )

    @staticmethod
    def _ids(batch) -> dict:
        """SPK: ``ids``, the items' manifest ids in batch order, when the dataset carries them; else no key."""
        return {"ids": [it["id"] for it in batch]} if "id" in batch[0] else {}

    @staticmethod
    def _word_features(batch, x_max_length) -> dict:
        """H3.1 B1: ``word_feats`` (B, W_max + 1, dim) with the zero "no word" row 0 and ``word_idx`` (B, T_max)
        padded with 0 (``stack_word_features``); no keys for items without features (every other arm)."""
        if batch[0].get("word_feats") is None:
            return {}
        word_feats, word_idx = stack_word_features([(it["word_feats"], it["word_idx"]) for it in batch], x_max_length)
        return {"word_feats": word_feats, "word_idx": word_idx}
