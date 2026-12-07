"""Matcha-TTS synthesis backend for ``ro_tts_infer`` (M4b; the ``SynthBackend`` protocol of ro_tts_infer 0858e58).

``load`` reads a contract-tier export (``ro_tts.export/1``, written by ``ro_tts_train.Engine`` with
:meth:`matcha.adapter.MatchaAdapter.export_state`) and rebuilds the model through the fork's own
``MatchaRunConfig`` and adapter (Hydra instantiation, as training does), ``strict=True``, in eval mode.
``synthesise`` runs one item at a time:

- text: ``ro_tts_frontend.normalize`` -> ``RomanianPhonemizer`` -> ``encode(stress_mode, add_blank, blank_id=0)``,
  exactly the manifest phonemes (``ro_tts_data.manifest``) and ``TextMelDataset.get_datapoint`` that training
  used;
- S2 stress (``factorised``): an export trained on A4′ labels (research/26 A4 and A15; ``frontend.stress_labeller``)
  gets its stress ids (0-3, 3 unknown) from the A4′ labeller run on the item text
  (``ro_tts_frontend.s2_labels.encode_labelled``), as the training data path took them from the sidecar; the tokens
  are ``encode``'s. New text has no sidecar row, so the backend needs the labeller itself (RoLEX only, no tagger):
  ``MatchaBackend(stress_labeller=StressLabeller(RoLex, phonemizer=RomanianPhonemizer()))`` (the pattern of the
  word-feature source below), and ``load`` refuses such an export without one, with one whose header differs from
  the export's (labeller id, rule, RoLEX sha256, espeak-ng version, a4p-words, ro_canon, frontend), or whose 4
  stress ids don't fit the model's ``n_stress``. An export without ``stress_labeller`` (the tests'
  ``espeak_legacy`` hatch) keeps espeak-ng's marks split off by ``split_stress`` and refuses a labeller. Such a
  hatch export (its config sets ``data.stress_labels_source``) is refused unless the backend is built with
  ``MatchaBackend(allow_legacy_stress=True)``, for tests and gates only: no evaluation may score a model trained on
  espeak-ng's stress as an S2 model. Interface gap: ``ro_tts_infer``'s ``Export`` doesn't carry
  ``frontend.stress_labeller``, so ``load`` reads it from the export file itself (memory-mapped);
- S5 stress (an export whose config sets ``model.dp_stress``, research/35 §2): the stress ids come from exactly the
  S2 sources (the A4′ labeller, the oracle on override targets, or the hatch's espeak-ng marks with
  ``allow_legacy_stress``) and go to the duration predictor only: ``MatchaTTS`` routes them there and gives the
  encoder none. An S5 item without one stress id per token is refused (ValueError), and the model itself refuses an
  S5 forward without ids. Every other export's call is unchanged;
- H2.1 oracle stress (``SynthItem.stress_override``): the phonemes go through
  ``ro_tts_frontend.oracle.stress_override_phonemes`` before ``encode``, which moves the target words' primary
  marks (``marks``: the ˈ tokens move; ``factorised``: the stress ids move) and refuses an item it can't place,
  and any override on a ``none`` export. Without an override the phonemes are passed through untouched. On an
  A4′-labelled export the target words keep the oracle's stress and every other word gets its label (an ambiguous
  or OOV non-target word gets the unknown id);
- per-item refusals: an item whose speaker the export lacks (a foreign or out-of-range ``speaker_id``, an
  unknown ``speaker`` code, a code that disagrees with ``speaker_id``, any speaker on a single-speaker export)
  or whose stress override the oracle refuses (``StressOverrideRefused``) raises
  ``ro_tts_infer.backend.ItemRefused``, which ``run_request`` records under ``refused`` before carrying on
  with the next item. Each item is validated in full (speaker row, encoding) before it is synthesised, so a
  refused item leaves no output; for a list, the items before it have already been yielded. Anything else
  (sampling the backend can't honour, a missing speaker on a speaker-id export, a bug) is not a refusal and
  aborts the request;
- noise: a ``torch.Generator`` seeded with ``item_seed(sampling.seed, item_id)``, drawn on the CPU in float32
  (``MatchaTTS.synthesise(generator=...)`` -> ``CFM.forward``); the global RNG is never used, and the model is
  built under ``torch.random.fork_rng`` so ``load`` leaves it untouched too;
- D1 durations (an export whose config sets ``model.duration_predictor``, research/35 §4): the OT-CFM duration head
  samples each item's log-durations at the export's pinned ``n_timesteps``/``temperature`` (10 / 0.667) from a
  second generator, seeded with ``item_seed(sampling.seed, f"{item_id}#d1-dur")`` (``MatchaTTS.synthesise(
  dur_generator=...)``), drawn on the CPU in float32. The decoder's generator is unchanged, so for the same item the
  decoder noise is R1-spk's; ``sampling.nfe``/``temperature`` are the decoder's only. Every other export's call is
  unchanged;
- sampler: the fixed-step Euler ODE solver (``cfm.solver: euler``), ``nfe`` = ``n_timesteps``; ``temperature``
  scales the initial noise, ``z = eps * temperature`` (upstream Matcha); ``length_scale`` is 1;
- M1 (an export whose config sets ``model.sfm`` with mode ``sfm``, docs/collab/contract/M1-brief.md §3.4-§3.6): SFM's
  start at t~ and the fixed-grid Euler from t~ to 1 (``BASECFM.sample_sfm``), with the same per-item generator, so
  ``x0`` is the ``item_seed`` stream. ``alpha`` (finite, >= 1) is the inference pin and is required, with no default
  (THESIS ruling, research/35 §5.2): ``SamplingSpec.alpha`` when ``ro_tts_infer`` carries one (interface gap: it
  doesn't yet; its owner adds it), else ``MatchaBackend(sfm_alpha=...)``; neither is refused at synthesis, both given
  and different too. Each item's t_hat, sigma2_hat, t~, Delta, the start's noise coefficient (``noise_coef``: 0
  under the clamp in exact arithmetic, an fp32 rounding residue in practice; research/35 §5.3 (d)) and alpha go into
  ``sfm_metadata[(item_id, seed, alpha)]``, cleared at every ``load`` (interface gap: ``SynthOutput`` has no metadata
  field). M1-abl (mode ``abl``) samples as R1-spk with mu := X_h and
  refuses any alpha. Every other export's call is unchanged;
- H3.1 word features (an export with ``model.word_features.dim > 0``): ``SynthItem`` has no feature field, so the
  backend takes a feature source at construction, ``MatchaBackend(word_features=<WordFeatureStore keyed by
  item_id>)`` (``matcha.data.word_features``; e.g. the precomputed RoTTS-Eval shard), and ``load`` refuses such an
  export without one. Each item's ``word_idx`` must match its tokens; the features are batched as in training
  (``stack_word_features``). Exports without word features refuse a source;
- output: Matcha trains on ``(mel - mean) / std`` (``mel_normalisation`` kind ``mean_std``), so the decoder
  output is mapped back with ``mel * std + mean`` (Matcha's ``denormalize``) using the export's values, which
  must equal the model's ``mel_mean``/``mel_std`` buffers: a contract log-mel, float32 ``(80, T)``.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import torch

from matcha.adapter import FRONTEND_NAME, MatchaAdapter
from matcha.data.word_features import WordFeatureStore, check_item, stack_word_features
from matcha.engine_config import MatchaRunConfig
from matcha.models.components.flow_matching import check_sfm_alpha
from ro_tts_frontend import FRONTEND_VERSION, RomanianPhonemizer, encode, normalize
from ro_tts_frontend.oracle import StressOverrideRefused, stress_override_phonemes
from ro_tts_frontend.s2_labels import A4_RULE, StressLabeller, encode_labelled
from ro_tts_infer.backend import ItemRefused, item_seed
from ro_tts_infer.contracts import SamplingSpec, StressTarget, SynthItem, SynthOutput
from ro_tts_infer.export import Export, read_export

SUPPORTED_FRONTEND = (FRONTEND_NAME, "ro-frontend-1")
STRESS_MODES = frozenset({"none", "marks", "factorised"})
SOLVERS = frozenset({"native", "euler"})  # native = the model's own solver, Euler (cfm.solver)


def check_sampling(sampling: SamplingSpec) -> None:
    """Refuse what this sampler can't honour, instead of silently ignoring it."""
    if sampling.solver not in SOLVERS:
        raise ValueError(f"Matcha samples with the Euler solver; solver {sampling.solver!r} is not supported")
    if sampling.nfe is None:
        raise ValueError("Matcha needs an explicit nfe (n_timesteps)")
    if sampling.temperature is None:
        raise ValueError("Matcha needs an explicit temperature (the noise scale)")
    unused = [k for k in ("cfg_strength", "sway_coef", "top_k", "top_p") if getattr(sampling, k) is not None]
    if unused:
        raise ValueError(f"Matcha has no {sorted(unused)}")


def speaker_row(export: Export, item: SynthItem) -> int | None:
    """The embedding row for ``item``: None for a single-speaker export, else a valid row (``speaker_id``, or the
    row of ``speaker``). ``ItemRefused`` for a speaker the export can't honour: any speaker on a single-speaker
    export, a ``speaker_id`` that isn't a row, a ``speaker`` code the export lacks, or a code that disagrees with
    ``speaker_id``. A speaker-id export given neither is a malformed request (ValueError), not a refusal."""
    if export.n_spks <= 1:
        if item.speaker_id is not None or item.speaker is not None:
            got = f"{item.speaker_id!r}/{item.speaker!r}"
            raise ItemRefused(f"{item.item_id}: this export has no speaker ids; got speaker_id/speaker {got}")
        return None
    row = item.speaker_id
    if row is None:
        if item.speaker is None:
            raise ValueError(f"{item.item_id}: a speaker-id export needs speaker_id or speaker")
        return _code_row(export, item)
    if isinstance(row, bool) or not isinstance(row, int) or not 0 <= row < export.n_spks:
        raise ItemRefused(f"{item.item_id}: speaker_id {row!r} is not a row of this export (n_spks={export.n_spks})")
    if item.speaker is not None and (code_row := _code_row(export, item)) != row:
        raise ItemRefused(f"{item.item_id}: speaker {item.speaker!r} is row {code_row}, not speaker_id {row}")
    return row


def export_stress_labeller(path: Path) -> dict | None:
    """``frontend.stress_labeller`` of an export file (None if absent). ``read_export`` doesn't carry it, so the
    file is opened again, memory-mapped: the weights aren't read."""
    raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return (raw.get("frontend") or {}).get("stress_labeller")


def check_stress_labeller(cfg: MatchaRunConfig, meta: dict | None, labeller: StressLabeller | None) -> bool:
    """Whether the export is A4′-labelled; refuses an export whose config and ``frontend.stress_labeller``
    disagree, a labelled export without a matching labeller (or one whose stress ids don't fit
    ``model.n_stress_ids``: S2's ``n_stress``, S5's ``dp_stress.n``), and a labeller for an export that has none."""
    want = cfg.data.stress_labels
    if (want is None) != (meta is None):
        raise ValueError("the export's frontend.stress_labeller and its config's data.stress_labels disagree")
    if meta is None:
        if labeller is not None:
            raise ValueError("this export was not trained on A4′ stress labels; don't pass a stress_labeller")
        return False
    if meta.get("sha256") != want.sha256:
        raise ValueError(f"stress_labeller sha256 {meta.get('sha256')!r} != the config's sidecar {want.sha256}")
    if labeller is None:
        raise ValueError(
            "this export's stress ids come from the A4′ labeller (research/26 A4 and A15; frontend.stress_labeller id "
            f"{meta.get('id')!r}): construct MatchaBackend(stress_labeller=StressLabeller(<RoLEX>, "
            "phonemizer=RomanianPhonemizer())) with the RoLEX file it was trained with (interface gap: ro_tts_infer "
            "has no labeller source)"
        )
    labeller.check_export(meta)
    labeller.check_n_stress(cfg.model.n_stress_ids)  # S5: dp_stress.n (its n_stress is 0)
    return True


def check_legacy_stress(cfg: MatchaRunConfig, allow: bool) -> None:
    """Refuse an export trained through the ``espeak_legacy`` hatch (``data.stress_labels_source`` set: factorised
    stress from espeak-ng's own marks, not the A4′ labels) unless ``allow`` (tests and gates only)."""
    source = cfg.data.stress_labels_source
    if source is not None and not allow:
        raise ValueError(
            f"this export was trained through the tests-only data.stress_labels_source={source} hatch (espeak-ng's "
            "stress, not the A4′ labels): refused for evaluation; pass MatchaBackend(allow_legacy_stress=True) in "
            f"tests and gates only. {A4_RULE}"
        )


def _code_row(export: Export, item: SynthItem) -> int:
    try:
        return export.speaker_row(item.speaker)
    except KeyError as exc:  # a code the export lacks
        raise ItemRefused(f"{item.item_id}: {exc.args[0]}") from exc


class MatchaBackend:
    name = "matcha"
    output = "mel"
    native_sr = 22050

    def __init__(
        self,
        word_features: WordFeatureStore | None = None,
        stress_labeller: StressLabeller | None = None,
        *,
        allow_legacy_stress: bool = False,
        sfm_alpha: float | None = None,
    ) -> None:
        """``word_features``: the per-item feature source an H3.1 export needs; ``stress_labeller``: the A4′ labeller
        an export trained on A4′ stress labels needs (see the module docstring); ``allow_legacy_stress``: tests and
        gates only, accept an export trained through the ``espeak_legacy`` hatch (``data.stress_labels_source``),
        which ``load`` refuses otherwise; ``sfm_alpha``: an M1 export's inference alpha (see the module docstring),
        refused (at ``load``) for every other export."""
        self.sfm_alpha = None if sfm_alpha is None else check_sfm_alpha(sfm_alpha)
        # M1: per synthesised item, keyed (item_id, sampling seed, alpha) so another seed or alpha keeps its own record
        self.sfm_metadata: dict[tuple[str, int, float], dict[str, float]] = {}
        self.word_features = word_features
        self.stress_labeller = stress_labeller
        self.allow_legacy_stress = allow_legacy_stress
        self._labelled = False
        self.export: Export | None = None
        self.cfg: MatchaRunConfig | None = None
        self.model = None
        self.device = torch.device("cpu")
        self._mean = self._std = None
        self._phonemizer = None

    def load(self, export: Path | None, *, device: str, dtype: str) -> None:
        if export is None:
            raise ValueError("Matcha synthesises from an export; got None")
        if dtype != "float32":
            raise ValueError(f"dtype {dtype!r}: Matcha samples in fp32 here (no fp16 inference gate has been run)")
        exp = read_export(Path(export))  # format, frontend name, mel contract, speaker map consistency
        self.sfm_metadata = {}  # a new export: the old records described another model
        if (FRONTEND_NAME, exp.frontend_version) != SUPPORTED_FRONTEND or FRONTEND_VERSION != exp.frontend_version:
            raise ValueError(
                f"export frontend {exp.frontend_version!r} (installed {FRONTEND_VERSION!r}); this backend reproduces "
                f"{SUPPORTED_FRONTEND[1]!r} only"
            )
        if exp.stress_mode not in STRESS_MODES:
            raise ValueError(f"unknown stress_mode {exp.stress_mode!r}")
        norm = exp.mel_normalisation
        if norm.kind != "mean_std" or not isinstance(norm.mean, float) or not isinstance(norm.std, float):
            raise ValueError(f"Matcha exports carry scalar mean_std normalisation, got {norm}")
        cfg = MatchaRunConfig.model_validate(exp.config)  # extra="forbid": a config this fork doesn't know is refused
        if cfg.data.stress_mode != exp.stress_mode:
            raise ValueError(f"config stress_mode {cfg.data.stress_mode!r} != export {exp.stress_mode!r}")
        check_legacy_stress(cfg, self.allow_legacy_stress)
        labelled = check_stress_labeller(cfg, export_stress_labeller(Path(export)), self.stress_labeller)
        dim = cfg.model.word_features.dim
        if dim > 0 and self.word_features is None:
            raise ValueError(
                f"this export uses contextual word features (model.word_features.dim={dim}, H3.1 B1), and "
                "ro_tts_infer's SynthItem carries none: construct MatchaBackend(word_features=<store keyed by "
                "item_id>) with the item set's precomputed features (interface gap: no feature source in ro_tts_infer)"
            )
        if dim == 0 and self.word_features is not None:
            raise ValueError("this export has no word features; don't pass a word_features source")
        if dim > 0 and self.word_features.dim != dim:
            raise ValueError(f"word_features source has dim {self.word_features.dim}, the export {dim}")
        sfm = cfg.model.sfm
        if self.sfm_alpha is not None and (sfm is None or sfm.mode != "sfm"):
            raise ValueError("sfm_alpha is M1's (model.sfm mode sfm) inference scale; this export takes none")
        with torch.random.fork_rng(devices=[]):  # module init draws from the global RNG; restore it after
            model = MatchaAdapter(cfg, speakers=exp.speaker_map).build_model()
        model.load_state_dict(exp.state_dict, strict=True)
        n_rows = model.spk_emb.num_embeddings if exp.n_spks > 1 else 1
        if n_rows != exp.n_spks:
            raise ValueError(f"the model has {n_rows} speaker rows, the export says n_spks={exp.n_spks}")
        mean, std = torch.tensor(norm.mean, dtype=torch.float32), torch.tensor(norm.std, dtype=torch.float32)
        if not (torch.equal(model.mel_mean.float(), mean) and torch.equal(model.mel_std.float(), std)):
            raise ValueError("the export's mel_normalisation disagrees with the model's mel_mean/mel_std buffers")
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self._mean, self._std = mean.to(self.device), std.to(self.device)
        self.export, self.cfg, self._labelled = exp, cfg, labelled
        self._phonemizer = RomanianPhonemizer()

    def encode(self, text: str, stress_override: Sequence[StressTarget] | None = None) -> tuple[list[int], list[int]]:
        """Token and stress ids for ``text``, as the training data path builds them from the manifest; with
        ``stress_override``, the H2.1 oracle stress of the target words (``StressOverrideRefused`` if it can't be
        placed)."""
        phonemes = self._phonemizer([normalize(text)])[0]
        mode = self.export.stress_mode
        phonemes = stress_override_phonemes(text, phonemes, stress_override, mode, phonemize=self._phonemizer)
        add_blank = self.cfg.data.add_blank
        if self._labelled:  # S2 on A4′ labels: the labeller's stress, the oracle's on override targets
            labels = self.stress_labeller.labels(text)
            enc = encode_labelled(text, phonemes, labels, targets=stress_override, add_blank=add_blank, blank_id=0)
        else:
            enc = encode(phonemes, text, stress_mode=mode, add_blank=add_blank, blank_id=0)
        return enc.tokens, enc.stress

    def synthesise(self, items: Sequence[SynthItem], sampling: SamplingSpec) -> Iterator[SynthOutput]:
        if self.model is None:
            raise RuntimeError("load() an export first")
        check_sampling(sampling)
        for item in items:  # each item is validated in full before it is synthesised
            row, enc = self._prepare(item)
            yield self._one(item, row, enc, sampling)

    def _alpha(self, sampling: SamplingSpec) -> float | None:
        """M1's alpha (see the module docstring), required; None for every other export, which refuses one."""
        pinned = getattr(sampling, "alpha", None)  # ro_tts_infer's SamplingSpec has no alpha yet (interface gap)
        if self.model.sfm != "sfm":
            if pinned is not None:
                raise ValueError("sampling.alpha is M1's (model.sfm mode sfm) inference scale; this export takes none")
            return None
        pinned = None if pinned is None else check_sfm_alpha(pinned)
        if pinned is not None and self.sfm_alpha is not None and pinned != self.sfm_alpha:
            raise ValueError(f"sampling.alpha {pinned} != MatchaBackend(sfm_alpha={self.sfm_alpha})")
        if pinned is None and self.sfm_alpha is None:
            raise ValueError(
                "an M1 export needs its alpha: SamplingSpec.alpha or MatchaBackend(sfm_alpha=...); there is no default"
            )
        return pinned if pinned is not None else self.sfm_alpha

    def _prepare(self, item: SynthItem) -> tuple[int | None, tuple[list[int], list[int]]]:
        """The item's speaker row and encoding; ``ItemRefused`` if the item is deliberately refused."""
        row = speaker_row(self.export, item)
        try:
            enc = self.encode(item.text, item.stress_override)
        except StressOverrideRefused as exc:
            raise ItemRefused(str(exc)) from exc
        return row, enc

    def _one(
        self, item: SynthItem, row: int | None, enc: tuple[list[int], list[int]], sampling: SamplingSpec
    ) -> SynthOutput:
        tokens, stress = enc
        if not tokens:
            return SynthOutput(item.item_id, np.zeros((80, 0), np.float32), None, 0, failure="empty")
        if self.cfg.model.dp_stress is not None and (stress is None or len(stress) != len(tokens)):
            raise ValueError(
                f"{item.item_id}: an S5 export (model.dp_stress) needs one stress id per token for its duration "
                f"predictor; got {None if stress is None else len(stress)} for {len(tokens)} tokens"
            )
        x = torch.tensor([tokens], dtype=torch.long, device=self.device)
        x_lengths = torch.tensor([len(tokens)], dtype=torch.long, device=self.device)
        s = torch.tensor([stress], dtype=torch.long, device=self.device)
        spks = None if row is None else torch.tensor([row], dtype=torch.long, device=self.device)
        words = {}
        if self.word_features is not None:
            feats, idx = self.word_features.get(item.item_id)
            check_item(item.item_id, feats, idx, self.word_features.dim, n_tokens=len(tokens))
            wf, wi = stack_word_features([(feats, idx)], len(tokens))
            words = {"word_feats": wf.to(self.device), "word_idx": wi.to(self.device)}
        generator = torch.Generator().manual_seed(item_seed(sampling.seed, item.item_id))
        dur_generator = None
        if self.cfg.model.duration_predictor is not None:  # D1: the duration head's own stream, salted item id
            dur_generator = torch.Generator().manual_seed(item_seed(sampling.seed, f"{item.item_id}#d1-dur"))
        alpha = self._alpha(sampling)
        out = self.model.synthesise(
            x, x_lengths, n_timesteps=sampling.nfe, temperature=sampling.temperature, spks=spks, length_scale=1.0,
            stress=s, generator=generator, dur_generator=dur_generator, alpha=alpha, **words,
        )  # fmt: skip
        if "sfm" in out:  # M1: the per-item SFM values, for the alpha record and the evaluation (brief §3.6)
            keys = ("t_hat", "sigma2_hat", "t_tilde", "delta", "noise_coef")
            values = torch.stack([out["sfm"][k][0] for k in keys]).tolist()  # one device sync
            self.sfm_metadata[(item.item_id, sampling.seed, alpha)] = dict(zip(keys, values, strict=True)) | {
                "alpha": alpha
            }
        mel = out["decoder_outputs"][0] * self._std + self._mean  # undo mean_std: a contract log-mel
        mel = np.ascontiguousarray(mel.to("cpu", torch.float32).numpy())
        # the only model signal: no frame was aligned to any token (zero duration sum)
        failure = "empty" if float(out["attn"].sum()) == 0 else None
        return SynthOutput(item.item_id, mel, None, int(mel.shape[1]), failure=failure)
