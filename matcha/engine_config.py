"""Pydantic schema of the resolved Hydra config that the engine path consumes (ADR 0017 item 10).

Hydra composes ``configs/train_engine.yaml``; ``MatchaRunConfig.model_validate(OmegaConf.to_container(cfg,
resolve=True))`` then checks every key (``extra="forbid"``) and the cross-field rules that interpolations
alone can't guarantee once a value is overridden on the command line. The engine settings are the shared
``ro_tts_train.EngineConfig`` itself. No ``from __future__ import annotations``: Pydantic resolves the
annotations at class creation.
"""

from typing import Annotated, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationInfo, model_serializer, model_validator

from matcha.arm_cells import NO_SPK_D1_CELL, NO_SPK_M1_CELL
from ro_tts_data.mel_contract import CONTRACT_V1
from ro_tts_frontend.s2_labels import A4_RULE
from ro_tts_train import EngineConfig

PosInt = Annotated[int, Field(ge=1)]
NonNegInt = Annotated[int, Field(ge=0)]
Name = Annotated[str, Field(min_length=1)]
Manifest = Annotated[str, Field(pattern=r"\.jsonl$", description="frozen JSONL manifest (packages/ro_tts_data)")]
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Shard = Annotated[str, Field(pattern=r"\.safetensors$", description="word-feature shard (matcha.data.word_features)")]
SpkCache = Annotated[str, Field(pattern=r"(^|/)MANIFEST\.json$", description="the speaker-embedding cache's manifest")]

# torch.compile targets: the network forwards, as in the verified Lightning option (MAS stays eager).
COMPILE_TARGETS = ("encoder", "decoder.estimator")
# Arms that condition on speaker ids (n_spks > 1): R1-spk, ADR 0019 D2, research/collab/orch-a/10; h31_b1 = R1-spk +
# word features (research/26 A7); round2_s2 = R1-spk + factorised stress ids (research/26 §3.1, H2.1's treatment);
# round2_s5 = R1-spk + stress ids into the duration predictor only (research/35 §2); round3_d1 = R1-spk + the OT-CFM
# duration predictor, round3_d1_s5 = round2_s5 + the same (research/35 §4); round3_m1 = R1-spk + shallow flow
# matching, round3_m1_abl = its ablated control (research/35 §5, docs/collab/contract/M1-brief.md).
# SPK (research/35 §7, docs/collab/contract/SPK-brief.md §4): arm -> (model.spk_enc.mode, model.spk_enc.encoder). B is
# the frozen-encoder arm, C adds a zero-initialised per-speaker residual, and the CAM++ arm is B's fallback encoder.
SPK_ARMS = {
    "round3_spk_enc": ("enc", "sb_ecapa"),
    "round3_spk_fused": ("fused", "sb_ecapa"),
    "round3_spk_enc_cam": ("enc", "campplus_zh"),
}
SPEAKER_ARMS = frozenset(
    {
        "round1_spk",
        "h31_b1",
        "round2_s2",
        "round2_s5",
        "round3_d1",
        "round3_d1_s5",
        "round3_m1",
        "round3_m1_abl",
        *SPK_ARMS,
    }
)
# S5: the arms with model.dp_stress (and only they)
DP_STRESS_ARMS = frozenset({"round2_s5", "round3_d1_s5"})
# D1: the arms with model.duration_predictor (and only they)
D1_ARMS = frozenset({"round3_d1", "round3_d1_s5"})
# M1: the arms with model.sfm (and only they), with the mode each must set
M1_ARMS = {"round3_m1": "sfm", "round3_m1_abl": "abl"}
# H3.1 layer specs, pre-registered (research/26 A7(b), research/32 §8): the last four layers of the frozen
# Romanian BERT (the primary) or layers 5-8 (the selection candidate, validation only).
LAYER_SPECS = ([9, 10, 11, 12], [5, 6, 7, 8])


def _contract(field: str):
    """Audit C5: the value must equal ``CONTRACT_V1.<field>`` (22,050 Hz, 80 bands, 1024/256/1024, 0-8 kHz), so a
    config drifted from the shared mel contract is refused before any mel is computed or exported."""
    expected = getattr(CONTRACT_V1, field)

    def check(value):
        if value != expected:
            raise ValueError(f"mel contract {CONTRACT_V1.version} needs {field}={expected}, got {value}")
        return value

    return AfterValidator(check)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class MelStats(_Strict):
    mel_mean: float
    mel_std: Annotated[float, Field(gt=0)]


def _layer_spec(value: list[int]) -> list[int]:
    if value not in LAYER_SPECS:
        raise ValueError(f"layers must be one of the pre-registered specs {LAYER_SPECS}, got {value}")
    return value


class WordFeaturesData(_Strict):
    """``data.word_features`` (H3.1 B1, research/32 §8): what the offline extractor computed and where it wrote
    it. Every field but the hashes and shard paths is pinned to the pre-registered value (research/26 A7(b))."""

    source: Literal["ro_bert_cased"]
    revision: Literal["37fb0ffb4bc4f7c4cde429626775685fb18f234f"]
    do_lower_case: Literal[False]
    strip_accents: Literal[False]
    layers: Annotated[list[int], AfterValidator(_layer_spec)]
    pool: Literal["mean_nonpunct"]
    context: Literal["sentence"]
    zscore_stats: Sha256 = Field(description="sha256 of the train-split z-score statistics")
    cache_key: Sha256 = Field(description="research/32 §1.4 step 5; every shard must carry it")
    train_shard: Shard
    valid_shard: Shard


class StressLabelsData(_Strict):
    """``data.stress_labels``: the A4′ labeller sidecar the S2 arm trains on (research/26 A4 and A15, ADR 0021
    item 5 and its addendum; schema 3, built by ``python -m ro_tts_frontend.sidecar_build``); ``sha256`` is its
    content hash, checked when the datamodule loads it and recorded in the run identity as ``stress_labels_sha256``."""

    sidecar: Name
    sha256: Sha256


class SpkEmbData(_Strict):
    """``data.spk_emb`` (SPK arms, brief §3.3-§4): the frozen speaker-embedding cache. ``sha256`` is the sha256 of its
    ``MANIFEST.json`` (``matcha.spk_ref.SpkEmbStore`` checks it, and everything the manifest lists, at load); it enters
    the run identity as ``spk_emb_sha256`` (its content, not where it lies)."""

    cache: SpkCache
    sha256: Sha256


# The escape hatch for tests and gates only: factorised stress ids from espeak-ng's own marks (ids 0-2), as before A4.
ESPEAK_LEGACY = "espeak_legacy"


class DataConfig(_Strict):
    """``matcha.data.text_mel_datamodule.TextMelDataModule`` arguments."""

    target: Literal["matcha.data.text_mel_datamodule.TextMelDataModule"] = Field(alias="_target_")
    name: Name
    train_filelist_path: Manifest
    valid_filelist_path: Manifest
    batch_size: PosInt
    num_workers: NonNegInt
    pin_memory: bool
    cleaners: list[Name]
    add_blank: bool
    n_spks: PosInt = Field(description="1: no speaker input (eigen-voice); > 1: speaker ids (ro_tts_data.speakers)")
    n_fft: Annotated[PosInt, _contract("n_fft")]
    n_feats: Annotated[PosInt, _contract("n_mels")]
    sample_rate: Annotated[PosInt, _contract("sample_rate")]
    hop_length: Annotated[PosInt, _contract("hop_length")]
    win_length: Annotated[PosInt, _contract("win_length")]
    f_min: Annotated[float, Field(ge=0), _contract("fmin")]
    f_max: Annotated[float, Field(gt=0), _contract("fmax")]
    data_statistics: MelStats
    seed: NonNegInt
    load_durations: bool
    stress_mode: Literal["none", "factorised", "marks"]
    word_features: WordFeaturesData | None = None
    stress_labels: StressLabelsData | None = Field(None, description="the A4′ sidecar; required by factorised arms")
    stress_labels_source: Literal["espeak_legacy"] | None = Field(
        None,
        description="TESTS AND GATES ONLY: factorised stress from espeak-ng's marks (no sidecar); refused on any "
        "MLflow-tracked run (engine.experiment set), so never in a registered run; set with a '+' override",
    )
    spk_emb: SpkEmbData | None = Field(None, description="SPK arms only: the frozen speaker-embedding cache")

    @model_serializer(mode="wrap")
    def _omit_absent_word_features(self, handler):
        """No ``word_features`` key when there are none (H3.1), and no ``stress_labels``/``stress_labels_source``
        keys while unset (A4), and no ``spk_emb`` key while unset (SPK), so every other arm's resolved config, run
        identity and export config stay what they were before."""
        data = handler(self)
        for key in ("word_features", "stress_labels", "stress_labels_source", "spk_emb"):
            if getattr(self, key) is None:
                data.pop(key, None)
        return data


class EncoderParams(_Strict):
    n_feats: PosInt
    n_channels: PosInt
    filter_channels: PosInt
    filter_channels_dp: PosInt
    n_heads: PosInt
    n_layers: PosInt
    kernel_size: PosInt
    p_dropout: Annotated[float, Field(ge=0, lt=1)]
    spk_emb_dim: PosInt
    n_spks: PosInt
    prenet: bool


class DurationPredictorParams(_Strict):
    filter_channels_dp: PosInt
    kernel_size: PosInt
    p_dropout: Annotated[float, Field(ge=0, lt=1)]


class EncoderConfig(_Strict):
    encoder_type: Name
    encoder_params: EncoderParams
    duration_predictor_params: DurationPredictorParams


class DecoderConfig(_Strict):
    channels: list[PosInt]
    dropout: Annotated[float, Field(ge=0, lt=1)]
    attention_head_dim: PosInt
    n_blocks: PosInt
    num_mid_blocks: PosInt
    num_heads: PosInt
    act_fn: Name


class CFMConfig(_Strict):
    name: Literal["CFM"]
    solver: Literal["euler"]
    sigma_min: Annotated[float, Field(gt=0)]


class OptimizerConfig(_Strict):
    """A partial optimizer, called by Matcha's own ``configure_optimizers``."""

    target: Literal["torch.optim.Adam"] = Field(alias="_target_")
    partial: Literal[True] = Field(alias="_partial_")
    lr: Annotated[float, Field(gt=0)]
    weight_decay: Annotated[float, Field(ge=0)]


class WordFeaturesModel(_Strict):
    """``model.word_features`` (H3.1, research/32 §8, research/26 A7(a)). ``dim: 0`` (the default) adds nothing.
    ``dim: 768``: ``h' = h + P_mu c`` on the encoder output and ``x_dp = sg(h') + P_d c`` into the duration
    predictor; ``P_mu``, ``P_d`` are (hidden, dim), bias-free, zero-initialised without drawing random numbers;
    ``dropout`` is element-wise on the gathered features ``c`` (training only)."""

    dim: Literal[0, 768] = 0
    hidden: PosInt = Field(256, description="the encoder output width: n_channels (+ spk_emb_dim with speaker ids)")
    fuse: Literal["output_add_dp", "output_add", "input_add", "dp_only"] = "output_add_dp"
    init: Literal["zeros_no_rng"] = "zeros_no_rng"
    bias: Literal[False] = False
    dropout: Annotated[float, Field(ge=0, lt=1)] = 0.1

    @model_validator(mode="after")
    def _primary_only(self) -> Self:
        if self.fuse != "output_add_dp":
            raise ValueError(
                f"fuse={self.fuse}: only the pre-registered primary output_add_dp is implemented (research/32 §8 "
                "lists the others as descriptive variants)"
            )
        return self


class DPStressModel(_Strict):
    """``model.dp_stress`` (S5, research/35 §2): ``nn.Embedding(n, dim)`` of the per-token stress ids, the same 4 as
    S2's since research/26 A15 (b) (0 unstressed, 1 primary, 2 secondary, 3 unknown), concatenated to the duration
    predictor's detached input through ``dim`` zero-initialised extra input channels of its first layer. The embedding
    is drawn from a seed derived from the run seed (``matcha.adapter.dp_stress_seed``) without touching the global
    RNG."""

    n: Literal[4]
    dim: PosInt


def _odd(value: int, info: ValidationInfo) -> int:
    if value % 2 != 1:  # D1 kernel_size, M1 head_kernel_size: the message names the field
        raise ValueError(f"{info.field_name} must be odd (a same-length convolution), got {value}")
    return value


def _time_embedding_width(value: int) -> int:
    if value % 2 != 0 or value < 4:  # SinusoidalPosEmb divides by filter_channels // 2 - 1
        raise ValueError(f"filter_channels must be even and >= 4 (the sinusoidal time embedding), got {value}")
    return value


class DurationFMModel(_Strict):
    """``model.duration_predictor`` (D1, research/35 §4; D1 brief §4): the OT-CFM duration head ported from
    shivammehta25/Matcha-TTS ``stoc_dur`` 4c35836 (``matcha.models.components.duration_predictors``). It replaces
    ``proj_w``'s MSE loss and its durations; ``proj_w`` stays built and unused. Its inits are drawn from a seed derived
    from the run seed (``matcha.adapter.d1_init_seed``), which the adapter adds: the config has no seed key.
    ``n_timesteps``/``temperature`` are the inference NFE and noise scale, pinned by the experiment configs at the
    paper's 10 / 0.667 (THESIS's, research/35 §4)."""

    name: Literal["flow_matching"]
    filter_channels: Annotated[int, Field(strict=True), AfterValidator(_time_embedding_width)]
    kernel_size: Annotated[int, Field(ge=1, strict=True), AfterValidator(_odd)]
    p_dropout: Annotated[float, Field(ge=0, lt=1)]
    sigma_min: Annotated[float, Field(gt=0, lt=1)]
    n_timesteps: Annotated[int, Field(ge=1, strict=True)]
    temperature: Annotated[float, Field(gt=0)]


class SFMModel(_Strict):
    """``model.sfm`` (M1, research/35 §5; docs/collab/contract/M1-brief.md §4, signed by THESIS): shallow flow
    matching after Yang et al., arXiv:2505.12226 (ydqmkkx/ShallowFlowMatching-TTS 4b8b06d). ``mode`` ``sfm`` is M1
    (round3_m1), ``abl`` its ablated control M1-abl (round3_m1_abl: the same modules, the head's X_h as the CFM
    condition, no SFM losses, no alpha). The last ``smoothing_layers`` encoder layers run at frame rate (upstream: 1,
    the only value implemented); the head ``proj_sfm`` is a ``DurationPredictor(hidden, head_filter_channels,
    head_kernel_size, head_p_dropout, out_channels=n_feats + 2)``. Its inits, and ``proj_mu``'s, come from a seed
    derived from the run seed (``matcha.adapter.m1_init_seed``), which the adapter adds: the config has no seed key.
    sigma_min is ``model.cfm.sigma_min``."""

    mode: Literal["sfm", "abl"]
    smoothing_layers: Literal[1]
    head_filter_channels: Annotated[int, Field(ge=4, strict=True)]
    head_kernel_size: Annotated[int, Field(ge=1, strict=True), AfterValidator(_odd)]
    head_p_dropout: Annotated[float, Field(ge=0, lt=1)]


class SpkEncModel(_Strict):
    """``model.spk_enc`` (SPK arms, brief §3.2 and §4): ``spks = P(ê)`` (``enc``) or ``P(ê) + R[id]`` (``fused``) in
    place of ``spk_emb(id)``; ``P = nn.Linear(emb_dim, spk_emb_dim)`` with PyTorch's default init, drawn from a seed
    derived from the run seed (``matcha.adapter.spk_init_seed``; there is no seed key) without touching the global RNG;
    ``R`` a zero (n_spks, spk_emb_dim) table. ``spk_emb`` stays built and unused."""

    mode: Literal["enc", "fused"]
    encoder: Literal["sb_ecapa", "campplus_zh"]
    emb_dim: Literal[192]


class ModelConfig(_Strict):
    """``matcha.models.matcha_tts.MatchaTTS`` arguments. No ``scheduler`` key: the engine path has none."""

    target: Literal["matcha.models.matcha_tts.MatchaTTS"] = Field(alias="_target_")
    n_vocab: PosInt
    n_spks: PosInt
    spk_emb_dim: PosInt
    n_feats: PosInt
    data_statistics: MelStats
    out_size: Annotated[int, Field(ge=4, multiple_of=4)] | None
    prior_loss: bool
    use_precomputed_durations: bool
    n_stress: Literal[0, 4] = Field(
        description="4 (unstressed/primary/secondary/unknown, research/26 A15 b) only with stress_mode=factorised"
    )
    encoder: EncoderConfig
    decoder: DecoderConfig
    cfm: CFMConfig
    optimizer: OptimizerConfig
    word_features: WordFeaturesModel = WordFeaturesModel()
    dp_stress: DPStressModel | None = Field(None, description="S5: stress ids into the duration predictor only")
    duration_predictor: DurationFMModel | None = Field(None, description="D1: the OT-CFM duration predictor")
    sfm: SFMModel | None = Field(None, description="M1: shallow flow matching (sfm) or its ablated control (abl)")
    spk_enc: SpkEncModel | None = Field(None, description="SPK arms: the frozen-encoder speaker vector")

    @model_serializer(mode="wrap")
    def _omit_dim_0_word_features(self, handler):
        """No ``word_features`` key at ``dim: 0``: the model is built without it (no parameters), and every other
        arm's resolved config, run identity and export config stay what they were before H3.1. Likewise no
        ``dp_stress`` key while unset (S5), no ``duration_predictor`` key while unset (D1), no ``sfm`` key while unset
        (M1), and no ``spk_enc`` key while unset (SPK)."""
        data = handler(self)
        if self.word_features.dim == 0:
            data.pop("word_features", None)
        if self.dp_stress is None:
            data.pop("dp_stress", None)
        if self.duration_predictor is None:
            data.pop("duration_predictor", None)
        if self.sfm is None:
            data.pop("sfm", None)
        if self.spk_enc is None:
            data.pop("spk_enc", None)
        return data

    @property
    def needs_stress_ids(self) -> bool:
        """Whether the model takes per-token stress ids: S2 (``n_stress`` 4, into the phoneme embedding) or S5
        (``dp_stress``, into the duration predictor only). Both take them from the A4′ sidecar."""
        return self.n_stress == 4 or self.dp_stress is not None

    @property
    def n_stress_ids(self) -> int:
        """The rows of the model's stress embedding, which the A4′ sidecar's or labeller's ids must fit
        (``check_n_stress``): ``dp_stress.n`` for S5 (whose encoder has ``n_stress`` 0), else ``n_stress``."""
        return self.n_stress if self.dp_stress is None else self.dp_stress.n


class MatchaRunConfig(_Strict):
    """The whole resolved ``train_engine.yaml``."""

    arm: Name
    round: Annotated[str, Field(pattern=r"^round\d+$")]
    run_name: Name
    run_label: Name
    run_root: Name
    tags: list[Name]
    seed: NonNegInt
    compile: bool
    adaptation: Name | None
    data: DataConfig
    model: ModelConfig
    engine: EngineConfig

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        d, m, e = self.data, self.model, self.engine
        same = {
            "data.seed / engine.seed vs seed": (d.seed, e.seed, self.seed),
            "engine.batch_size vs data.batch_size": (e.batch_size, d.batch_size),
            "engine.num_workers vs data.num_workers": (e.num_workers, d.num_workers),
            "model.n_feats vs data.n_feats": (m.n_feats, d.n_feats),
            "model.data_statistics vs data.data_statistics": (m.data_statistics, d.data_statistics),
            "model.use_precomputed_durations vs data.load_durations": (m.use_precomputed_durations, d.load_durations),
            "n_spks (model, data, encoder_params)": (m.n_spks, d.n_spks, m.encoder.encoder_params.n_spks),
            "model.spk_emb_dim vs encoder_params.spk_emb_dim": (m.spk_emb_dim, m.encoder.encoder_params.spk_emb_dim),
        }
        for what, values in same.items():
            if len(set(map(repr, values))) != 1:
                raise ValueError(f"{what} disagree: {values}")
        self._refuse_cells_without_a_brief()
        self._check_spk()
        if (m.n_spks > 1) != (self.arm in SPEAKER_ARMS):
            need = "> 1" if self.arm in SPEAKER_ARMS else "= 1"
            raise ValueError(f"arm {self.arm} needs n_spks {need}, got {m.n_spks}")
        if (m.dp_stress is not None) != (self.arm in DP_STRESS_ARMS):
            need = "needs" if self.arm in DP_STRESS_ARMS else "takes no"
            raise ValueError(f"arm {self.arm} {need} model.dp_stress (S5: stress ids into the duration predictor only)")
        if m.dp_stress is not None and m.n_stress != 0:
            raise ValueError("model.dp_stress (S5) gives the encoder no stress: model.n_stress must be 0")
        if (m.duration_predictor is not None) != (self.arm in D1_ARMS):
            need = "needs" if self.arm in D1_ARMS else "takes no"
            raise ValueError(f"arm {self.arm} {need} model.duration_predictor (D1: the OT-CFM duration predictor)")
        self._check_sfm()
        if m.needs_stress_ids != (d.stress_mode == "factorised"):
            raise ValueError(
                f"model.n_stress={m.n_stress}, model.dp_stress={m.dp_stress} doesn't match data.stress_mode="
                f"{d.stress_mode}: stress ids (factorised) exactly when the model takes them (n_stress 4 or dp_stress)"
            )
        wf = m.word_features
        if (wf.dim > 0) != (d.word_features is not None):
            raise ValueError(
                f"model.word_features.dim={wf.dim} needs data.word_features (the feature cache) exactly when dim > 0"
            )
        if wf.dim > 0 and m.dp_stress is not None:
            raise ValueError("model.word_features and model.dp_stress are separate arms (H3.1 B1, S5): not both")
        if wf.dim > 0 and m.duration_predictor is not None:
            raise ValueError("model.word_features and model.duration_predictor are separate arms (H3.1 B1, D1)")
        if wf.dim > 0:
            width = m.encoder.encoder_params.n_channels + (m.spk_emb_dim if m.n_spks > 1 else 0)
            if wf.hidden != width:
                raise ValueError(f"model.word_features.hidden={wf.hidden} must be the encoder output width {width}")
            if d.stress_mode == "marks":
                raise ValueError("word features index the mark-free B0 stream; stress_mode=marks is not supported")
        if e.compile_targets:
            raise ValueError("set compile=true instead of engine.compile_targets")
        if (self.adaptation is None) != (e.init_from is None):
            raise ValueError("adaptation runs (adapt=...) need engine.init_from, and it needs an adapt config")
        self._check_stress_labels()
        self._refuse_init_seed_with_a_derived_seed()
        return self

    def _refuse_init_seed_with_a_derived_seed(self) -> None:
        """THESIS research/35 §7.4: the arms whose new modules draw their init from a seed derived from the run seed
        (S5's ``dp_stress``, D1's ``duration_predictor``, M1's ``sfm``, SPK's ``spk_enc``: ``matcha.adapter``'s
        ``*_seed(cfg.seed)``) ignore ``engine.init_seed``, which seeds every other weight. Such a run would mix two
        seeds, so it is refused when ``engine.init_seed`` is set and differs from the run seed. A config-time guard
        only: the derivations, and every run that leaves ``engine.init_seed`` unset (or equal to the seed), are
        unchanged. Adaptation runs (``engine.init_from``) are refused the same way on purpose, although their weights
        come from the base checkpoint: the rule is about the config, and no registered run sets ``engine.init_seed``."""
        m, init_seed = self.model, self.engine.init_seed
        if init_seed is None or init_seed == self.seed:
            return
        derived = {
            "model.dp_stress (S5, dp_stress_seed)": m.dp_stress is not None,
            "model.duration_predictor (D1, d1_init_seed)": m.duration_predictor is not None,
            "model.sfm (M1, m1_init_seed)": m.sfm is not None,
            "model.spk_enc (SPK, spk_init_seed)": m.spk_enc is not None,
        }
        blocks = [k for k, v in derived.items() if v]
        if blocks:
            raise ValueError(
                f"arm {self.arm}: engine.init_seed={init_seed} differs from the run seed {self.seed}, but the arm's "
                f"derived init seed of {', '.join(blocks)} ignores engine.init_seed and follows the run seed "
                "(research/35 §7.4): leave engine.init_seed unset or set it to the seed"
            )

    def _refuse_cells_without_a_brief(self) -> None:
        """Arm blocks that no signed brief has a cell for (the integrator's ruling for the merged fork; SPK brief
        §3.5): ``model.spk_enc`` with D1's ``model.duration_predictor`` or with M1's ``model.sfm`` (either mode).
        Checked before the per-arm checks, so the message names the missing cell whichever arm carries the blocks, and
        the refusal does not rest on the arm registries staying disjoint. (D1 x M1 is refused by those registries, and
        by ``MatchaTTS``.)"""
        m = self.model
        if m.spk_enc is not None and m.duration_predictor is not None:
            raise ValueError(f"model.spk_enc (SPK) with model.duration_predictor (D1): {NO_SPK_D1_CELL}")
        if m.spk_enc is not None and m.sfm is not None:
            raise ValueError(f"model.spk_enc (SPK) with model.sfm (M1, mode {m.sfm.mode}): {NO_SPK_M1_CELL}")

    def _check_sfm(self) -> None:
        """M1 (brief §3.3 and §4): ``model.sfm`` exactly on the M1 arms, with the arm's mode; refused together with
        S5's ``dp_stress``, S2's ``n_stress``, H3.1's word features (M1 x H3.1 is out of scope) and an ``out_size``
        crop (upstream SFM trains on full utterances)."""
        m, mode = self.model, M1_ARMS.get(self.arm)
        if (m.sfm is None) != (mode is None):
            need = "needs" if mode is not None else "takes no"
            raise ValueError(f"arm {self.arm} {need} model.sfm (M1: shallow flow matching)")
        if m.sfm is None:
            return
        if m.sfm.mode != mode:
            raise ValueError(f"arm {self.arm} needs model.sfm.mode={mode}, got {m.sfm.mode}")
        refused = {
            "model.dp_stress (S5)": m.dp_stress is not None,
            "model.n_stress > 0 (S2)": m.n_stress > 0,
            "model.word_features.dim > 0 (H3.1)": m.word_features.dim > 0,
            "model.out_size (a crop)": m.out_size is not None,
        }
        if any(refused.values()):
            raise ValueError(f"model.sfm (M1) refuses {', '.join(k for k, v in refused.items() if v)}")

    def _check_spk(self) -> None:
        """SPK (brief §3.5, §4): ``model.spk_enc`` exactly on the SPK arms, with the arm's mode and encoder, and
        ``data.spk_emb`` exactly with it; refused with one speaker, S2's or S5's stress ids, H3.1's word features or a
        decoder crop (there are no SPK x S2/S5/H3.1 cells)."""
        m, d = self.model, self.data
        want = SPK_ARMS.get(self.arm)
        if (m.spk_enc is None) != (want is None):
            need = "needs" if want is not None else "takes no"
            raise ValueError(f"arm {self.arm} {need} model.spk_enc (the SPK arms {sorted(SPK_ARMS)} only)")
        if (d.spk_emb is None) != (m.spk_enc is None):
            raise ValueError("data.spk_emb (the speaker-embedding cache) is set exactly when model.spk_enc is")
        if m.spk_enc is None:
            return
        got = (m.spk_enc.mode, m.spk_enc.encoder)
        if got != want:
            raise ValueError(f"arm {self.arm} is model.spk_enc mode/encoder {want}, got {got}")
        refused = {
            "n_spks 1 (the SPK arms condition on 16 speakers)": m.n_spks == 1,
            "model.n_stress > 0 (S2)": m.n_stress > 0,
            "model.dp_stress (S5)": m.dp_stress is not None,
            "model.word_features (H3.1)": m.word_features.dim > 0,
            "model.out_size (a decoder crop)": m.out_size is not None,
        }
        bad = [k for k, v in refused.items() if v]
        if bad:
            raise ValueError(f"model.spk_enc (arm {self.arm}) is refused with {', '.join(bad)}")

    def _check_stress_labels(self) -> None:
        """A4 and A15: a model that takes stress ids (S2's embedding, S5's duration predictor:
        ``model.needs_stress_ids``, which ``_consistent`` ties to stress_mode factorised) needs the A4′ labeller
        sidecar (or, in tests and gates only, the espeak_legacy hatch); the other arms have no stress ids, so they
        refuse both."""
        d = self.data
        if not self.model.needs_stress_ids:
            if d.stress_labels is not None or d.stress_labels_source is not None:
                raise ValueError(
                    f"stress_mode {d.stress_mode} has no stress ids: data.stress_labels and "
                    "data.stress_labels_source are refused (only stress_mode factorised takes them)"
                )
            return
        if d.stress_labels is None and d.stress_labels_source is None:
            raise ValueError(
                f"arm {self.arm} (stress_mode factorised) needs data.stress_labels={{sidecar: <path>, sha256: <hex>}}: "
                f"{A4_RULE}"
            )
        if d.stress_labels is not None and d.stress_labels_source is not None:
            raise ValueError("data.stress_labels and data.stress_labels_source=espeak_legacy are exclusive")
        if d.stress_labels_source == ESPEAK_LEGACY and self.engine.experiment is not None:
            raise ValueError(
                "data.stress_labels_source=espeak_legacy (espeak-ng's own stress) is for tests and gates only: "
                f"refused on an MLflow-tracked run (engine.experiment={self.engine.experiment!r}); {A4_RULE}"
            )

    def engine_config(self) -> EngineConfig:
        """The engine settings, with the compile targets added when ``compile`` is on."""
        if not self.compile:
            return self.engine
        return EngineConfig.model_validate(self.engine.model_dump() | {"compile_targets": COMPILE_TARGETS})

    def identity_config(self, speaker_state: dict | None = None) -> dict:
        """What shapes the trajectory besides the engine settings (hashed into the run identity).
        ``speaker_state`` (speaker arms): the speaker map and its sha256, so another map is another run. The
        initial weights are in the identity as the engine's ``init_from_sha256`` (the weights, not the path
        spelling); ``export_steps`` don't shape the trajectory (an engine ops field). The A4′ sidecar of an S2 run
        enters as ``stress_labels_sha256`` (its content, not where it lies), and an SPK run's speaker-embedding cache as
        ``spk_emb_sha256`` (its MANIFEST's sha256)."""
        data = self.data.model_dump(mode="json", by_alias=True)
        labels = data.pop("stress_labels", None)
        spk_emb = data.pop("spk_emb", None)
        return (
            (speaker_state or {})
            | {
                "model": self.model.model_dump(mode="json", by_alias=True),
                "data": data,
                "seed": self.seed,
                "compile": self.compile,
            }
            | ({} if labels is None else {"stress_labels_sha256": labels["sha256"]})
            | ({} if spk_emb is None else {"spk_emb_sha256": spk_emb["sha256"]})
        )
