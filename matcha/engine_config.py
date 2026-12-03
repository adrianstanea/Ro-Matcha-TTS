"""Pydantic schema of the resolved Hydra config that the engine path consumes (ADR 0017 item 10).

Hydra composes ``configs/train_engine.yaml``; ``MatchaRunConfig.model_validate(OmegaConf.to_container(cfg,
resolve=True))`` then checks every key (``extra="forbid"``) and the cross-field rules that interpolations
alone can't guarantee once a value is overridden on the command line. The engine settings are the shared
``ro_tts_train.EngineConfig`` itself. No ``from __future__ import annotations``: Pydantic resolves the
annotations at class creation.
"""

from typing import Annotated, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from ro_tts_data.mel_contract import CONTRACT_V1
from ro_tts_train import EngineConfig

PosInt = Annotated[int, Field(ge=1)]
NonNegInt = Annotated[int, Field(ge=0)]
Name = Annotated[str, Field(min_length=1)]
Manifest = Annotated[str, Field(pattern=r"\.jsonl$", description="frozen JSONL manifest (packages/ro_tts_data)")]

# torch.compile targets: the network forwards, as in the verified Lightning option (MAS stays eager).
COMPILE_TARGETS = ("encoder", "decoder.estimator")
# Arms that condition on speaker ids (n_spks > 1): R1-spk, ADR 0019 D2, research/collab/orch-a/10.
SPEAKER_ARMS = frozenset({"round1_spk"})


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
    n_spks: PosInt = Field(description="1: no speaker input (eigen-voice); > 1: speaker ids (matcha/speakers.py)")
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
    n_stress: Literal[0, 3] = Field(description="3 (none/primary/secondary) only with stress_mode=factorised")
    encoder: EncoderConfig
    decoder: DecoderConfig
    cfm: CFMConfig
    optimizer: OptimizerConfig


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
    init_from: Name | None
    export_steps: tuple[PosInt, ...]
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
        if (m.n_spks > 1) != (self.arm in SPEAKER_ARMS):
            need = "> 1" if self.arm in SPEAKER_ARMS else "= 1"
            raise ValueError(f"arm {self.arm} needs n_spks {need}, got {m.n_spks}")
        if (m.n_stress == 3) != (d.stress_mode == "factorised"):
            raise ValueError(f"model.n_stress={m.n_stress} doesn't match data.stress_mode={d.stress_mode}")
        if e.compile_targets:
            raise ValueError("set compile=true instead of engine.compile_targets")
        if (self.adaptation is None) != (self.init_from is None):
            raise ValueError("adaptation runs (adapt=...) need init_from, and init_from needs an adapt config")
        # steps beyond max_steps are allowed (short smoke runs simply don't reach them)
        bad = [s for s in self.export_steps if not e.validation_every or s % e.validation_every]
        if bad:
            raise ValueError(f"export_steps {bad} aren't multiples of engine.validation_every={e.validation_every}")
        return self

    def engine_config(self) -> EngineConfig:
        """The engine settings, with the compile targets added when ``compile`` is on."""
        if not self.compile:
            return self.engine
        return EngineConfig.model_validate(self.engine.model_dump() | {"compile_targets": COMPILE_TARGETS})

    def identity_config(self, init_sha256: str | None, speaker_state: dict | None = None) -> dict:
        """What shapes the trajectory besides the engine settings (hashed into the run identity).
        ``speaker_state`` (speaker arms): the speaker map and its sha256, so another map is another run."""
        return (speaker_state or {}) | {
            "model": self.model.model_dump(mode="json", by_alias=True),
            "data": self.data.model_dump(mode="json", by_alias=True),
            "seed": self.seed,
            "compile": self.compile,
            "init_sha256": init_sha256,  # the weights, not the path spelling
            "export_steps": list(self.export_steps),
        }
