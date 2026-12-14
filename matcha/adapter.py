"""Matcha-TTS adapter for the shared accelerate training engine (``ro_tts_train.Engine``, ADR 0017).

The adapter reuses the LightningModule's own code so the engine path computes exactly what the verified
Lightning path computed (porting gate: tests/test_engine_port.py):

- the model is built by Hydra from the validated model config, as ``matcha/train.py`` does;
- the optimizer comes from ``MatchaTTS.configure_optimizers`` itself (Adam, no scheduler in the Round
  configs; a scheduler is refused because Lightning's epoch/step interval semantics aren't ported);
- the loss is ``sum(get_losses(batch).values())``, as ``BaseLightningClass.training_step`` returns it
  (duration + prior + flow-matching loss, unweighted; ``prior_loss=false`` makes that term 0);
- gradient clipping, fp16 AMP and its GradScaler, data order and per-step reseeding are the engine's
  (``clip_groups {"": 5.0}`` = Lightning's ``gradient_clip_val=5.0`` global norm).

R1-spk (``n_spks > 1``, ADR 0019 D2): Matcha's own ``spks = self.spk_emb(spks)`` path, unchanged. An
adaptation appends one embedding row, the mean of the base's trained rows, for the adaptation speaker
(research/collab/orch-a/10, "Adaptation protocol"); the speaker map is in the adapter state of every
checkpoint and in every export.

S5 (``model.dp_stress``, research/35 §2): the model gets ``dp_stress = {n, dim, seed: dp_stress_seed(seed)}``; its
stress embedding is drawn from that derived seed without touching the global RNG, so every other weight is
R1-spk's. The data path, the export metadata and the adaptation checks are S2's (the A4′ sidecar, 4 ids).

D1 (``model.duration_predictor``, research/35 §4): the model gets ``duration_predictor = {..., seed:
d1_init_seed(seed)}``; the OT-CFM duration head's default inits are drawn from that derived seed inside ``fork_rng``,
so every other weight is R1-spk's (D1+S5: S5's).

M1 / M1-abl (``model.sfm``, research/35 §5, docs/collab/contract/M1-brief.md): the model gets ``sfm = {..., seed:
m1_init_seed(seed)}``; the SFM heads' default inits are drawn from that derived seed inside ``fork_rng``, so every
other weight is R1-spk's. The training step logs the M1 losses (THESIS's §10 answer 4: M1 ``sfm_loss``,
``coarse_loss``, ``mu_loss``, ``t_loss``, ``sigma_loss``; M1-abl ``diff_loss`` and ``coarse_loss``) and, under M1, the
``sfm/*`` statistics of t_hat, t_h, sigma2_hat, sigma2_h and Delta (brief §3.6), which are logged and never summed.

SPK (``model.spk_enc``, research/35 §7, docs/collab/contract/SPK-brief.md §3): the model gets ``spk_enc = {mode,
encoder, emb_dim, seed: spk_init_seed(seed)}`` and conditions on ``P(ê)`` (+ ``R[id]`` under ``fused``) instead of
``spk_emb(id)``. The adapter gets the run's :class:`matcha.spk_ref.SpkRun` (``matcha.train_engine.speaker_encoder``):
a base run fills the model's table with the per-speaker renormalised train means at ``build_model`` and, every step,
gives each item the normalised embedding of another train utterance of its speaker (x_ref, drawn from (seed, step,
item id) without any random generator; the step comes from the engine's ``begin_step`` hook); an adaptation appends
ē_K to the table (plus the mean ``spk_emb`` row, inert, and a zero ``spk_res`` row under ``fused``) in
``init_weights`` and uses that row for every item. ``spk_ref`` (encoder, revision, cache manifest sha256, per-speaker
``{n, ids_sha256}``) is in the adapter state and every export.

Validation is losses only (no synthesis). The engine owns the rest of the M0-M1 contract (Part C of
docs/collab/contract/M0-M1-engine-brief.md in the dissertation repo):

- initial weights (``EngineConfig.init_from``): the engine resolves the source (a finished run dir only, its
  checksum checked), pins it and calls :meth:`MatchaAdapter.check_init` and :meth:`MatchaAdapter.init_weights`
  before compile and the optimizer;
- weights-only exports at ``export_steps`` and at the final step, in ``run_dir/exports``, carrying
  :meth:`MatchaAdapter.export_state` at the top level;
- validation without compilation (``torch._dynamo`` disabled around :meth:`MatchaAdapter.validate`).
"""

from __future__ import annotations

import hashlib
from typing import Any

import hydra
import torch

from matcha.engine_config import SPEAKER_ARMS, MatchaRunConfig
from matcha.spk_ref import SpkRun, spk_meta_of, xref_digest
from ro_tts_data.mel_contract import CONTRACT_V1, MelNormalisation
from ro_tts_data.speakers import SpeakerMap
from ro_tts_frontend.s2_labels import check_base_labeller
from ro_tts_train import TrainAdapter
from ro_tts_train.init_from import weights_of

FRONTEND_NAME = "ro_tts_frontend"
DP_STRESS_SEED_SALT = "ro-tts/s5/dp_stress"
D1_INIT_SEED_SALT = "ro-tts/d1/dur_fm"
M1_INIT_SEED_SALT = "ro-tts/m1/sfm"
SPK_PROJ_SEED_SALT = "ro-tts/spk/proj"


def _derived_seed(salt: str, seed: int) -> int:
    """The first 8 bytes of sha256("<salt>/<seed>"), big-endian, as a 63-bit integer."""
    digest = hashlib.sha256(f"{salt}/{seed}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1


def dp_stress_seed(seed: int) -> int:
    """S5: the seed of the duration-predictor stress embedding, derived from the run seed (the same rule in both
    forks): the first 8 bytes of sha256("ro-tts/s5/dp_stress/<seed>"), big-endian, as a 63-bit integer."""
    return _derived_seed(DP_STRESS_SEED_SALT, seed)


def d1_init_seed(seed: int) -> int:
    """D1: the init seed of the OT-CFM duration head, derived from the run seed: the first 8 bytes of
    sha256("ro-tts/d1/dur_fm/<seed>"), big-endian, as a 63-bit integer (``dp_stress_seed``'s rule, another salt)."""
    return _derived_seed(D1_INIT_SEED_SALT, seed)


def m1_init_seed(seed: int) -> int:
    """M1 / M1-abl: the init seed of the SFM heads (``proj_mu``, ``proj_sfm``), derived from the run seed by
    ``dp_stress_seed``'s rule with another salt: the first 8 bytes of sha256("ro-tts/m1/sfm/<seed>"), big-endian, as a
    63-bit integer. Both arms share it, so their heads are bitwise equal at the same seed (M1 brief §3.2)."""
    return _derived_seed(M1_INIT_SEED_SALT, seed)


def spk_init_seed(seed: int) -> int:
    """SPK: the init seed of the projection ``spk_proj`` (shared by both SPK modes, so B's and C's are equal at the
    same run seed): the first 8 bytes of sha256("ro-tts/spk/proj/<seed>"), big-endian, as a 63-bit integer
    (``dp_stress_seed``'s rule, another salt)."""
    return _derived_seed(SPK_PROJ_SEED_SALT, seed)


def check_base(cfg: MatchaRunConfig, state: dict) -> SpeakerMap | None:
    """The speaker-map checks on an ``init_from`` source; returns the map it records.

    Refused: a base with the wrong speaker-map presence (a speaker arm needs one, the other arms refuse one)
    and an adaptation used as a base. :meth:`MatchaAdapter.check_init` adds the weight and arm checks.
    """
    base_map = SpeakerMap.from_checkpoint(state)
    if (base_map is not None) != (cfg.arm in SPEAKER_ARMS):
        what = "has a speaker map (a speaker-id base)" if base_map else "has no speaker map"
        raise ValueError(f"init_from {cfg.engine.init_from} {what}: not a base for arm {cfg.arm}")
    if base_map is not None and base_map.adapt_speaker is not None:
        raise ValueError(f"init_from {cfg.engine.init_from} is an adaptation of {base_map.adapt_speaker!r}, not a base")
    return base_map


class MatchaAdapter(TrainAdapter):
    def __init__(
        self,
        cfg: MatchaRunConfig,
        val_dataset=None,
        collate_fn=None,
        speakers: SpeakerMap | None = None,
        stress_labels=None,
        spk: SpkRun | None = None,
    ):
        """``stress_labels``: the loaded A4′ sidecar (``ro_tts_frontend.s2_labels.StressLabelStore``) of an S2 run
        (training, for the export metadata), refused unless its stress ids fit ``model.n_stress_ids`` (4: one row per
        id, unknown included; S2's ``n_stress``, S5's ``dp_stress.n``); the backend builds the model without.
        ``spk``: an SPK arm's training set-up (``matcha.train_engine.speaker_encoder``); the backend builds the model
        without (the export carries the table)."""
        if (speakers is None) != (cfg.model.n_spks == 1):
            raise ValueError(f"n_spks={cfg.model.n_spks} needs {'no ' if cfg.model.n_spks == 1 else 'a '}speaker map")
        want = cfg.data.stress_labels
        if stress_labels is not None and (want is None or stress_labels.sha256 != want.sha256):
            raise ValueError("the stress-label sidecar is not the one data.stress_labels names")
        if stress_labels is not None:
            stress_labels.check_n_stress(cfg.model.n_stress_ids)  # S5: the DP embedding's rows (dp_stress.n)
        if spk is not None and cfg.model.spk_enc is None:
            raise ValueError("a speaker-encoder set-up (spk) needs model.spk_enc")
        if spk is not None and (spk.adapt_row is not None) != self._adapting_map(speakers):
            raise ValueError("the speaker-encoder set-up is a base's or an adaptation's, the speaker map the other")
        self.cfg, self.speakers, self.stress_labels, self.spk = cfg, speakers, stress_labels, spk
        self._step = None  # SPK base training: the engine's step, from begin_step
        self.val_loader = None
        if val_dataset is not None:
            # as TextMelDataModule.val_dataloader, but in-process: a few batches don't pay for worker startup
            self.val_loader = torch.utils.data.DataLoader(
                val_dataset,
                batch_size=cfg.data.batch_size,
                shuffle=False,
                drop_last=False,  # A7 (f): every val item counts (per-item mean in validate)
                num_workers=0,
                collate_fn=collate_fn,
            )

    def build_model(self) -> torch.nn.Module:
        model_cfg = self.cfg.model.model_dump(by_alias=True)
        if self.speakers is not None:  # one embedding row per id (17 when adapting: the mean row)
            model_cfg["n_spks"] = self.speakers.n_rows
        if self.cfg.model.dp_stress is not None:  # S5: the embedding's seed, derived from the run seed
            model_cfg["dp_stress"] = model_cfg["dp_stress"] | {"seed": dp_stress_seed(self.cfg.seed)}
        if self.cfg.model.duration_predictor is not None:  # D1: the head's init seed, derived from the run seed
            model_cfg["duration_predictor"] = model_cfg["duration_predictor"] | {"seed": d1_init_seed(self.cfg.seed)}
        if self.cfg.model.sfm is not None:  # M1: the SFM heads' init seed, derived from the run seed
            model_cfg["sfm"] = model_cfg["sfm"] | {"seed": m1_init_seed(self.cfg.seed)}
        if self.cfg.model.spk_enc is not None:  # SPK: the projection's seed, derived from the run seed
            model_cfg["spk_enc"] = model_cfg["spk_enc"] | {"seed": spk_init_seed(self.cfg.seed)}
        model = hydra.utils.instantiate(model_cfg)
        if self.spk is not None and self.spk.table is not None and not model.spk_ref_table.is_meta:
            with torch.no_grad():  # a base run's table: the per-speaker renormalised train means (no draws)
                model.spk_ref_table.copy_(self.spk.table)
        return model

    def check_init(self, state: dict) -> None:
        """Refuse the engine's ``init_from`` source before anything is pinned (``ro_tts_train.init_from``; the
        engine itself refuses an unfinished run dir and a failed checksum): the speaker-map checks
        (:func:`check_base`), the base this run's speaker map was built from, weights that don't load strictly
        into this arm's model (dry run on the meta device, e.g. n_stress), a base that records another arm
        (engine exports carry the resolved config), and a base whose A4′ stress labeller isn't this run's
        (``ro_tts_frontend.s2_labels.check_base_labeller``): its export's ``frontend.stress_labeller`` presence must
        equal ``data.stress_labels`` being set and, when both exist, its sidecar sha256 and header must be this
        run's; an S2 run refuses a base that records no labeller (an engine checkpoint or bare weights, not an
        export). The labeller check needs the loaded sidecar, so it lives here, not in :func:`check_base` (which
        ``train_engine`` also runs before any data is read)."""
        base_map = check_base(self.cfg, state)
        if self._adapting() and base_map.speakers != self.speakers.speakers:
            raise ValueError(f"init_from {self.cfg.engine.init_from} has another speaker map than this run uses")
        if self.cfg.model.spk_enc is not None:
            self._check_spk_base(state)
        with torch.device("meta"):
            shell = self.build_model()
        shell.load_state_dict(self._base_weights(state), assign=True)  # strict: keys and shapes
        arm = (state.get("config") or {}).get("arm")
        if arm is not None and arm != self.cfg.arm:
            raise ValueError(f"init_from {self.cfg.engine.init_from} was trained for arm {arm}, not {self.cfg.arm}")
        # last: a base of another arm or weight shape is refused for that first (e.g. n_stress: stress_emb)
        labels = self.cfg.data.stress_labels
        check_base_labeller(
            state,
            self.stress_labels,
            sidecar_sha256=None if labels is None else labels.sha256,
            where=f"init_from {self.cfg.engine.init_from}",
        )

    def _check_spk_base(self, state: dict) -> None:
        """SPK: the base must record the same speaker-embedding cache (``data.spk_emb.sha256``), so E's version cannot
        change between base and adaptation (brief §3.6)."""
        meta = spk_meta_of(state)
        want = self.cfg.data.spk_emb.sha256
        if meta is None or meta.get("cache_manifest_sha256") != want:
            got = None if meta is None else meta.get("cache_manifest_sha256")
            raise ValueError(
                f"init_from {self.cfg.engine.init_from} records speaker-embedding cache {got!r}, this run's "
                f"data.spk_emb.sha256 is {want!r}"
            )

    def init_weights(self, model: torch.nn.Module, state: dict) -> None:
        """Weights only, from an export or engine checkpoint (``model``), a Lightning checkpoint (``state_dict``)
        or a bare state dict; strict. With an adaptation speaker, the base's speaker embedding gets the mean of
        its trained rows appended (SPK: and the table gets ē_K, ``spk_res`` a zero row)."""
        model.load_state_dict(self._base_weights(state))

    @staticmethod
    def _adapting_map(speakers: SpeakerMap | None) -> bool:
        return speakers is not None and speakers.adapt_speaker is not None

    def _adapting(self) -> bool:
        return self._adapting_map(self.speakers)

    def _base_weights(self, state: dict) -> dict:
        weights = weights_of(state)
        if not self._adapting():
            return weights
        weights = self.speakers.with_mean_row(weights)
        if self.cfg.model.spk_enc is None:
            return weights
        if self.spk is None:
            raise RuntimeError("an SPK adaptation needs its speaker-encoder set-up (ē_K): MatchaAdapter(spk=)")
        table = weights["spk_ref_table"]
        if table.shape[0] != len(self.speakers.speakers):
            raise ValueError(f"need the base's {len(self.speakers.speakers)} table rows, got {table.shape[0]}")
        out = weights | {"spk_ref_table": torch.cat([table, self.spk.adapt_row.to(table)[None]])}
        if "spk_res" in weights:  # fused: the new speaker's residual starts at zero
            res = weights["spk_res"]
            out["spk_res"] = torch.cat([res, torch.zeros_like(res[:1])])
        return out

    def configure_optimizer(self, model: torch.nn.Module) -> torch.optim.Optimizer:
        out = model.configure_optimizers()
        if "lr_scheduler" in out:
            raise NotImplementedError("Matcha's Lightning schedulers aren't ported to the engine path")
        return out["optimizer"]

    def state_dict(self) -> dict:
        """The speaker map, in every checkpoint (empty for the arms without speaker ids); SPK adds ``spk_ref``."""
        state = self.speakers.state() if self.speakers else {}
        return state if self.spk is None else state | {"spk_ref": self.spk.meta}

    def load_state_dict(self, state: dict) -> None:
        mine = self.state_dict()
        if state != mine:
            same_map = state | {"spk_ref": None} == mine | {"spk_ref": None}  # so SPK's spk_ref is what differs
            what = "spk_ref (the speaker-embedding cache or its rows)" if same_map else "speaker map"
            raise RuntimeError(f"{what} changed since the checkpoint")

    def export_state(self) -> dict:
        """Top-level keys of every export (M0-M1 brief, "Export metadata" and "Mel contract"): the speaker map
        with ``speaker_ids`` and ``n_spks`` (``n_spks: 1`` and no speaker keys without speaker ids), the
        frontend, the mel contract's sha256 and the mel normalisation (this run's data statistics). An S2 run on
        A4′ labels (research/26 A4 and A15) adds ``frontend.stress_labeller`` = ``{id, sha256, header}``: the sidecar
        header's labeller id, the sidecar's sha256 and its full header, which an inference-time labeller must
        reproduce."""
        from ro_tts_frontend import FRONTEND_VERSION  # pylint: disable=import-outside-toplevel

        data = self.cfg.data
        stats = data.data_statistics
        speakers = self.speakers.export_state() if self.speakers else {"n_spks": 1}
        if self.spk is not None:  # SPK: the K-isolation record (brief §3.6)
            speakers = speakers | {"spk_ref": self.spk.meta}
        frontend = {"name": FRONTEND_NAME, "version": FRONTEND_VERSION, "stress_mode": data.stress_mode}
        if data.stress_labels is not None:
            if self.stress_labels is None:
                raise RuntimeError("an S2 export needs the loaded stress-label sidecar (MatchaAdapter(stress_labels=))")
            frontend["stress_labeller"] = self.stress_labels.export_state()
        return speakers | {
            "frontend": frontend,
            "mel_contract_sha256": CONTRACT_V1.sha256,
            "mel_normalisation": MelNormalisation(kind="mean_std", mean=stats.mel_mean, std=stats.mel_std).model_dump(
                mode="json"
            ),
        }

    def begin_step(self, step: int) -> None:
        """The engine's hook, called right after the per-step reseed and before :meth:`training_step` with the engine's
        step (``ro_tts_train.TrainAdapter.begin_step``): SPK's x_ref draws are keyed on it."""
        self._step = step

    def add_spk_ref(self, batch: dict) -> dict:
        """SPK base training: the batch plus ``spk_ref``, the (B, 192) fp32 ê of each item's x_ref, on the batch's
        device, and the x_ref ids. No random generator is touched. The draw is keyed on the engine's data seed
        (``engine.data_seed``, which is the run seed unless set): x_ref is training-time randomness, which the engine
        contract puts under ``data_seed`` with the data order (M0-M1 engine brief, split seeds). Registered runs leave
        ``data_seed`` unset, so their key is the run seed, as SPK brief §3.4 writes it."""
        if self._step is None:
            raise RuntimeError(
                "SPK base training draws x_ref per (seed, step, item): the engine must call begin_step(step) before "
                "training_step (ro_tts_train.TrainAdapter.begin_step)"
            )
        spks = batch["spks"]
        refs = self.spk.sampler.draw(self.cfg.engine.effective_data_seed, self._step, batch["ids"], spks.tolist())
        vectors = self.spk.store.vectors(refs).to(spks.device, non_blocking=True)
        return batch | {"spk_ref": vectors, "spk_ref_ids": refs}

    def training_step(self, model: torch.nn.Module, batch: Any) -> tuple[torch.Tensor, dict[str, Any]]:
        if self.spk is None and self.cfg.model.spk_enc is not None:
            raise RuntimeError("an SPK arm trains with its speaker-encoder set-up (table, x_ref): MatchaAdapter(spk=)")
        logs = {}
        if self.spk is not None and self.spk.sampler is not None:  # SPK base: x_ref (adaptation: the new speaker's row)
            batch = self.add_spk_ref(batch)
            logs["spk/xref_digest"] = xref_digest(batch["spk_ref_ids"])
        losses, stats = model.get_losses_and_stats(batch)  # M1's sfm/* statistics are logged, never summed
        if self.spk is not None:
            with torch.no_grad():  # the logged scale of the speaker vector (brief §10.2: a stated confound)
                spks = batch["spks"].long()
                logs["spk/norm"] = model._speaker_vector(spks, batch.get("spk_ref")).norm(dim=1).mean()
                if model.spk_res is not None:
                    logs["spk/res_norm"] = model.spk_res[spks].norm(dim=1).mean()
        return sum(losses.values()), losses | stats | logs  # exactly BaseLightningClass.training_step's total

    def validate(self, model: torch.nn.Module, step: int) -> dict[str, float] | None:
        if self.val_loader is None:
            return None
        from accelerate.utils import send_to_device  # pylint: disable=import-outside-toplevel

        # Same flow-matching noise at every validation, so successive values are comparable. The engine
        # restores the training RNG afterwards.
        torch.manual_seed(self.cfg.seed)
        device = next(model.parameters()).device
        sums: dict[str, Any] = {}
        items = 0
        # No compilation here: the engine runs this hook with torch._dynamo disabled (Engine._validate).
        for batch in self.val_loader:
            b = len(batch["x"])
            losses = model.get_losses(send_to_device(batch, device))
            losses["loss"] = sum(losses.values())
            for k, v in losses.items():
                # A7 (f): weighted by the batch's item count, so a short last batch counts per item. With full
                # batches of a power-of-two size (every configured run: 64 val rows) this is bitwise the old mean.
                sums[k] = sums.get(k, 0) + v.detach() * b  # stays on the device: no sync per batch
            items += b
        return {k: float(v) / items for k, v in sums.items()} if items else None
