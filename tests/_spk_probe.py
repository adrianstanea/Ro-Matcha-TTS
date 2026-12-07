"""SPK gate D0 probe (docs/collab/contract/SPK-brief.md §6): what "flag off is bitwise the base commit" compares.

It imports nothing the base commit (Ro-Matcha-TTS ``fa95827``) lacks, so the same file run at the base and at the SPK
code gives comparable values. tests/test_spk.py pins the base's values (computed by running this file as a script in a
``git archive`` of fa95827 with this file added, in bogdan/ro-tts-matcha:latest on staria, CPU) and recomputes them.
It is tests/_m1_probe.py of the M1 arm (Ro-Matcha-TTS c162781) with another synthesis item id, so the values are this
gate's own record.

For each arm (round1, round1_marks, round1_spk, round2_s2, round2_s5, h31_b1), after ``accelerate.utils.set_seed(1)``
as the engine does:

- ``state``: sha256 over (name, dtype, shape, bytes) of every ``state_dict`` entry, in order;
- ``rng``: sha256 of the global CPU RNG state right after the build;
- ``step0``: train mode, a fixed ragged batch of 3 (with the arm's speaker ids, stress ids or word features), global
  seed 5: the three losses, every parameter gradient after ``backward`` of their sum, and the RNG state afterwards;
- ``synth``: eval mode, ``synthesise`` of the same batch with the decoder generator seeded from
  ``item_seed(7, "spk-d0-item")`` (NFE 3, temperature 0.667, global seed 123 before): every output tensor but ``rtf``,
  and the global RNG state afterwards.

    python tests/_spk_probe.py   # prints {arm: {state, rng, step0, synth}} as JSON, and where matcha was imported from
"""

import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SEED = 1
ARMS = ("round1", "round1_marks", "round1_spk", "round2_s2", "round2_s5", "h31_b1")
SINGLE_SPEAKER = ("round1", "round1_marks")
SPEAKERS = tuple(f"s{i:02d}" for i in range(16))
LABELS = "data.stress_labels={sidecar:'/store/stress/labels.jsonl',sha256:'" + "0" * 64 + "'}"
EXTRA = {
    "round2_s2": [LABELS],
    "round2_s5": [LABELS],
    "h31_b1": [
        "data.word_features.zscore_stats=" + "a" * 64, "data.word_features.cache_key=" + "b" * 64,
        "data.word_features.train_shard=/tmp/none.safetensors", "data.word_features.valid_shard=/tmp/none.safetensors",
    ],
}  # fmt: skip
SYNTH_ITEM = "spk-d0-item"


def _sha(chunks) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c)
    return h.hexdigest()


def tensor_bytes(name: str, value: torch.Tensor):
    yield f"{name}\0{value.dtype}\0{tuple(value.shape)}\0".encode()
    yield value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def fingerprint(named) -> str:
    return _sha(c for name, value in named for c in tensor_bytes(name, value))


def cfg(arm: str, *extra: str):
    from hydra import compose, initialize_config_dir
    from matcha.train_engine import load_config

    overrides = [f"experiment={arm}", f"seed={SEED}", *EXTRA.get(arm, []), *extra]
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        return load_config(compose("train_engine.yaml", overrides=overrides))


def speakers(n_spks: int):
    """The 16-speaker map of the speaker arms; None for the single-speaker arms (``n_spks`` 1)."""
    from ro_tts_data.speakers import SpeakerMap

    return None if n_spks == 1 else SpeakerMap.build(SPEAKERS, n_spks=16, val_speakers=SPEAKERS[:3])


def build(arm: str, *extra: str):
    """(config, model, global CPU RNG state right after the build), as the engine builds: set_seed, then the adapter."""
    from accelerate.utils import set_seed
    from matcha.adapter import MatchaAdapter

    c = cfg(arm, *extra)
    set_seed(c.seed)
    model = MatchaAdapter(c, speakers=speakers(c.model.n_spks)).build_model()
    return c, model, torch.get_rng_state()


def batch_for(arm: str) -> dict:
    """A fixed ragged batch of 3 (padded as the collate pads), plus the arm's extra inputs: speaker ids (None for the
    single-speaker arms), per-token stress ids 0-3 (S2: the encoder's; S5: the duration predictor's, both through
    ``stress``) or H3.1 word features."""
    g = torch.Generator().manual_seed(7)
    x_lengths, y_lengths = torch.tensor([11, 7, 9]), torch.tensor([40, 24, 33])
    x = torch.randint(1, 178, (3, 11), generator=g)
    y = 2.0 * torch.randn(3, 80, 40, generator=g)
    for i in range(3):
        x[i, x_lengths[i] :] = 0
        y[i, :, y_lengths[i] :] = 0.0
    spks = None if arm in SINGLE_SPEAKER else torch.tensor([0, 5, 15])
    b = {"x": x, "x_lengths": x_lengths, "y": y, "y_lengths": y_lengths, "spks": spks}
    if arm in ("round2_s2", "round2_s5"):
        stress = torch.randint(0, 4, x.shape, generator=g)
        for i in range(3):
            stress[i, x_lengths[i] :] = 0
        b["stress"] = stress
    if arm == "h31_b1":
        n_words = 4
        feats = torch.randn(3, n_words + 1, 768, generator=g)
        feats[:, 0] = 0.0  # row 0: no word
        idx = torch.randint(0, n_words + 1, x.shape, generator=g)
        for i in range(3):
            idx[i, x_lengths[i] :] = 0
        b["word_feats"], b["word_idx"] = feats, idx
    return b


def step0(model, b: dict) -> str:
    model.train()
    torch.manual_seed(5)
    dur, prior, diff = model(**b)[:3]
    (dur + prior + diff).backward()
    named = [("dur", dur), ("prior", prior), ("diff", diff)]
    named += sorted((n, p.grad) for n, p in model.named_parameters() if p.grad is not None)
    return _sha([fingerprint(named).encode(), torch.get_rng_state().numpy().tobytes()])


def synth(model, b: dict) -> str:
    from ro_tts_infer.backend import item_seed

    model.eval()
    torch.manual_seed(123)
    extra = {k: b[k] for k in ("stress", "word_feats", "word_idx") if k in b}
    out = model.synthesise(
        b["x"], b["x_lengths"], n_timesteps=3, temperature=0.667, spks=b["spks"],
        generator=torch.Generator().manual_seed(item_seed(7, SYNTH_ITEM)), **extra,
    )  # fmt: skip
    named = sorted((k, v) for k, v in out.items() if k != "rtf")
    return _sha([fingerprint(named).encode(), torch.get_rng_state().numpy().tobytes()])


def probe(arm: str) -> dict:
    _, model, rng = build(arm)
    state = fingerprint(model.state_dict().items())
    b = batch_for(arm)
    return {
        "state": state,
        "rng": hashlib.sha256(rng.numpy().tobytes()).hexdigest(),
        "step0": step0(model, b),
        "synth": synth(model, b),
    }


if __name__ == "__main__":
    import matcha

    print(f"# matcha imported from {matcha.__file__}; torch {torch.__version__}", file=sys.stderr)
    print(json.dumps({arm: probe(arm) for arm in ARMS}, indent=1))
