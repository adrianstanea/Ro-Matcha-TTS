"""A7 (f) (docs/collab/contract/A7-batch-brief.md §1): the validation loader keeps a short last batch and the val losses
are averaged per item. Gates-first: red at the pre-change commit (drop_last=True, per-batch averaging); bitwise
unchanged at 64 val rows with batch 16 and 4 (every configured run)."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_speakers import cfg  # noqa: E402

from matcha.adapter import MatchaAdapter  # noqa: E402


class _Items(torch.utils.data.Dataset):
    def __init__(self, values):
        self.values = values

    def __len__(self):
        return len(self.values)

    def __getitem__(self, i):
        return {"x": self.values[i : i + 1]}


def _collate(items):
    return {"x": torch.cat([it["x"] for it in items])}


class _Model(torch.nn.Module):
    """Per-batch losses are means over the batch's items, as Matcha's get_losses."""

    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))

    def get_losses(self, batch):
        x = batch["x"]
        return {"prior_loss": x.mean(), "diff_loss": (x * x).mean()}


def _validate(values, batch_size):
    adapter = MatchaAdapter(cfg("experiment=round1", f"data.batch_size={batch_size}"), val_dataset=_Items(values),
                            collate_fn=_collate)
    return adapter.validate(_Model(), 0)


def test_every_val_item_counted_once():
    values = torch.arange(10, dtype=torch.float32)  # 10 items, batch 4: the last batch has 2
    out = _validate(values, 4)
    assert out["prior_loss"] == pytest.approx(float(values.mean()))
    assert out["diff_loss"] == pytest.approx(float((values * values).mean()))


@pytest.mark.parametrize("batch_size", [16, 4])
def test_full_batches_bitwise_unchanged(batch_size):
    values = torch.randn(64, generator=torch.Generator().manual_seed(7))
    out = _validate(values, batch_size)
    # the pre-change computation: float32 sum of the per-batch means, then / the number of batches
    model, sums = _Model(), {}
    batches = [values[i : i + batch_size] for i in range(0, 64, batch_size)]
    for b in batches:
        losses = model.get_losses({"x": b})
        losses["loss"] = sum(losses.values())
        for k, v in losses.items():
            sums[k] = sums.get(k, 0) + v.detach()
    expected = {k: float(v) / len(batches) for k, v in sums.items()}
    assert out == expected
