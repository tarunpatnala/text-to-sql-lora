"""Uses a tiny random model with the real architecture, so no download is needed."""

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch.nn.functional import cross_entropy
from transformers import Qwen3Config, Qwen3ForCausalLM

from text_to_sql.evaluate import mcnemar, score, wants_order
from text_to_sql.train import IGNORE, answer_loss, collate, schedule


@pytest.fixture
def model():
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
    )
    lora = LoraConfig(task_type="CAUSAL_LM", r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"])
    return get_peft_model(Qwen3ForCausalLM(config), lora)


ROWS = [([5, 6, 7, 8], [IGNORE, IGNORE, 7, 8]), ([9, 10, 11], [IGNORE, 10, 11])]


def test_loss_matches_the_textbook_version(model):
    model.eval()
    ids, labels, mask = collate(ROWS, pad=0)
    loss, count = answer_loss(model, ids, labels, mask)
    logits = model(input_ids=ids, attention_mask=mask).logits
    full = cross_entropy(logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten(), reduction="sum")
    assert count == 4 and loss.item() == pytest.approx(full.item(), rel=1e-4)


def test_only_lora_learns_and_merging_keeps_the_answers(model):
    batch = collate(ROWS, pad=0)
    frozen = {n: p.clone() for n, p in model.named_parameters() if not p.requires_grad}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
    first = None
    for _ in range(30):
        loss, count = answer_loss(model, *batch)
        first = first or loss.item()
        (loss / count).backward()
        optimizer.step()
        optimizer.zero_grad()
    assert loss.item() < first
    assert all(torch.equal(p, frozen[n]) for n, p in model.named_parameters() if n in frozen)

    model.eval()
    before = model(input_ids=batch[0]).logits
    torch.testing.assert_close(model.merge_and_unload()(input_ids=batch[0]).logits, before)


def test_schedule():
    rates = [schedule(s, 100, 10) for s in range(101)]
    assert max(rates) == 1.0 and rates[0] == 0.1 and rates[100] == pytest.approx(0)


def test_mcnemar():
    assert mcnemar(0, 0) == 1.0
    assert mcnemar(5, 5) == 1.0
    assert mcnemar(10, 0) == pytest.approx(2 / 2**10)
    assert mcnemar(900, 100) < 1e-100


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ("SELECT a FROM t", False),
        ("SELECT a FROM t ORDER BY ROUND(AVG(a), 2) DESC", True),
        ("SELECT RANK() OVER (ORDER BY a) FROM t", False),
        ("SELECT * FROM (SELECT a FROM t ORDER BY MAX(a) LIMIT 1)", False),
    ],
)
def test_wants_order(sql, expected):
    assert wants_order(sql) is expected


def test_score():
    from text_to_sql.data import Example

    setup = "CREATE TABLE t (a INT); INSERT INTO t VALUES (1), (2);"
    plain = Example("", "", "SELECT a FROM t", setup, "")
    ranked = Example("", "", "SELECT a FROM t ORDER BY a", setup, "")
    assert score(plain, "SELECT a FROM t ORDER BY a DESC") == "correct"
    assert score(ranked, "SELECT a FROM t ORDER BY a DESC") == "wrong"
    assert score(plain, "DROP TABLE t") == "invalid"
