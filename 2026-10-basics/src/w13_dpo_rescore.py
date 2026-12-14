"""Score W13 pair 2 before and after two updates, with one fixed reference."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from peft import PeftModel, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

from w13_dpo_smoke import read_pairs


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(trainer, policy, batch, labels):
    totals = {}

    def capture(model, inputs, kwargs, output):
        assert not model.training and not torch.is_grad_enabled()
        assert torch.equal(kwargs["labels"], labels)
        # The trainer scores each next token using the shifted labels.
        totals[model.active_adapter] = output.log_probs[:, -(labels.shape[1] - 1):].sum(dim=1)

    trainer._metrics["eval"].clear()
    hook = policy.register_forward_hook(capture, with_kwargs=True)
    try:
        with torch.inference_mode(), trainer.accelerator.autocast():
            loss = trainer.compute_loss(policy, batch)
            assert torch.isfinite(loss)
            rewards = trainer.beta * (totals["default"] - totals["ref"])
            chosen, rejected = rewards.tolist()
            margin = (rewards[0] - rewards[1]).item()
            for key, value in (("chosen", chosen), ("rejected", rejected), ("margins", margin)):
                assert trainer._metrics["eval"][f"rewards/{key}"] == [value]
    finally:
        hook.remove()
    return {
        "chosen": chosen, "rejected": rejected, "margin": margin,
        "policy_logps": totals["default"].tolist(), "reference_logps": totals["ref"].tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="A new JSON file for evaluation results")
    parser.add_argument("--updated", type=Path, default=Path("outputs/w13_dpo_smoke/final"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must name a new file")

    out = Path("outputs")
    data = out / "w13_preference.jsonl"
    audit = json.loads((args.updated.parent / "audit.json").read_text(encoding="utf-8"))
    assert audit["steps"] == 2 and audit["data_sha256"] == sha256(data)
    start = Path(audit["start_checkpoint"])
    assert json.loads((start / "trainer_state.json").read_text(encoding="utf-8"))["global_step"] == 200
    start_weights = start / "adapter_model.safetensors"
    final_weights = args.updated / "adapter_model.safetensors"
    fingerprints = {str(p): sha256(p) for p in (data, start_weights, final_weights)}

    tok = AutoTokenizer.from_pretrained(audit["base"], local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        audit["base"], dtype=torch.bfloat16, local_files_only=True,
    )
    policy = PeftModel.from_pretrained(base, str(start), is_trainable=True, local_files_only=True)
    config = DPOConfig(
        output_dir=str(args.out.parent), max_length=192, truncation_mode="keep_start",
        beta=0.1, per_device_train_batch_size=1, bf16=True, save_strategy="no",
        report_to="none", sync_ref_model=False, precompute_ref_log_probs=False,
    )
    trainer = DPOTrainer(
        model=policy, ref_model=None, args=config, processing_class=tok, train_dataset=read_pairs(data),
    )
    policy.eval().requires_grad_(False)
    initial, updated = load_file(str(start_weights)), load_file(str(final_weights))

    def assert_adapter(name, expected):
        state = get_peft_model_state_dict(policy, adapter_name=name)
        assert state.keys() == expected.keys()
        assert all(torch.equal(state[key].detach().cpu(), value) for key, value in expected.items())

    assert_adapter("default", initial)
    assert_adapter("ref", initial)
    assert any(not torch.equal(initial[key], updated[key]) for key in initial)
    batch = trainer._prepare_inputs(trainer.data_collator([trainer.train_dataset[1]]))
    labels = batch["input_ids"].masked_fill(batch["completion_mask"] == 0, -100)
    counts = {}
    for side, row in zip(("chosen", "rejected"), labels[:, 1:]):
        ids = row[row != -100].tolist()
        counts[side] = len(ids)
        expected = audit["loss_label_audit"][side]
        assert counts[side] == expected["tokens"]
        assert tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False) == expected["decoded"]

    before = score(trainer, policy, batch, labels)
    set_peft_model_state_dict(policy, updated, adapter_name="default")
    assert_adapter("default", updated)
    assert_adapter("ref", initial)
    after = score(trainer, policy, batch, labels)
    assert before["reference_logps"] == after["reference_logps"]
    assert trainer.state.global_step == 0
    assert all(sha256(Path(path)) == digest for path, digest in fingerprints.items())

    result = {
        "pair": 2, "beta": config.beta, "max_length": config.max_length,
        "truncation_mode": config.truncation_mode, "mode": "eval / inference_mode",
        "loss_label_counts": counts, "input_sha256": fingerprints,
        "before": before, "after": after,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
