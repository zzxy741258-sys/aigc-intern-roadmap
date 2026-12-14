"""Run two TRL DPO updates and audit the answer labels and frozen reference."""

import argparse
import hashlib
import json
import math
from importlib.metadata import version
from pathlib import Path

import torch
from datasets import Dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import DPOConfig, DPOTrainer


def read_pairs(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    assert len(rows) == 2
    return Dataset.from_list([
        {
            "prompt": [{"role": "user", "content": row["prompt"]}],
            "chosen": [{"role": "assistant", "content": row["chosen"]}],
            "rejected": [{"role": "assistant", "content": row["rejected"]}],
        }
        for row in rows
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    output = parser.parse_args().out
    output.mkdir(parents=True, exist_ok=False)

    data_path = Path("outputs/w13_preference.jsonl")
    dataset = read_pairs(data_path)
    base_path = "models/qwen2.5-0.5b-instruct"
    checkpoint = "outputs/w12_lora_r8/checkpoint-200"
    versions = {name: version(name) for name in
                ("trl", "transformers", "peft", "torch", "accelerate", "datasets")}
    set_seed(42)
    tok = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(base_path, dtype=torch.bfloat16, local_files_only=True)
    policy = PeftModel.from_pretrained(base, checkpoint, is_trainable=True, local_files_only=True)
    args = DPOConfig(
        output_dir=str(output), max_steps=2, per_device_train_batch_size=1,
        gradient_accumulation_steps=1, max_length=192, truncation_mode="keep_start",
        beta=0.1, learning_rate=5e-5, lr_scheduler_type="constant",
        optim="adamw_torch", bf16=True, seed=42, logging_steps=1,
        logging_nan_inf_filter=False, save_strategy="no", report_to="none",
        sync_ref_model=False, precompute_ref_log_probs=False,
    )
    trainer = DPOTrainer(
        model=policy, ref_model=None, args=args, processing_class=tok, train_dataset=dataset,
    )
    params = dict(policy.named_parameters())
    trainable = {name for name, p in params.items() if p.requires_grad}
    assert trainable and all(".default." in name for name in trainable)
    assert trainer.ref_model is None and "ref" in policy.peft_config
    reference = {name for name in params if ".ref." in name}
    assert reference == {name.replace(".default.", ".ref.") for name in trainable}
    assert all(torch.equal(params[name], params[name.replace(".default.", ".ref.")])
               for name in trainable)
    initial = {name: params[name].detach().cpu().clone() for name in trainable | reference}

    target_prefix = trainer.train_dataset[1]["prompt_ids"]
    audit = {}
    forwards = []

    def audit_forward(model, inputs, kwargs):
        del inputs
        update = trainer.state.global_step + 1
        forwards.append({"update": update, "adapter": model.active_adapter,
                         "grad_enabled": torch.is_grad_enabled()})
        if model.active_adapter != "default":
            return
        ids = kwargs["input_ids"]
        if ids[0, :len(target_prefix)].tolist() != target_prefix:
            return
        labels = kwargs["labels"][:, 1:]  # the model scores the next token
        assert labels.shape[0] == 2  # one chosen and one rejected
        audit["update"] = update
        for side, label_ids, needle in zip(("chosen", "rejected"), labels, ("90mmHg", "140mmHg")):
            supervised = label_ids[label_ids != -100].tolist()
            text = tok.decode(supervised, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            assert needle in text, (side, needle, text)
            audit[side] = {"tokens": len(supervised), "decoded": text, "retained": needle}
        print("Second preference pair, verified loss labels:", json.dumps(audit, ensure_ascii=False))

    hook = policy.register_forward_pre_hook(audit_forward, with_kwargs=True)
    try:
        trainer.train()
    finally:
        hook.remove()

    assert trainer.state.global_step == 2 and audit
    assert forwards == [
        {"update": step, "adapter": name, "grad_enabled": train}
        for step in (1, 2) for name, train in (("default", True), ("ref", False))
    ]
    optimizer_param_ids = {id(p) for group in trainer.optimizer.param_groups for p in group["params"]}
    assert optimizer_param_ids == {id(params[name]) for name in trainable}
    assert all(torch.equal(params[name].detach().cpu(), initial[name]) for name in reference)
    name = next(name for name in sorted(trainable) if name.endswith("layers.0.self_attn.q_proj.lora_B.default.weight"))
    delta = (params[name].detach().cpu() - initial[name]).abs()
    assert torch.isfinite(delta).all() and delta.max().item() > 0
    steps = [item for item in trainer.state.log_history if "loss" in item]
    assert [item["step"] for item in steps] == [1, 2]
    assert all(math.isfinite(item[k]) for item in steps for k in ("loss", "rewards/margins"))
    results = {
        "versions": versions, "base": base_path, "start_checkpoint": checkpoint,
        "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "steps": trainer.state.global_step, "loss_logs": steps,
        "loss_label_audit": audit, "actual_forwards": forwards,
        "reference_tensors_unchanged": len(reference),
        "parameter_check": {"name": name, "changed_elements": delta.count_nonzero().item(),
                            "total_elements": delta.numel(), "max_abs_diff": delta.max().item()},
    }
    trainer.state.save_to_json(str(output / "trainer_state.json"))
    policy.save_pretrained(output / "final", selected_adapters=["default"])
    (output / "audit.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
