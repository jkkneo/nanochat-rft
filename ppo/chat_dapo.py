"""
DAPO-style policy optimization on GSM8K.

This script starts from scripts/chat_rl.py and adds the DAPO-style pieces used
in the accompanying article:

1. Dynamic sampling: skip prompts whose sampled rewards are all equal.
2. Record log pi_old during rollout so a ratio can be computed.
3. Use an asymmetric clipped policy objective with clip_low / clip_high.
4. Add a small sampled-token entropy bonus to keep exploration alive.

It is still an on-policy, lightweight GSM8K RFT script. It does not train a
value head and does not use a frozen reference model.

1 GPU:
python -m ppo.chat_dapo

8 GPUs:
torchrun --standalone --nproc_per_node=8 -m ppo.chat_dapo -- --run=default
"""

import argparse
import itertools
import os
from contextlib import nullcontext

import torch
import torch.distributed as dist
import wandb

from nanochat.checkpoint_manager import save_checkpoint, load_model
from nanochat.common import compute_init, compute_cleanup, print0, get_base_dir, DummyWandb, autodetect_device_type
from nanochat.engine import Engine
from tasks.gsm8k import GSM8K

# -----------------------------------------------------------------------------
# CLI arguments
parser = argparse.ArgumentParser(description="DAPO-style reinforcement learning on GSM8K")
# Logging
parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
# Runtime
parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
parser.add_argument("--dtype", type=str, default="bfloat16", help="float32|bfloat16")
# Model loading
parser.add_argument("--model-tag", type=str, default=None, help="model tag to load from")
parser.add_argument("--model-step", type=int, default=None, help="model step to load from")
# Training horizon
parser.add_argument("--num-epochs", type=int, default=1, help="number of epochs over GSM8K")
# Batch sizes / sampling
parser.add_argument("--device-batch-size", type=int, default=8, help="max batch size per forward pass")
parser.add_argument("--examples-per-step", type=int, default=16, help="total examples per optimization step across all ranks")
parser.add_argument("--num-samples", type=int, default=16, help="number of samples per example/question")
# Generation
parser.add_argument("--max-new-tokens", type=int, default=256, help="max tokens to generate per sample")
parser.add_argument("--temperature", type=float, default=1.0, help="sampling temperature")
parser.add_argument("--top-k", type=int, default=50, help="top-k sampling (0 = disabled)")
# Optimization
parser.add_argument("--embedding-lr", type=float, default=0.2, help="learning rate for embedding parameters (Adam)")
parser.add_argument("--unembedding-lr", type=float, default=0.004, help="learning rate for unembedding parameters (Adam)")
parser.add_argument("--matrix-lr", type=float, default=0.02, help="learning rate for matrix parameters (Muon)")
parser.add_argument("--weight-decay", type=float, default=0.0, help="weight decay for embedding/unembedding parameters (Adam)")
parser.add_argument("--init-lr-frac", type=float, default=0.05, help="initial LR as fraction of base LR")
# Evaluation / checkpointing
parser.add_argument("--eval-every", type=int, default=60, help="evaluate pass@k every N steps")
parser.add_argument("--eval-examples", type=int, default=400, help="number of examples for pass@k evaluation")
parser.add_argument("--save-every", type=int, default=60, help="save checkpoint every N steps")
# DAPO hyperparameters
parser.add_argument("--clip-low", type=float, default=0.2, help="lower ratio clip: ratio >= 1 - clip_low")
parser.add_argument("--clip-high", type=float, default=0.28, help="upper ratio clip: ratio <= 1 + clip_high")
parser.add_argument("--entropy-coef", type=float, default=0.001, help="sampled-token entropy bonus coefficient")
args = parser.parse_args()
user_config = vars(args).copy()

assert args.num_samples % args.device_batch_size == 0, "num_samples must be divisible by device_batch_size"
# -----------------------------------------------------------------------------

# Init compute/precision
device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
master_process = ddp_rank == 0
ptdtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
autocast_ctx = torch.amp.autocast(device_type=device_type, dtype=ptdtype) if device_type == "cuda" else nullcontext()

# wandb logging init
use_dummy_wandb = args.run == "dummy" or not master_process
wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="nanochat-rl", name=args.run, config=user_config)

# Init model and tokenizer
model, tokenizer, meta = load_model("sft", device, phase="eval", model_tag=args.model_tag, step=args.model_step)
engine = Engine(model, tokenizer)

# -----------------------------------------------------------------------------
# Rollout / sampling generator loop that yields batches of examples for training

train_task = GSM8K(subset="main", split="train")
val_task = GSM8K(subset="main", split="test")
num_steps = (len(train_task) // args.examples_per_step) * args.num_epochs
print0(f"Calculated number of steps: {num_steps}")


@torch.no_grad()
def get_batch(step_ref: list):
    assistant_end = tokenizer.encode_special("<|assistant_end|>")
    rank_indices = range(ddp_rank, len(train_task), ddp_world_size)
    for example_idx in itertools.cycle(rank_indices):

        conversation = train_task[example_idx]
        tokens = tokenizer.render_for_completion(conversation)
        prefix_length = len(tokens)

        model.eval()
        generated_token_sequences = []
        masks = []
        num_sampling_steps = args.num_samples // args.device_batch_size
        for sampling_step in range(num_sampling_steps):
            seed = hash((step_ref[0], example_idx, sampling_step)) & 0x7FFFFFFF
            with autocast_ctx:
                generated_token_sequences_batch, masks_batch = engine.generate_batch(
                    tokens,
                    num_samples=args.device_batch_size,
                    max_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    seed=seed,
                )
            generated_token_sequences.extend(generated_token_sequences_batch)
            masks.extend(masks_batch)

        rewards = []
        for sample_tokens in generated_token_sequences:
            generated_tokens = sample_tokens[prefix_length:]
            generated_text = tokenizer.decode(generated_tokens)
            reward = train_task.reward(conversation, generated_text)
            rewards.append(reward)
        rewards = torch.tensor(rewards, dtype=torch.float, device=device)

        # Dynamic sampling: all-correct and all-wrong prompts have no group-relative signal.
        if rewards.max() == rewards.min():
            continue

        max_length = max(len(seq) for seq in generated_token_sequences)
        padded_generated_token_sequences = [
            seq + [assistant_end] * (max_length - len(seq)) for seq in generated_token_sequences
        ]
        padded_masks = [mask + [0] * (max_length - len(mask)) for mask in masks]
        ids = torch.tensor(padded_generated_token_sequences, dtype=torch.long, device=device)
        mask_ids = torch.tensor(padded_masks, dtype=torch.long, device=device)

        inputs = ids[:, :-1]
        targets = ids[:, 1:].clone()
        targets[mask_ids[:, 1:] == 0] = -1

        mu = rewards.mean()
        advantages = rewards - mu

        with autocast_ctx:
            logp_old_nll = model(inputs, targets, loss_reduction="none")
        logp_old = -logp_old_nll.view_as(inputs)

        yield generated_token_sequences, inputs, targets, rewards, advantages, logp_old


# -----------------------------------------------------------------------------
# Simple evaluation loop for GSM8K pass@k
def run_gsm8k_eval(task, tokenizer, engine,
    max_examples=None,
    num_samples=1,
    max_completion_tokens=256,
    temperature=0.0,
    top_k=50
):
    """
    Evaluates GSM8K task and returns a list of records of evaluation outcomes.
    In a distributed setting, all ranks cooperate but this function will NOT
    do the reduction across ranks. This is the responsibility of the caller.
    """
    max_examples = min(max_examples, len(task)) if max_examples is not None else len(task)
    for idx in range(ddp_rank, max_examples, ddp_world_size):
        conversation = task[idx]
        tokens = tokenizer.render_for_completion(conversation)
        prefix_length = len(tokens)
        assert num_samples <= args.device_batch_size
        generated_token_sequences, masks = engine.generate_batch(
            tokens,
            num_samples=num_samples,
            max_tokens=max_completion_tokens,
            temperature=temperature,
            top_k=top_k
        )
        outcomes = []
        for sample_tokens in generated_token_sequences:
            generated_tokens = sample_tokens[prefix_length:]
            generated_text = tokenizer.decode(generated_tokens)
            is_correct = task.evaluate(conversation, generated_text)
            outcomes.append({"is_correct": is_correct})
        yield {"idx": idx, "outcomes": outcomes}


# -----------------------------------------------------------------------------
# Training loop

optimizer = model.setup_optimizer(
    unembedding_lr=args.unembedding_lr,
    embedding_lr=args.embedding_lr,
    matrix_lr=args.matrix_lr,
    weight_decay=args.weight_decay,
)

for group in optimizer.param_groups:
    group["lr"] = group["lr"] * args.init_lr_frac
    group["initial_lr"] = group["lr"]


def get_lr_multiplier(it):
    return 1.0 - it / num_steps


print0(f"Total sequences per step: {args.examples_per_step * args.num_samples}")
assert args.examples_per_step % ddp_world_size == 0, "Desired examples per step must be divisible by the number of ranks"
examples_per_rank = args.examples_per_step // ddp_world_size
print0(f"Calculated examples per rank: {examples_per_rank}")
print0(f"DAPO clip_low={args.clip_low}, clip_high={args.clip_high}, entropy_coef={args.entropy_coef}")

step_ref = [0]
batch_iterator = get_batch(step_ref)
for step in range(num_steps):
    step_ref[0] = step

    if step % args.eval_every == 0:
        model.eval()
        passk = torch.zeros(args.device_batch_size, device=device)
        with autocast_ctx:
            records_iter = run_gsm8k_eval(
                val_task,
                tokenizer,
                engine,
                num_samples=args.device_batch_size,
                max_examples=args.eval_examples,
                temperature=1.0,
            )
            records = list(records_iter)
        for k in range(1, args.device_batch_size + 1):
            passk[k - 1] = sum(any(o["is_correct"] for o in r["outcomes"][:k]) for r in records)
        num_records = torch.tensor(len(records), dtype=torch.long, device=device)
        if ddp:
            dist.all_reduce(num_records, op=dist.ReduceOp.SUM)
            dist.all_reduce(passk, op=dist.ReduceOp.SUM)
        passk = passk / num_records.item()
        print_passk = [f"Pass@{k}: {passk[k - 1].item():.4f}" for k in range(1, args.device_batch_size + 1)]
        print0(f"Step {step} | {', '.join(print_passk)}")
        log_passk = {f"pass@{k}": passk[k - 1].item() for k in range(1, args.device_batch_size + 1)}
        wandb_run.log({"step": step, **log_passk})

    rewards_list = []
    sequence_lengths = []
    clip_frac_list = []
    for example_step in range(examples_per_rank):
        sequences_all, inputs_all, targets_all, rewards_all, advantages_all, logp_old_all = next(batch_iterator)

        model.train()
        assert inputs_all.size(0) % args.device_batch_size == 0
        num_passes = inputs_all.size(0) // args.device_batch_size
        for pass_idx in range(num_passes):
            b0, b1 = pass_idx * args.device_batch_size, (pass_idx + 1) * args.device_batch_size
            inputs = inputs_all[b0:b1]
            targets = targets_all[b0:b1]
            rewards = rewards_all[b0:b1]
            advantages = advantages_all[b0:b1]
            logp_old = logp_old_all[b0:b1]

            with autocast_ctx:
                logp_new_nll = model(inputs, targets, loss_reduction="none")
            logp_new = -logp_new_nll.view_as(inputs)

            valid_mask = (targets >= 0).float()
            num_valid = valid_mask.sum().clamp(min=1)

            log_ratio = (logp_new - logp_old.detach()).clamp(-20.0, 20.0)
            ratio = torch.exp(log_ratio)
            adv = advantages.unsqueeze(-1)

            surrogate1 = ratio * adv
            surrogate2 = torch.clamp(ratio, 1.0 - args.clip_low, 1.0 + args.clip_high) * adv
            dapo_obj = (torch.min(surrogate1, surrogate2) * valid_mask).sum()
            dapo_obj = dapo_obj / (num_valid * num_passes * examples_per_rank)

            if args.entropy_coef > 0.0:
                entropy = -(logp_new * valid_mask).sum() / (num_valid * num_passes * examples_per_rank)
                total_obj = dapo_obj + args.entropy_coef * entropy
            else:
                total_obj = dapo_obj

            loss = -total_obj
            loss.backward()

            with torch.no_grad():
                clipped = ((ratio.detach() - 1.0 > args.clip_high) | (1.0 - ratio.detach() > args.clip_low)).float()
                clip_frac = (clipped * valid_mask).sum() / num_valid

            print0(
                f"Step {step}/{num_steps} | ex {example_step} | pass {pass_idx} | "
                f"loss: {loss.item():.6f} | reward: {rewards.mean().item():.4f} | "
                f"clip_frac: {clip_frac.item():.4f}"
            )
            clip_frac_list.append(clip_frac.item())

        rewards_list.append(rewards_all.mean().item())
        sequence_lengths.extend(len(seq) for seq in sequences_all)

    mean_reward = sum(rewards_list) / len(rewards_list)
    mean_sequence_length = sum(sequence_lengths) / len(sequence_lengths)
    mean_clip_frac = sum(clip_frac_list) / len(clip_frac_list) if clip_frac_list else 0.0
    if ddp:
        mean_reward_tensor = torch.tensor(mean_reward, dtype=torch.float, device=device)
        mean_sequence_length_tensor = torch.tensor(mean_sequence_length, dtype=torch.float, device=device)
        mean_clip_frac_tensor = torch.tensor(mean_clip_frac, dtype=torch.float, device=device)
        dist.all_reduce(mean_reward_tensor, op=dist.ReduceOp.AVG)
        dist.all_reduce(mean_sequence_length_tensor, op=dist.ReduceOp.AVG)
        dist.all_reduce(mean_clip_frac_tensor, op=dist.ReduceOp.AVG)
        mean_reward = mean_reward_tensor.item()
        mean_sequence_length = mean_sequence_length_tensor.item()
        mean_clip_frac = mean_clip_frac_tensor.item()
    print0(
        f"Step {step}/{num_steps} | reward: {mean_reward:.4f} | "
        f"seq_len: {mean_sequence_length:.1f} | clip_frac: {mean_clip_frac:.4f}"
    )
    wandb_run.log({
        "step": step,
        "reward": mean_reward,
        "sequence_length": mean_sequence_length,
        "clip_frac": mean_clip_frac,
    })

    lrm = get_lr_multiplier(step)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
    optimizer.step()
    model.zero_grad(set_to_none=True)
    wandb_run.log({"step": step, "lrm": lrm})

    if master_process and ((step > 0 and step % args.save_every == 0) or step == num_steps - 1):
        base_dir = get_base_dir()
        depth = model.config.n_layer
        output_dirname = args.model_tag if args.model_tag else f"d{depth}"
        checkpoint_dir = os.path.join(base_dir, "chatdapo_checkpoints", output_dirname)
        model_config_kwargs = model.config.__dict__
        save_checkpoint(
            checkpoint_dir,
            step,
            model.state_dict(),
            None,
            {"model_config": model_config_kwargs},
        )
        print(f"Saved DAPO model checkpoint to {checkpoint_dir}")

# Log to report
from nanochat.report import get_report
get_report().log(section="Chat DAPO", data=[user_config])

wandb_run.finish()
compute_cleanup()
