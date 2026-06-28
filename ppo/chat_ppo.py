"""
PPO (Proximal Policy Optimization) on GSM8K.

Key modifications compared to chat_rl.py (GSPO/REINFORCE):
  1. Load and freeze a reference model ref_model (SFT model copy) for KL divergence penalty.
  2. Record log probabilities (log pi_old) during rollout for importance sampling ratio = pi_theta / pi_old.
  3. Use PPO-Clip objective: min(ratio * A, clip(ratio, 1-eps, 1+eps) * A).
  4. (Optional) Add KL penalty to the loss: -beta * KL(pi_theta || pi_ref).

Algorithm Comparison:
  GSPO/REINFORCE:  L = sum_t [ logp_theta(a_t|s_t) * A_t ]
  PPO:             L = sum_t [ min( ratio_t * A_t,  clip(ratio_t, 1-eps, 1+eps) * A_t ) ]
                       - beta * sum_t [ logp_theta - logp_ref ]   (Optional KL term)

1 GPU:
python -m ppo.chat_ppo

8 GPUs:
torchrun --standalone --nproc_per_node=8 -m ppo.chat_ppo -- --run=default
"""

import argparse
import itertools
import os
from contextlib import nullcontext

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import wandb

from nanochat.checkpoint_manager import save_checkpoint, load_model
from nanochat.common import compute_init, compute_cleanup, print0, get_base_dir, DummyWandb, autodetect_device_type
from nanochat.engine import Engine
from tasks.gsm8k import GSM8K

# -----------------------------------------------------------------------------
# CLI arguments
parser = argparse.ArgumentParser(description="PPO Reinforcement learning on GSM8K")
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
# ---- PPO hyperparams ----
parser.add_argument("--ppo-eps", type=float, default=0.2,
    help="PPO clip epsilon: limits ratio to [1-eps, 1+eps] (default 0.2)")
parser.add_argument("--kl-beta", type=float, default=0.0,
    help="KL penalty coefficient: adds -beta * KL(pi_theta || pi_ref) to the loss. "
         "Set to 0 to disable (similar to DeepSeek-R1 / GRPO)")
parser.add_argument("--target-kl", type=float, default=0.2,
    help="Approx-KL warning threshold. Logs a warning when KL exceeds this value. "
         "Will gate multi-epoch early stopping once a multi-epoch loop is added.")
parser.add_argument("--vf-coef", type=float, default=0.5,
    help="Value function loss coefficient: total_loss = ppo_loss + vf_coef * value_loss")
parser.add_argument("--gae-lambda", type=float, default=0.95,
    help="GAE lambda for advantage estimation (0 = TD(0), 1 = MC returns)")
args = parser.parse_args()
user_config = vars(args).copy()
# -----------------------------------------------------------------------------

# Init compute/precision
device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
master_process = ddp_rank == 0
ptdtype = torch.float32 if args.dtype == 'float32' else torch.bfloat16
autocast_ctx = torch.amp.autocast(device_type=device_type, dtype=ptdtype) if device_type == "cuda" else nullcontext()

# wandb logging init
use_dummy_wandb = args.run == "dummy" or not master_process
wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="nanochat-ppo", name=args.run, config=user_config)

# Init policy model and tokenizer
model, tokenizer, meta = load_model("sft", device, phase="eval", model_tag=args.model_tag, step=args.model_step)
engine = Engine(model, tokenizer)

# PPO Modification 1: Load and freeze reference model ref_model
# ref_model is a fixed copy of the SFT model for calculating the KL penalty.
# Note: Distinguish between ref_model and pi_old:
#   - ref_model: Fixed SFT snapshot, used for KL constraint.
#   - pi_old: Log probs from the model at rollout time, used for PPO ratio denominator.
ref_model, _, _ = load_model("sft", device, phase="eval", model_tag=args.model_tag, step=args.model_step)
ref_model.eval()
for param in ref_model.parameters():
    param.requires_grad = False  # Freeze, no gradients

# -----------------------------------------------------------------------------
# Value head and GAE

class ValueHead(nn.Module):
    """
    Small MLP critic that maps GPT hidden states to scalar per-token value estimates.

    Input:  (B, T, n_embd) post-final-norm hidden states from model.forward_with_hidden()
    Output: (B, T) per-token V(s_t) estimates

    Design: independent 2-hidden-layer MLP (not shared backbone). Independent critic
    avoids gradient interference between policy and value objectives. The model is small
    so the extra forward pass is acceptable.
    """
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, n_embd),
            nn.ReLU(),
            nn.Linear(n_embd, n_embd // 2),
            nn.ReLU(),
            nn.Linear(n_embd // 2, 1),
        )
        # Init last layer to zeros so initial value estimates start near zero
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, hidden):
        return self.net(hidden).squeeze(-1)  # (B, T)


def compute_gae(rewards, values, response_mask, gamma=1.0, lam=0.95):
    """
    Compute GAE (Generalized Advantage Estimation) advantages and returns.

    For dialogue tasks, reward is sparse (given at the final response token only).
    gamma=1.0 is appropriate for short episodes with no time discounting.

    Args:
        rewards:       (B,) sequence-level reward for each rollout
        values:        (B, T) per-token V(s_t) from the value head (0 for prompt tokens)
        response_mask: (B, T) 1 for response tokens, 0 for prompt tokens
        gamma:         discount factor
        lam:           GAE lambda (0 = TD(0), 1 = full Monte-Carlo)

    Returns:
        advantages: (B, T) GAE advantages, 0 at prompt positions
        returns:    (B, T) TD-lambda returns = advantages + values, used as value targets
    """
    B, T = values.shape
    advantages = torch.zeros_like(values)

    # Assign the sequence reward to the last response token only (sparse reward).
    # Fix: all-zero guard — if a sequence has no response tokens, argmax returns 0,
    # but we must not assign reward to position 0 (which might be a prompt token).
    all_zero = response_mask.sum(dim=1) == 0        # (B,) — sequences with no response
    last_resp_pos = response_mask.long().cumsum(dim=1).argmax(dim=1)  # (B,)
    last_resp_pos[all_zero] = 0                     # safe index, mask ensures reward=0

    per_token_rewards = torch.zeros_like(values)
    for i in range(B):
        per_token_rewards[i, last_resp_pos[i]] = rewards[i]

    # Reverse-scan to compute GAE: A_t = δ_t + γλ * A_{t+1}
    gae = torch.zeros(B, device=values.device)
    for t in reversed(range(T)):
        next_val = values[:, t + 1] if t < T - 1 else torch.zeros(B, device=values.device)
        delta = per_token_rewards[:, t] + gamma * next_val - values[:, t]
        gae = delta + gamma * lam * gae
        # Zero out prompt token positions — advantages only exist for response tokens
        advantages[:, t] = gae * response_mask[:, t].float()

    returns = (advantages + values) * response_mask.float()
    advantages = advantages * response_mask.float()
    return advantages, returns


# PPO Modification 4: Value head for per-token value estimation (used in GAE)
# Independent MLP critic: avoids policy/value gradient interference.
value_head = ValueHead(model.config.n_embd).to(device)

# -----------------------------------------------------------------------------
# Rollout / sampling generator loop that yields batches of examples for training

train_task = GSM8K(subset="main", split="train")
val_task = GSM8K(subset="main", split="test")
num_steps = (len(train_task) // args.examples_per_step) * args.num_epochs
print0(f"Calculated number of steps: {num_steps}")

@torch.no_grad()
def get_batch(step_ref: list):
    """
    Generates batches for PPO training.

    Key addition compared to GSPO:
      - Record logp_old (log pi at rollout time).
      - ratio = exp(logp_new - logp_old).

    Args:
        step_ref: Single-element list [current_step] — passed by the training loop so that
                  the seed changes each step without relying on an implicit global variable.
    """
    assistant_end = tokenizer.encode_special("<|assistant_end|>") # ok to use this token, it's only for padding and isn't used in the loss.
    rank_indices = range(ddp_rank, len(train_task), ddp_world_size) # each rank is responsible for different examples in the training data
    for example_idx in itertools.cycle(rank_indices):

        # First get the full conversation of both user and assistant messages
        conversation = train_task[example_idx]

        # Tokenize the conversation, deleting the last Assistant message and priming the Assistant for a completion instead
        # (i.e. keep the <|assistant_start|>, but delete everything after it)
        tokens = tokenizer.render_for_completion(conversation)
        prefix_length = len(tokens)

        # Generate num_samples samples using batched generation, use loop to avoid OOMs
        model.eval() # ensure the model is in eval mode
        generated_token_sequences = []
        masks = []
        num_sampling_steps = args.num_samples // args.device_batch_size # go sequentially to prevent OOMs
        for sampling_step in range(num_sampling_steps):
            seed = hash((step_ref[0], example_idx, sampling_step)) & 0x7FFFFFFF # positive half of int32
            with autocast_ctx:
                generated_token_sequences_batch, masks_batch = engine.generate_batch(
                    tokens,
                    num_samples=args.device_batch_size,
                    max_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    seed=seed, # must make sure to change the seed for each sampling step
                )
            generated_token_sequences.extend(generated_token_sequences_batch)
            masks.extend(masks_batch)

        # Calculate the rewards for each sample
        rewards = []
        for sample_tokens in generated_token_sequences:
            # Get just the generated tokens (after the prompt)
            generated_tokens = sample_tokens[prefix_length:]
            # Decode the generated response
            generated_text = tokenizer.decode(generated_tokens)
            # Calculate the reward
            reward = train_task.reward(conversation, generated_text)
            rewards.append(reward)

        # Pad the sequences so that their lengths (in time) match
        max_length = max(len(seq) for seq in generated_token_sequences)
        padded_generated_token_sequences = [seq + [assistant_end] * (max_length - len(seq)) for seq in generated_token_sequences]
        padded_masks = [mask + [0] * (max_length - len(mask)) for mask in masks]
        # Stack up the sequences and masks into PyTorch tensors
        ids = torch.tensor(padded_generated_token_sequences, dtype=torch.long, device=device)
        mask_ids = torch.tensor(padded_masks, dtype=torch.long, device=device)
        # Generate autoregressive inputs and targets to the Transformer
        inputs = ids[:, :-1]
        targets = ids[:, 1:].clone() # clone to avoid in-place modification:
        targets[mask_ids[:, 1:] == 0] = -1 # <-- inplace modification right here. -1 is the ignore index
        # NOTE also that the Engine returns mask=0 for BOTH the prompt tokens AND the tool use tokens.
        # So we will (correctly) end up not training on the prompt tokens, or the tool use forced tokens.
        rewards = torch.tensor(rewards, dtype=torch.float, device=device)
        response_mask = mask_ids[:, 1:]  # (B, T) — 1 for response tokens, same shift as targets

        # PPO Modification 2: Record log pi_old and collect hidden states for value estimation.
        # return_hidden=True makes forward() also return the last-layer hidden states needed
        # by the value head, avoiding a second forward pass.
        with autocast_ctx:
            logp_old_nll, hidden_old = model(inputs, targets, loss_reduction='none', return_hidden=True)
        logp_old = -logp_old_nll.view_as(inputs)

        # PPO Modification 4: Compute old value estimates and GAE advantages.
        # value_head takes float32 hidden states (hidden_old is bfloat16 from autocast).
        old_values = value_head(hidden_old.float())             # (B, T)
        old_values = old_values * response_mask.float()         # zero prompt positions

        # GAE: advantages and returns are both per-token (B, T)
        gae_advantages, gae_returns = compute_gae(
            rewards, old_values.detach(), response_mask,
            gamma=1.0, lam=args.gae_lambda,
        )

        yield generated_token_sequences, inputs, targets, rewards, gae_advantages, logp_old, old_values, gae_returns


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
    Because the evaluation can take a while, this function will yield records one by one.
    """
    max_examples = min(max_examples, len(task)) if max_examples is not None else len(task)
    for idx in range(ddp_rank, max_examples, ddp_world_size):
        conversation = task[idx]
        tokens = tokenizer.render_for_completion(conversation)
        prefix_length = len(tokens)
        # Generate k samples using batched generation inside the Engine
        assert num_samples <= args.device_batch_size # usually this is true. we can add a loop if not...
        generated_token_sequences, masks = engine.generate_batch(
            tokens,
            num_samples=num_samples,
            max_tokens=max_completion_tokens,
            temperature=temperature,
            top_k=top_k
        )
        # Check each sample for correctness
        outcomes = []
        for sample_tokens in generated_token_sequences:
            generated_tokens = sample_tokens[prefix_length:]
            generated_text = tokenizer.decode(generated_tokens)
            is_correct = task.evaluate(conversation, generated_text)
            outcomes.append({"is_correct": is_correct})
        # A bit bloated because I wanted to do more complex logging at one point.
        record = {"idx": idx, "outcomes": outcomes}
        yield record

# -----------------------------------------------------------------------------
# Training loop

# Init the optimizer
optimizer = model.setup_optimizer(
    unembedding_lr=args.unembedding_lr,
    embedding_lr=args.embedding_lr,
    matrix_lr=args.matrix_lr,
    weight_decay=args.weight_decay,
)

# Separate AdamW optimizer for the value head (small MLP, not a weight matrix → no Muon)
VALUE_HEAD_LR = 1e-3
value_head_optimizer = torch.optim.AdamW(
    value_head.parameters(), lr=VALUE_HEAD_LR, betas=(0.9, 0.95), weight_decay=0.0
)

# Set the initial learning rate as a fraction of the base learning rate
for group in optimizer.param_groups:
    group["lr"] = group["lr"] * args.init_lr_frac
    group["initial_lr"] = group["lr"]
for group in value_head_optimizer.param_groups:
    group["lr"] = group["lr"] * args.init_lr_frac
    group["initial_lr"] = group["lr"]

# Learning rate scheduler: simple rampdown to zero over num_steps
def get_lr_multiplier(it):
    return 1.0 - it / num_steps

# Calculate the number of examples each rank handles to achieve the desired examples_per_step
print0(f"Total sequences per step: {args.examples_per_step * args.num_samples}") # total batch size in sequences/step
assert args.examples_per_step % ddp_world_size == 0, "Desired examples per step must be divisible by the number of ranks"
examples_per_rank = args.examples_per_step // ddp_world_size # per GPU
print0(f"Calculated examples per rank: {examples_per_rank}")
print0(f"PPO eps={args.ppo_eps}, KL beta={args.kl_beta}, target_kl={args.target_kl}, "
       f"vf_coef={args.vf_coef}, gae_lambda={args.gae_lambda}")

# step_ref is a mutable single-element list so that get_batch() can read the current step
# without relying on an implicit module-level variable.
step_ref = [0]
batch_iterator = get_batch(step_ref)
for step in range(num_steps):
    step_ref[0] = step  # keep step_ref in sync before advancing the generator

    # Evaluate the model once in a while and log to wandb
    if step % args.eval_every == 0:
        model.eval()
        value_head.eval()
        passk = torch.zeros(args.device_batch_size, device=device) # pass@k for k=1..device_batch_size
        with autocast_ctx:
            records_iter = run_gsm8k_eval(val_task, tokenizer, engine, num_samples=args.device_batch_size, max_examples=args.eval_examples, temperature=1.0)
            records = list(records_iter) # collect all records
        for k in range(1, args.device_batch_size + 1):
            passk[k - 1] = sum(any(o["is_correct"] for o in r["outcomes"][:k]) for r in records)
        num_records = torch.tensor(len(records), dtype=torch.long, device=device)
        if ddp:
            dist.all_reduce(num_records, op=dist.ReduceOp.SUM)
            dist.all_reduce(passk, op=dist.ReduceOp.SUM)
        passk = passk / num_records.item() # normalize by the total number of records
        print_passk = [f"Pass@{k}: {passk[k - 1].item():.4f}" for k in range(1, args.device_batch_size + 1)]
        print0(f"Step {step} | {', '.join(print_passk)}")
        log_passk = {f"pass@{k}": passk[k - 1].item() for k in range(1, args.device_batch_size + 1)}
        wandb_run.log({
            "step": step,
            **log_passk,
        })

    # Forward/Backward on rollouts over multiple examples in the dataset
    rewards_list = []
    sequence_lengths = []
    approx_kl_list = []
    clip_frac_list = []
    value_loss_list = []
    for example_step in range(examples_per_rank):
        # get_batch now also yields old_values and gae_returns
        sequences_all, inputs_all, targets_all, rewards_all, advantages_all, logp_old_all, old_values_all, returns_all = next(batch_iterator)
        # Evaluate the loss and gradients
        model.train()       # ensure the model is in train mode
        value_head.train()  # ensure value head is in train mode
        # We need one more loop because we can never exceed the device_batch_size
        assert inputs_all.size(0) % args.device_batch_size == 0
        num_passes = inputs_all.size(0) // args.device_batch_size
        for pass_idx in range(num_passes):
            # Pluck out the batch for this pass
            b0, b1 = pass_idx * args.device_batch_size, (pass_idx + 1) * args.device_batch_size
            inputs = inputs_all[b0:b1]
            targets = targets_all[b0:b1]
            rewards = rewards_all[b0:b1]
            advantages = advantages_all[b0:b1]   # (B, T) per-token GAE advantages
            logp_old  = logp_old_all[b0:b1]
            old_values = old_values_all[b0:b1]   # (B, T) from rollout
            returns    = returns_all[b0:b1]       # (B, T) GAE returns (value targets)

            # PPO Modification 3: PPO-Clip objective
            # return_hidden=True gives both logp_new and hidden states for the value head
            with autocast_ctx:
                logp_new_nll, hidden_new = model(inputs, targets, loss_reduction='none', return_hidden=True)
            logp_new = -logp_new_nll.view_as(inputs)
            # New value estimates: detach hidden from policy graph so value_head gradients
            # do NOT flow into model parameters — this is both architecturally correct
            # (separate actor-critic updates) and avoids mixed-precision graph breaks
            # in torch.compile(fullgraph=True) inside DistMuonAdamW.
            new_values = value_head(hidden_new.float())  # (B, T) — hidden_new is already detached in forward()

            # ratio = exp(logp_new - logp_old)
            log_ratio = (logp_new - logp_old.detach()).clamp(-20.0, 20.0)
            ratio = torch.exp(log_ratio)

            # PPO-Clip
            # advantages is now (B, T) per-token from GAE — no unsqueeze needed
            adv = advantages  # (B, T)
            surrogate1 = ratio * adv
            surrogate2 = torch.clamp(ratio, 1.0 - args.ppo_eps, 1.0 + args.ppo_eps) * adv
            ppo_obj = torch.min(surrogate1, surrogate2)

            valid_mask = (targets >= 0).float()
            num_valid = valid_mask.sum().clamp(min=1)
            ppo_obj = (ppo_obj * valid_mask).sum() / (num_valid * num_passes * examples_per_rank)

            # Monitoring: approx_kl ≈ 0.5 * E[(log_ratio)^2], clip_frac = fraction of clipped tokens
            with torch.no_grad():
                approx_kl = (0.5 * log_ratio.detach() ** 2 * valid_mask).sum() / num_valid
                clip_frac = ((ratio.detach() - 1.0).abs() > args.ppo_eps).float()
                clip_frac = (clip_frac * valid_mask).sum() / num_valid

            # PPO Modification 4: Value loss with PPO2-style clipping.
            # Clipping prevents the value estimate from moving too far from the rollout value,
            # mirroring the PPO-clip constraint applied to the policy.
            value_pred_clipped = old_values.detach() + torch.clamp(
                new_values - old_values.detach(), -args.ppo_eps, args.ppo_eps
            )
            vf_loss1 = (new_values - returns.detach()) ** 2
            vf_loss2 = (value_pred_clipped - returns.detach()) ** 2
            value_loss = 0.5 * (torch.max(vf_loss1, vf_loss2) * valid_mask).sum() / (
                num_valid * num_passes * examples_per_rank
            )

            # (Optional) KL Penalty: KL(pi_theta || pi_ref) ≈ log pi_theta - log pi_ref
            if args.kl_beta > 0.0:
                with torch.no_grad(), autocast_ctx:
                    # ref_model remains frozen; use no_grad to save memory
                    logp_ref = -ref_model(inputs, targets, loss_reduction='none').view_as(inputs)
                kl = (logp_new - logp_ref.detach()) * valid_mask
                kl_mean = kl.sum() / (num_valid * num_passes * examples_per_rank)
                total_obj = ppo_obj - args.kl_beta * kl_mean
            else:
                total_obj = ppo_obj

            loss = -total_obj + args.vf_coef * value_loss
            # DistMuonAdamW handles gradient sync at optimizer.step() time, so no no_sync() needed.
            loss.backward()

            kl_warn = " ⚠ KL>target" if approx_kl.item() > args.target_kl else ""
            print0(f"Step {step}/{num_steps} | ex {example_step} | pass {pass_idx} | "
                   f"loss: {loss.item():.6f} | reward: {rewards_all[b0:b1].mean().item():.4f} | "
                   f"approx_kl: {approx_kl.item():.4f} | clip_frac: {clip_frac.item():.4f} | "
                   f"vf_loss: {value_loss.item():.6f}{kl_warn}")
            approx_kl_list.append(approx_kl.item())
            clip_frac_list.append(clip_frac.item())
            value_loss_list.append(value_loss.item())

        rewards_list.append(rewards_all.mean().item())
        sequence_lengths.extend(len(seq) for seq in sequences_all)

    # A bunch of logging for how the rollouts went this step
    mean_reward = sum(rewards_list) / len(rewards_list)
    mean_sequence_length = sum(sequence_lengths) / len(sequence_lengths)
    if ddp: # aggregate across ranks
        mean_reward_tensor = torch.tensor(mean_reward, dtype=torch.float, device=device)
        mean_sequence_length_tensor = torch.tensor(mean_sequence_length, dtype=torch.float, device=device)
        dist.all_reduce(mean_reward_tensor, op=dist.ReduceOp.AVG)
        dist.all_reduce(mean_sequence_length_tensor, op=dist.ReduceOp.AVG)
        mean_reward = mean_reward_tensor.item()
        mean_sequence_length = mean_sequence_length_tensor.item()
    mean_approx_kl = sum(approx_kl_list) / len(approx_kl_list)
    mean_clip_frac = sum(clip_frac_list) / len(clip_frac_list)
    mean_value_loss = sum(value_loss_list) / len(value_loss_list)
    print0(f"Step {step}/{num_steps} | reward: {mean_reward:.4f} | seq_len: {mean_sequence_length:.1f} | "
           f"approx_kl: {mean_approx_kl:.4f} | clip_frac: {mean_clip_frac:.4f} | vf_loss: {mean_value_loss:.6f}")
    wandb_run.log({"step": step, "reward": mean_reward, "sequence_length": mean_sequence_length,
                   "approx_kl": mean_approx_kl, "clip_frac": mean_clip_frac,
                   "value_loss": mean_value_loss})

    # Update model and value head parameters
    lrm = get_lr_multiplier(step)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
    for group in value_head_optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
    optimizer.step()
    value_head_optimizer.step()
    model.zero_grad(set_to_none=True)
    value_head.zero_grad(set_to_none=True)
    wandb_run.log({
        "step": step,
        "lrm": lrm,
    })

    # Master process saves the model once in a while. Skip first step. Save last step.
    if master_process and ((step > 0 and step % args.save_every == 0) or step == num_steps - 1):
        base_dir = get_base_dir()
        depth = model.config.n_layer
        output_dirname = args.model_tag if args.model_tag else f"d{depth}" # base the model tag on the depth of the base model
        checkpoint_dir = os.path.join(base_dir, "chatppo_checkpoints", output_dirname)
        model_config_kwargs = model.config.__dict__ # slightly naughty, abusing the simplicity of GPTConfig, TODO nicer
        save_checkpoint(
            checkpoint_dir,
            step,
            model.state_dict(),
            None, # note: we don't bother to save the optimizer state
            {
                "model_config": model_config_kwargs,
            }
        )
        print(f"✅ Saved PPO model checkpoint to {checkpoint_dir}")

# Log to report
from nanochat.report import get_report
get_report().log(section="Chat PPO", data=[user_config])

wandb_run.finish() # wandb run finish
compute_cleanup()