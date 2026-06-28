"""
DPO (Direct Preference Optimization) on GSM8K.

DPO core idea:
  Given the same prompt, sample multiple responses from the current policy,
  categorize them as chosen (high reward) and rejected (low reward) based on reward,
  and then train the model to increase the relative log probability of the chosen response
  while using a reference model pi_ref as a constraint to prevent drifting from the SFT initialization.

DPO Loss Formula (derived from Bradley-Terry preference model):
  L_DPO = -E[ log σ( beta * (log pi_theta(y_w|x) - log pi_ref(y_w|x))
                     - beta * (log pi_theta(y_l|x) - log pi_ref(y_l|x)) ) ]
  where y_w = chosen (high reward), y_l = rejected (low reward), and beta controls the constraint strength.

Key modifications compared to chat_rl.py (GSPO/REINFORCE):
  1. Load and freeze a reference model ref_model (SFT model copy).
  2. From multiple rollouts per prompt, construct chosen/rejected pairs using max/min rewards.
  3. Replace the PG objective with the DPO sigmoid loss, removing the need for advantages.

Algorithm Comparison:
  GSPO/REINFORCE:  L = -sum_t [ logp_theta(a_t|s_t) * A_t ]
  DPO:             L = -log σ( beta * (logp_theta(y_w) - logp_ref(y_w))
                               - beta * (logp_theta(y_l) - logp_ref(y_l)) )

Note: The reward model is only used to determine chosen/rejected, it does not directly enter the loss function.

1 GPU:
python -m ppo.chat_dpo

8 GPUs:
torchrun --standalone --nproc_per_node=8 -m ppo.chat_dpo -- --run=default
"""

import argparse
import itertools
import os
from contextlib import nullcontext

import torch
import torch.distributed as dist
import torch.nn.functional as F
import wandb

from nanochat.checkpoint_manager import save_checkpoint, load_model
from nanochat.common import compute_init, compute_cleanup, print0, get_base_dir, DummyWandb, autodetect_device_type
from nanochat.engine import Engine
from tasks.gsm8k import GSM8K

# -----------------------------------------------------------------------------
# CLI arguments
parser = argparse.ArgumentParser(description="DPO training on GSM8K")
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
parser.add_argument("--num-samples", type=int, default=16, help="number of samples per example/question (must be >= 2 for DPO pairs)")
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
# ---- DPO hyperparams ----
parser.add_argument("--dpo-beta", type=float, default=0.1,
    help="DPO beta coefficient: controls the strength of the constraint from ref_model. "
         "Larger beta means stronger constraint (typical range 0.1~0.5)")
# Resume support
parser.add_argument("--start-step", type=int, default=0,
    help="resume training from this step (loads policy from DPO checkpoint instead of SFT; "
         "ref_model always remains the original SFT)")
args = parser.parse_args()
assert args.num_samples >= 2, "DPO requires at least 2 rollouts to construct chosen/rejected pairs"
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
wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="nanochat-dpo", name=args.run, config=user_config)

# Init policy model and tokenizer
# When resuming (--start-step > 0) load weights from an existing DPO checkpoint so that
# training continues from that point.  The reference model always stays at the original SFT
# snapshot — it is frozen throughout training and must not be replaced by the DPO policy.
if args.start_step > 0:
    model, tokenizer, meta = load_model("dpo", device, phase="eval", model_tag=args.model_tag, step=args.start_step)
else:
    model, tokenizer, meta = load_model("sft", device, phase="eval", model_tag=args.model_tag, step=args.model_step)
engine = Engine(model, tokenizer)

# DPO Modification 1: Load and freeze reference model ref_model
# ref_model is a fixed copy of the SFT model that remains unchanged during training.
ref_model, _, _ = load_model("sft", device, phase="eval", model_tag=args.model_tag, step=args.model_step)
ref_model.eval()
for param in ref_model.parameters():
    param.requires_grad = False  # Freeze, no gradients

# -----------------------------------------------------------------------------
# Rollout / sampling generator loop that yields batches of examples for training

train_task = GSM8K(subset="main", split="train")
val_task = GSM8K(subset="main", split="test")
num_steps = (len(train_task) // args.examples_per_step) * args.num_epochs
print0(f"Calculated number of steps: {num_steps}")


def compute_sequence_logp(model_fn, inputs, targets):
    """
    Computes the total log probability of a sequence (sum over valid tokens).

    The DPO objective requires log π(y|x) = Σ_t log π(a_t | s_t), i.e. the *sum* of
    per-token log-probabilities over the response tokens.  Using the mean instead would
    introduce a length bias: shorter sequences would receive artificially higher implicit
    rewards, making the policy systematically prefer shorter responses.

    Args:
        model_fn: Callable model that takes (inputs, targets, loss_reduction='none') and returns NLL
        inputs: (B, T) token ids
        targets: (B, T) token ids, -1 for padding/prompt (ignored)

    Returns:
        logp_seq: (B,) total log prob per sequence (sum over valid tokens)
    """
    with autocast_ctx:
        # model returns per-token NLL, shape (B, T)
        per_token_nll = model_fn(inputs, targets, loss_reduction='none').view_as(inputs)
    per_token_logp = -per_token_nll
    # Sum over valid tokens only (targets >= 0)
    valid_mask = (targets >= 0).float()
    logp_seq = (per_token_logp * valid_mask).sum(dim=-1)
    return logp_seq


@torch.no_grad()
def get_batch(step_ref: list):
    """
    Generates batches for DPO training.

    DPO Modification 2: Construct chosen/rejected pairs from multiple rollouts
    We need preference pairs for each prompt:
      - chosen (y_w): response with the highest reward
      - rejected (y_l): response with the lowest reward

    If all rollouts have the same reward, the prompt is skipped as no preference can be established.

    Args:
        step_ref: Single-element list [current_step] — passed by the training loop so that
                  the seed changes each step without relying on an implicit global variable.
    """
    assistant_end = tokenizer.encode_special("<|assistant_end|>")
    rank_indices = range(ddp_rank, len(train_task), ddp_world_size)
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
        rewards_tensor = torch.tensor(rewards, dtype=torch.float, device=device)

        # Find indices of highest and lowest reward
        chosen_idx  = rewards_tensor.argmax().item()
        rejected_idx = rewards_tensor.argmin().item()

        # If all rewards are equal, skip this prompt
        if rewards[chosen_idx] == rewards[rejected_idx]:
            continue

        # Pack chosen and rejected into tensors
        chosen_seq  = generated_token_sequences[chosen_idx]
        chosen_mask = masks[chosen_idx]
        rejected_seq  = generated_token_sequences[rejected_idx]
        rejected_mask = masks[rejected_idx]

        def _pack(seq, mask):
            ids = torch.tensor([seq], dtype=torch.long, device=device)
            mask_ids = torch.tensor([mask], dtype=torch.long, device=device)
            inp = ids[:, :-1]
            tgt = ids[:, 1:].clone()
            tgt[mask_ids[:, 1:] == 0] = -1  # ignore prompt
            return inp, tgt

        chosen_inputs,   chosen_targets   = _pack(chosen_seq,   chosen_mask)
        rejected_inputs, rejected_targets = _pack(rejected_seq,  rejected_mask)

        yield (chosen_inputs, chosen_targets,
               rejected_inputs, rejected_targets,
               rewards[chosen_idx], rewards[rejected_idx],
               [chosen_seq, rejected_seq])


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
    Evaluates GSM8K pass@k. Cooperates across ranks in distributed settings.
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

# Set the initial learning rate as a fraction of the base learning rate
for group in optimizer.param_groups:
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
print0(f"DPO beta={args.dpo_beta}")

# step_ref is a mutable single-element list so that get_batch() can read the current step
# without relying on an implicit module-level variable.
step_ref = [0]
batch_iterator = get_batch(step_ref)
for step in range(args.start_step, num_steps):
    step_ref[0] = step  # keep step_ref in sync before advancing the generator

    # Evaluate the model once in a while and log to wandb
    if step % args.eval_every == 0:
        model.eval()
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
    for example_step in range(examples_per_rank):
        (chosen_inputs, chosen_targets,
         rejected_inputs, rejected_targets,
         reward_chosen, reward_rejected,
         seqs) = next(batch_iterator)

        model.train()

        # DPO Modification 3: Compute DPO sigmoid loss
        # Formula:
        #   implicit_reward_w = beta * (log pi_theta(y_w|x) - log pi_ref(y_w|x))
        #   implicit_reward_l = beta * (log pi_theta(y_l|x) - log pi_ref(y_l|x))
        #   L_DPO = -log σ( implicit_reward_w - implicit_reward_l )
        #
        # Intuition:
        #   - implicit reward = "current policy vs reference model log probability difference"
        #   - loss requires chosen implicit reward > rejected implicit reward
        #   - beta controls the strength of the constraint (similar to KL weight in RLHF)

        # Current policy log pi_theta
        logp_theta_w = compute_sequence_logp(model, chosen_inputs, chosen_targets)
        logp_theta_l = compute_sequence_logp(model, rejected_inputs, rejected_targets)

        # Reference model log pi_ref
        with torch.no_grad():
            logp_ref_w = compute_sequence_logp(ref_model, chosen_inputs, chosen_targets)
            logp_ref_l = compute_sequence_logp(ref_model, rejected_inputs, rejected_targets)

        # DPO implicit reward margin
        delta = args.dpo_beta * ((logp_theta_w - logp_ref_w) - (logp_theta_l - logp_ref_l))

        # DPO loss: -log sigmoid(delta)
        loss = -F.logsigmoid(delta).mean() / examples_per_rank
        # DistMuonAdamW handles gradient sync at optimizer.step() time, so no no_sync() needed.
        loss.backward()

        # Log implicit margin (positive means policy correctly ranks chosen > rejected)
        margin = delta.detach().mean().item()
        print0(f"Step {step}/{num_steps} | Example step {example_step} | "
               f"loss: {loss.item():.6f} | r_chosen: {reward_chosen:.2f} | r_rejected: {reward_rejected:.2f} | "
               f"implicit_margin: {margin:.4f}")
        wandb_run.log({"step": step, "implicit_margin": margin})

        rewards_list.append(reward_chosen)  # Use chosen reward for monitoring
        sequence_lengths.extend(len(s) for s in seqs)

    # Logging
    mean_reward = sum(rewards_list) / len(rewards_list)
    mean_sequence_length = sum(sequence_lengths) / len(sequence_lengths)
    if ddp: # aggregate across ranks
        mean_reward_tensor = torch.tensor(mean_reward, dtype=torch.float, device=device)
        mean_sequence_length_tensor = torch.tensor(mean_sequence_length, dtype=torch.float, device=device)
        dist.all_reduce(mean_reward_tensor, op=dist.ReduceOp.AVG)
        dist.all_reduce(mean_sequence_length_tensor, op=dist.ReduceOp.AVG)
        mean_reward = mean_reward_tensor.item()
        mean_sequence_length = mean_sequence_length_tensor.item()
    print0(f"Step {step}/{num_steps} | Average chosen reward: {mean_reward} | Average sequence length: {mean_sequence_length:.2f}")
    wandb_run.log({"step": step, "reward_chosen": mean_reward, "sequence_length": mean_sequence_length})

    # Update the model parameters
    lrm = get_lr_multiplier(step)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
    optimizer.step()
    model.zero_grad(set_to_none=True)
    wandb_run.log({
        "step": step,
        "lrm": lrm,
    })

    # Master process saves the model once in a while. Skip first step. Save last step.
    if master_process and ((step > 0 and step % args.save_every == 0) or step == num_steps - 1):
        base_dir = get_base_dir()
        depth = model.config.n_layer
        output_dirname = args.model_tag if args.model_tag else f"d{depth}" # base the model tag on the depth of the base model
        checkpoint_dir = os.path.join(base_dir, "chatdpo_checkpoints", output_dirname)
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
        print(f"✅ Saved DPO model checkpoint to {checkpoint_dir}")

# Log to report
from nanochat.report import get_report
get_report().log(section="Chat DPO", data=[user_config])

wandb_run.finish() # wandb run finish
compute_cleanup()