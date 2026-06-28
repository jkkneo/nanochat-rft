# nanochat-rft

GSM8K RFT experiments based on Karpathy's nanochat.

This repo currently contains:

- `scripts/chat_rl.py`: the nanochat GSM8K RFT baseline, a simplified group-relative REINFORCE-style implementation.
- `ppo/chat_dapo.py`: a DAPO-style variant with dynamic sampling, asymmetric clipping, and a sampled-token entropy bonus.
- `ppo/chat_dpo.py`: a DPO variant that constructs chosen/rejected pairs from GSM8K rollouts.
- `ppo/chat_ppo.py`: a PPO variant with old log probabilities, PPO clipping, GAE, and a value head.
- `articles/NanoChat_RFT_Review_优化版.md`: a Chinese long-form review explaining the shared rollout pipeline, GRPO/DAPO/DPO/PPO differences, and training log interpretation.
