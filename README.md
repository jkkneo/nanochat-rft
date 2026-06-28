# nanochat-rft

GSM8K RFT experiments based on Karpathy's nanochat.

This repo currently contains:

- `scripts/chat_rl.py`: the nanochat GSM8K RFT baseline, a simplified group-relative REINFORCE-style implementation.
- `ppo/chat_dpo.py`: a DPO variant that constructs chosen/rejected pairs from GSM8K rollouts.
- `ppo/chat_ppo.py`: a PPO variant with old log probabilities, PPO clipping, GAE, and a value head.
- `articles/NanoChat_RFT_Review_优化版.md`: a Chinese long-form review explaining the shared rollout pipeline, GRPO/DAPO/DPO/PPO differences, and training log interpretation.

The DAPO discussion is currently covered in the article. A full `chat_dapo.py` script is not included in this upload because it was not part of the provided Python attachments.
