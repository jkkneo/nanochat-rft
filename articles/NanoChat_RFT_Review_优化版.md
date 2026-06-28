# NanoChat RFT Review：四种后训练算法到底在训练什么

这篇文章只讲一件事：Karpathy 的 nanochat 在 GSM8K 上做 RFT 时，`chat_rl.py` 以及 DAPO、DPO、PPO 三个改写版本，到底分别在改什么。

很多人第一次读这类代码，会先被算法名带跑：GRPO、DAPO、DPO、PPO，每个名字后面都拖着一串公式。其实这份代码更适合反过来看：先看同一道题采出来的 16 条答案，再看每个算法如何把这 16 条答案变成 loss。这样 `reward`、`loss`、`clip_frac`、`vf_loss` 这些日志字段才会落到具体位置上。

主线可以压得很直：

> 同一道 GSM8K 题，模型采样 16 条答案。接下来所有算法的差别，都发生在“拿到这 16 条答案和 16 个 reward 之后”。

GRPO 把 16 条都拿来算组内优势。DAPO 先跳过没有对比信号的题，再试图给更新加 clip 和探索。DPO 从 16 条里挑一条 chosen、一条 rejected，变成偏好学习。PPO 则把 old logp、ratio、value head、GAE 都搬进来，试图做更完整的 actor-critic。

如果只记这一句话，后面的代码就不会乱。

## 1. 背景：这不是泛泛的 RLHF，而是 GSM8K 上的 RFT

实验起点是一个已经做过 SFT 的 nanochat 模型，checkpoint 是 `sft step 485`。模型配置大致是 GPT-2 风格的 1.6B 参数：26 层，`n_embd=1664`，上下文长度 2048。

任务是 GSM8K。每道题是一道小学数学应用题，标准答案里有一个最终数字。模型生成一段回答，如果 reward 函数能从输出里解析到正确答案，就给 `1.0`；否则给 `0.0`。

这个 reward 很硬，也很薄：

```text
答对最终数字：reward = 1
答错、没写出可解析答案、提前结束：reward = 0
```

这意味着训练不会给“过程分”。模型中间推理写得像不像人、有没有某一步接近正确，在这个 reward 里都不存在。RFT 能学起来，靠的是模型本来就偶尔能采到正确答案，然后训练把这些偶尔出现的正确轨迹概率往上推。

这也是为什么 `pass@k` 很重要。`pass@1` 是采一次就答对的比例，`pass@8` 是同一道题采 8 次，只要有一次答对就算通过。SFT 起点大概是 `Pass@1≈6%`，但 `Pass@8` 能到二十多个点，说明模型并不是完全不会，而是“不稳定”：给它多次机会，它有时能碰到正确解法。RFT 要做的，就是把这种“偶尔碰到”变成“更常第一次就碰到”。

这组实验的运行配置里有一个容易混的地方，先说清楚：

| 实验 | GPU | `examples_per_step` | `num_samples` | 每步总序列数 | 总 step |
| --- | ---: | ---: | ---: | ---: | ---: |
| GRPO / `chat_rl.py` | 4 | 16 | 16 | 256 | 467 |
| DAPO / DPO / PPO | 2 | 4 | 16 | 64 | 1868 |

这里最容易混的是默认参数和实际运行参数。代码默认 `examples_per_step=16`，但日志里 DAPO/DPO/PPO 打印的是：

```text
Total sequences per step: 64
Calculated examples per rank: 2
```

2 张卡、每张卡 2 道题，所以实际 `examples_per_step=4`。每道题采 16 条，才得到 `4 × 16 = 64` 条序列。这个地方必须按日志解释，不然后面看 step 数会对不上。

## 2. 共享数据管道：一题 16 答，先采样，再训练

四个算法共享同一个大流程。先别管 loss，先把数据怎么来搞清楚。

第一步，拿一道 GSM8K 题。代码里是：

```python
conversation = train_task[example_idx]
tokens = tokenizer.render_for_completion(conversation)
prefix_length = len(tokens)
```

`render_for_completion()` 会保留 user 问题，并把 assistant 的回答位置准备好，但不会把标准答案喂给模型。`prefix_length` 用来记住 prompt 有多长，后面算 reward 时要把 prompt 切掉，只看模型自己生成的部分。

第二步，对同一道题采样 16 条回答：

```python
num_sampling_steps = args.num_samples // args.device_batch_size
for sampling_step in range(num_sampling_steps):
    generated_token_sequences_batch, masks_batch = engine.generate_batch(
        tokens,
        num_samples=args.device_batch_size,
        max_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=seed,
    )
```

默认 `num_samples=16`，`device_batch_size=8`，所以一题要分两次生成，每次生成 8 条。这里的 `Pass 0`、`Pass 1` 只是显存切片，不是 `pass@k` 里的 pass。很多日志读不懂，就是因为把这两个 pass 混了。

第三步，给每条回答算 reward：

```python
generated_tokens = sample_tokens[prefix_length:]
generated_text = tokenizer.decode(generated_tokens)
reward = train_task.reward(conversation, generated_text)
```

到这里，最核心的数据已经有了：

```text
同一道题：
  answer_0, reward_0
  answer_1, reward_1
  ...
  answer_15, reward_15
```

第四步，padding，并构造自回归训练用的 `inputs` 和 `targets`：

```python
inputs = ids[:, :-1]
targets = ids[:, 1:].clone()
targets[mask_ids[:, 1:] == 0] = -1
```

`targets == -1` 的位置不参与 loss。prompt token、padding token，以及其他 mask 为 0 的位置都会被忽略。也就是说，RFT 只训练模型自己生成的回答部分。

所以一条训练数据最后长这样：

```text
inputs:     (16, T)
targets:    (16, T)
rewards:    (16,)
mask:       (16, T)
```

接下来四种算法的差别，就是如何把 `rewards` 变成一个可以反向传播的 loss。

## 3. GRPO：nanochat 里的基线其实是组内 REINFORCE

`chat_rl.py` 文件开头写的是 `"GRPO"`，但作者自己加了引号。因为这份代码删掉了 trust region，没有 KL 到 reference model，也没有 PPO ratio 和 clip。它是 on-policy 的：当前模型采样，当前模型立刻训练。

核心代码只有几行：

```python
rewards = torch.tensor(rewards, dtype=torch.float, device=device)
mu = rewards.mean()
advantages = rewards - mu
```

这就是组内相对优势。对同一道题采 16 条答案，算平均 reward，再用每条答案的 reward 减掉这个平均值：

\[
\hat A_i = r_i - \bar r
\]

如果 16 条里 4 条答对，12 条答错，那么平均 reward 是 0.25。答对样本的 advantage 是 `+0.75`，答错样本的 advantage 是 `-0.25`。这句话比公式更重要：

> 答得比同组平均好，就提高概率；答得比同组平均差，就降低概率。

严格说，\(\bar r\) 包含了当前样本自己的 reward，所以它不是完全 action-independent baseline。更标准的写法可以用 leave-one-out baseline：

\[
b_i=\frac{1}{K-1}\sum_{j\ne i}r_j
\]

不过 nanochat 的 \(r_i-\bar r\) 和 leave-one-out 版本只差一个缩放系数：

\[
r_i-\bar r = \frac{K-1}{K}(r_i-b_i)
\]

默认 \(K=16\)，缩放是 \(15/16\)。方向不变，只是梯度小一点。工程上这通常不是问题，但最好别把它说成严格无偏 baseline。

GRPO 的 loss 是：

```python
logp = -model(inputs, targets, loss_reduction="none").view_as(inputs)
pg_obj = (logp * advantages.unsqueeze(-1)).sum()
num_valid = (targets >= 0).sum().clamp(min=1)
pg_obj = pg_obj / (num_valid * num_passes * examples_per_rank)
loss = -pg_obj
loss.backward()
```

`model()` 返回的是 NLL，也就是 `-logp`，所以代码前面加负号拿到真正的 token log probability。`advantages` 原本是 `(16,)`，每条回答一个数；`unsqueeze(-1)` 后广播到整条回答的所有 token。

于是这段代码对应的目标就是：

\[
\mathrm{loss}
=
-
\frac{
\sum_{i,t} m_{i,t}\hat A_i\log\pi_\theta(y_{i,t}|x,y_{i,<t})
}{
\sum_{i,t}m_{i,t}
}
\]

其中 \(m_{i,t}\) 是 mask，只让 response token 参与训练。

这就是最朴素的 RFT：好回答整条往上推，坏回答整条往下压。

GRPO 最大的问题也来自这里。全错和全对都没有梯度。

全错时：

```text
rewards = [0, 0, ..., 0]
mean = 0
advantages = [0, 0, ..., 0]
loss = 0
```

全对时：

```text
rewards = [1, 1, ..., 1]
mean = 1
advantages = [0, 0, ..., 0]
loss = 0
```

这不是 bug，而是组内相对比较的自然结果：同一道题的 16 条回答没有形成差异，你就不知道该鼓励谁、该压低谁。

日志里的 loss 正负也要按这个逻辑读：

```text
loss < 0：正优势样本主导，优化器会提高这些 token 的概率
loss > 0：负优势样本主导，优化器会压低这些 token 的概率
loss = 0：通常是全对或全错，advantage 全零
```

在这组实验里，GRPO 从 `Pass@1=6.25%` 起步，最高到 `16.5%`，大概在 step 120 附近达到峰值。它确实学到了东西，但提升有限。原因不玄：它能利用“同题有对有错”的样本，却会浪费掉大量全错或全对样本，也没有额外的更新约束。

## 4. DAPO：真正有用的是“别把算力浪费在没信号的题上”

DAPO 这一节最好别先讲 Clip-Higher，先讲 Dynamic Sampling。因为在这组任务上，它是最直观、也最容易解释有效性的改动。

GRPO 遇到全错题，会算出 0 advantage，然后继续 forward/backward，最后什么都没学到。DAPO 直接跳过：

```python
if rewards_tensor.max() == rewards_tensor.min():
    continue
```

如果 16 条全错，跳过。如果 16 条全对，也跳过。它只训练那些“同一道题里有的对、有的错”的样本。

这件事对 GSM8K 非常重要。假设 SFT 的单次答对率是 6%，同一道题采 16 次仍然全错的概率大约是：

\[
(1-0.06)^{16}\approx 37\%
\]

真实情况会受题目难度分布影响，但直觉足够明确：早期会有不少题是全错的。GRPO 会在这些题上白做一轮；DAPO 至少会尽量把训练机会留给有对比信号的题。

第二个改动是记录 `logp_old`。只要你要算 ratio，就必须知道采样时旧策略给这些 token 的概率：

\[
r_t(\theta)=
\exp(\log p_{\mathrm{new}}-\log p_{\mathrm{old}})
\]

第三个改动是 clip。这个 DAPO 版本用了非对称 clip：

```python
surrogate1 = ratio * adv
surrogate2 = torch.clamp(
    ratio,
    1.0 - args.clip_low,
    1.0 + args.clip_high,
) * adv
dapo_obj = torch.min(surrogate1, surrogate2)
```

比如 `clip_low=0.2`，`clip_high=0.28`，那么 ratio 范围是 `[0.8, 1.28]`。上界比 PPO 常见的 `1.2` 更宽一点，这就是所谓 Clip-Higher：允许正向概率提高得稍微多一点，但不要无限放飞。

不过这里必须说得严谨一点。就这类训练循环而言，如果 `old_logp` 是 rollout 时用当前参数算的，后面同一个 step 内只做一次 `optimizer.step()`，那么在真正更新参数之前，`new_logp` 和 `old_logp` 理论上应该非常接近。也就是说，ratio 大多接近 1，`clip_frac` 长期为 0 并不奇怪。

所以不要把 `clip_frac=0` 写成“clip 很稳”。更准确的说法是：

> 在当前实现里，clip 更像是为多轮更新或复用 rollout 预留的保险。日志里 `clip_frac` 长期接近 0，说明它实际参与得很少。DAPO 的主要收益，更可能来自 Dynamic Sampling，以及后面的探索项。

第四个改动是所谓 entropy bonus。这个版本里的代码大概是：

```python
entropy = -(logp_new * valid_mask).sum() / (...)
total_obj = dapo_obj + args.entropy_coef * entropy
```

严格说，这不是完整的 vocabulary entropy \(-\sum p\log p\)，而是对采样 token 的 negative log probability 做了一个样本级估计。它的作用更像是：不要让模型太快把采样分布压得过尖。对 GSM8K 这种任务，探索不足很危险，模型一旦只会输出一种短答案，reward 又长期为 0，后面就很难救回来。

所以 DAPO 可以这样理解：

```text
GRPO：有样本就训，但全对/全错没梯度
DAPO：先过滤掉没对比信号的题，再训练；clip 写在代码里，但这组日志里未必真正常触发；entropy 负责保留一点探索
```

这组实验里 DAPO 最好，`Pass@1` 最高到 28%。更稳妥的解释是“有效信号利用率更高”，而不是简单说“因为它有 Clip-Higher”。Clip-Higher 是算法设计的一部分，但要判断它在这次代码里贡献多大，得看 ratio 和 `clip_frac` 是否真的离开 1 和 0。

## 5. DPO：从“16 条都训练”变成“挑一对来比较”

DPO 和 GRPO/DAPO 的差别更大。它不再给 16 条回答各算一个 advantage，而是从 16 条里挑两条：

```python
chosen_idx = rewards_tensor.argmax().item()
rejected_idx = rewards_tensor.argmin().item()

if rewards[chosen_idx] == rewards[rejected_idx]:
    continue
```

reward 最高的是 chosen，reward 最低的是 rejected。如果 16 条全对或全错，就没有偏好差异，直接跳过。

于是 DPO 的训练数据从：

```text
同一道题的 16 条回答 + 16 个 reward
```

变成：

```text
同一道题的 1 条 chosen + 1 条 rejected
```

这是 DPO 最重要的取舍。它更稳定、更干净，但它也把 16 条采样里的很多信息丢掉了。比如 16 条里有 5 条对、11 条错，GRPO/DAPO 可以让 16 条都参与训练；DPO 通常只取最好的那条和最差的那条。

DPO 还需要一个冻结的 reference model：

```python
ref_model, _, _ = load_model("sft", device, phase="eval", ...)
ref_model.eval()
for param in ref_model.parameters():
    param.requires_grad = False
```

这个 reference model 是 SFT 起点的副本。当前模型可以变，但 reference 不变。DPO 比较的不是“chosen 本身概率有多高”，而是“当前模型相对 reference，是否更偏向 chosen 而不是 rejected”。

代码里的 sequence log probability 是这样算的：

```python
per_token_logp = -model_fn(inputs, targets, loss_reduction="none").view_as(inputs)
valid_mask = (targets >= 0).float()
logp_seq = (per_token_logp * valid_mask).sum(dim=-1)
```

注意这里是 sequence-level。整条回答的 token logp 被加成一个标量。这和 GRPO/DAPO 的 token-level 加权很不一样。

DPO loss 是：

\[
\mathcal{L}_{\mathrm{DPO}}
=
-
\log\sigma
\left(
\beta
\left[
\log\frac{\pi_\theta(y_w|x)}{\pi_{\mathrm{ref}}(y_w|x)}
-
\log\frac{\pi_\theta(y_l|x)}{\pi_{\mathrm{ref}}(y_l|x)}
\right]
\right)
\]

代码对应：

```python
delta = beta * (
    (logp_theta_w - logp_ref_w)
    - (logp_theta_l - logp_ref_l)
)
loss = -F.logsigmoid(delta).mean() / examples_per_rank
```

`delta` 可以理解成 implicit margin。它为正，说明当前模型相对 reference 更偏向 chosen；它为负，说明模型反而更偏向 rejected。

所以 DPO 日志要这样读：

```text
loss: 0.346574
r_chosen: 1.00
r_rejected: 0.00
implicit_margin: 0.0000
```

初始时 current model 和 reference model 一样，`delta=0`，所以：

\[
-\log\sigma(0)=0.693
\]

如果 `examples_per_rank=2`，代码又除以 2，那么 loss 就是 `0.693 / 2 ≈ 0.3465`。这正好对应日志里的 `0.346574`。

还有一个日志字段容易误读：

```text
Average chosen reward: 1.0
```

这不是“这一 step 的平均训练 reward”。它只是 chosen 样本的 reward。由于 chosen 本来就是 argmax，只要这道题里至少有一条答对，chosen reward 通常就是 1。这个指标更像是在确认“构造出来的偏好对里，chosen 确实比 rejected 好”，不能拿它和 GRPO/DAPO 的 rollout average reward 直接比较。

在这组实验里，DPO 最后能涨到 `Pass@1=22%`，但比 DAPO 慢。原因也直观：DPO 每道题只拿一对样本训练，样本利用率低；它的 sequence-level logp 又会把整条 chosen 全部推高，信用分配不如 token-level 或组内多样本方法细。

## 6. PPO：部件最全，但这版实现最容易掉进死区

PPO 这版代码加了很多东西。先列代码事实，不急着评价。

第一，它也加载了 reference model：

```python
ref_model, _, _ = load_model("sft", device, phase="eval", ...)
```

但这次运行里 `KL beta=0.0`，所以 reference model 实际没有进入 loss。日志里的启动行也写得很清楚：

```text
PPO eps=0.2, KL beta=0.0, target_kl=0.2, vf_coef=0.5, gae_lambda=0.95
```

第二，它记录 rollout 时的 old logp：

```python
logp_old_nll, hidden_old = model(inputs, targets, loss_reduction="none", return_hidden=True)
logp_old = -logp_old_nll.view_as(inputs)
```

第三，它加了一个独立的 value head：

```python
value_head = ValueHead(model.config.n_embd).to(device)
value_head_optimizer = torch.optim.AdamW(value_head.parameters(), lr=1e-3)
```

value head 用来预测每个 token 位置的价值 \(V(s_t)\)。这和 GRPO 完全不同。GRPO 的 advantage 是一条回答一个标量，广播给所有 token；PPO 的 advantage 是每个 response token 一个数。

第四，它把整条回答的 0/1 reward 放到最后一个 response token 上，再用 GAE 从后往前传：

```python
per_token_rewards = torch.zeros_like(values)
per_token_rewards[i, last_resp_pos[i]] = rewards[i]

delta = per_token_rewards[:, t] + gamma * next_val - values[:, t]
gae = delta + gamma * lam * gae
advantages[:, t] = gae * response_mask[:, t].float()
returns = (advantages + values) * response_mask.float()
```

这一步非常关键。GSM8K 的 reward 不是每个 token 都有，而是整条回答结束后才知道对错。代码为了套进 PPO/GAE，就把这个终局 reward 放在最后一个 response token，然后往前传播。

第五，它算 PPO-Clip：

```python
log_ratio = (logp_new - logp_old.detach()).clamp(-20.0, 20.0)
ratio = torch.exp(log_ratio)

surrogate1 = ratio * adv
surrogate2 = torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * adv
ppo_obj = torch.min(surrogate1, surrogate2)
```

第六，它还训练 value loss：

```python
value_pred_clipped = old_values + clamp(new_values - old_values, -eps, eps)
vf_loss1 = (new_values - returns) ** 2
vf_loss2 = (value_pred_clipped - returns) ** 2
value_loss = 0.5 * max(vf_loss1, vf_loss2)

loss = -ppo_obj + vf_coef * value_loss
```

从部件上看，这最像“完整 PPO”。但这组实验里它崩得最早。

原因不要写成“PPO 不行”。更准确的说法是：这版 PPO 在 GSM8K 的稀疏 0/1 reward 下，value head 和 GAE 很容易把训练带进死区。

初始 value head 最后一层是 0 初始化，早期 \(V\approx 0\)。如果某条回答 reward=1，GAE 会把正信号往前传；如果 reward=0，GAE 基本没有正信号。一旦模型输出开始变短，或者不再写出 `####` 这种可解析最终答案，reward 就会大量变成 0。然后：

```text
reward = 0
returns 接近 0
advantages 接近 0
value_loss 也接近 0
policy 没有正样本往回拉
```

这就是 PPO 日志里最危险的组合：

```text
reward: 0.0000
seq_len: 明显变短
approx_kl: 0.0000
clip_frac: 0.0000
vf_loss: 0.000000
```

不要把 `approx_kl≈0` 看成“策略很稳定”。在这里，它更像是“模型已经没有有效更新了”。同样，`vf_loss≈0` 也不一定是 value head 学好了，它可能只是所有目标都接近 0。

还有一个实现细节要点出来：这版 PPO 和 DAPO 一样，如果每个 rollout 只优化一次，并且 `optimizer.step()` 发生在所有 pass 之后，那么 `old_logp` 和 `new_logp` 多数时候来自同一份参数。ratio 接近 1，clip 很少真正工作。日志里 `clip_frac` 大多很小，也支持这一点。真正把 PPO 跑成 PPO，通常还需要对同一批 rollout 做多轮 minibatch 更新，或者至少让 old policy 和 new policy 之间真的产生参数差异。

在这组日志里，PPO 的崩溃非常清楚：

```text
Step 0  | Pass@1: 0.0575
Step 9  | reward: 0.7031, seq_len: 188.8
Step 45 | reward: 0.1094, seq_len: 152.3
Step 50 | reward: 0.0000, seq_len: 104.1
Step 60 | Pass@1: 0.0000
```

从 step 50 开始，reward 已经归零；到第一次评估 step 60，`Pass@1` 直接变成 0。后面即使继续跑到 step 1860，也全是 0。这个训练不是“慢”，而是很早就坏掉了。

## 7. 日志怎么读：先分清三种 step 和两种 reward

读这些日志，先记住三个层级。

训练启动行告诉你这次实验的形状：

```text
Calculated number of steps: 1868
Total sequences per step: 64
Calculated examples per rank: 2
```

评估行看验证集表现：

```text
Step 60 | Pass@1: 0.1800, Pass@2: ...
```

训练细节行看当前 rollout：

```text
Step 0/1868 | ex 0 | pass 0 | loss: ... | reward: ...
```

这里最容易混的是 `ex` 和 `pass`。`ex 0` 不是第 0 个训练 step，也不是第 0 条回答，而是当前 rank 在这个 optimizer step 里处理的第几道题；在这组 DAPO/DPO/PPO 配置里，每张卡有 2 道题，所以常见的是 `ex 0` 和 `ex 1`。`pass 0 / pass 1` 是显存切片：同一道题的 16 条回答分两次 forward，每次处理一半。评估里的 `Pass@1 / Pass@8` 才是验证指标：采 1 次或 8 次，有没有答对。它们不是一回事。

第二个容易混的是 reward。

GRPO/DAPO/PPO 的训练 reward 是当前 rollout 的平均 reward，可以粗略看作“这一批采样里答对比例是多少”。它很抖，因为每步遇到的题难度不同。

DPO 的 `Average chosen reward` 不是同一个东西。它只统计 chosen 样本的 reward。chosen 是从同题 16 条里挑出来的最好回答，所以这个数经常很高，不能直接拿来和 GRPO 的 average reward 比。

第三个是 loss。

GRPO/DAPO/PPO 的 policy loss 可以为正，也可以为负。因为它们本质是在最大化 policy objective，代码里取负后交给 optimizer 最小化。DPO loss 则是 `-logsigmoid(delta)`，天然非负。不要拿 DPO 的 loss 正数和 GRPO 的负数比较“谁更好”。

几个最容易误读的字段，可以先放在这里对齐一下：

| 字段 | 出现在哪类日志 | 直接含义 | 读日志时怎么看 |
| --- | --- | --- | --- |
| `ex` | DAPO / PPO 训练细节行 | 当前 rank 在这个 optimizer step 里处理的第几道题 | `ex 0`、`ex 1` 不是第几条采样答案，而是第几道 GSM8K 题 |
| `pass` | GRPO / DAPO / PPO 训练细节行 | 同一道题的 16 条回答被拆成第几次 forward | `pass 0`、`pass 1` 是显存切片；不要和评估指标 `Pass@1` 混在一起 |
| `clip_frac` | DAPO / PPO | 有多少有效 token 的 ratio 超过 clip 范围 | 高了说明更新经常撞边界；长期为 0 也不一定好，可能只是 clip 没真正参与 |
| `r_chosen` | DPO | chosen 回答的真实 GSM8K reward | 通常是 1，表示这道题里至少采到了一条答对的回答 |
| `implicit_margin` | DPO | 当前模型相对 reference 更偏向 chosen 还是 rejected | 大于 0 说明方向对；长期小于 0 说明模型反而在偏向 rejected |
| `approx_kl` | PPO | 新策略和 rollout 时旧策略之间的近似 KL | 太大说明更新猛；接近 0 也不一定健康，要和 reward、seq_len 一起看 |
| `vf_loss` | PPO | value head 预测 return 的回归误差 | 下降不一定是好事；如果 reward 也归零，可能只是 value 目标塌到了 0 |

`ex` 和 `pass` 是最先要分清的两个字段。比如：

```text
Step 0/1868 | ex 1 | pass 0 | ...
```

这不是“第 1 条回答的第 0 次采样”。更准确地说，它是：第 0 个 optimizer step 中，当前 rank 处理的第 2 道题，这道题的 16 条采样回答被拆成两批 forward，现在看到的是第 1 批。由于 DAPO/DPO/PPO 这组运行里 `examples_per_rank=2`，所以每个 step 常见的就是 `ex 0` 和 `ex 1`；由于 `num_samples=16`、`device_batch_size=8`，所以常见的就是 `pass 0` 和 `pass 1`。

DPO 里的 `r_chosen` 和 `implicit_margin` 也要分开。`r_chosen` 是外部 reward 函数打出来的真实 0/1 分数，表示 chosen 回答有没有答对；`implicit_margin` 是 DPO loss 里的模型偏好间隔，来自当前模型和 reference model 的 sequence log probability 差。一个是题目判分，一个是模型偏好，名字都像 reward，但不是同一种东西。

PPO 里的 `approx_kl` 和 `vf_loss` 则要连着 `reward` 和 `seq_len` 看。`approx_kl` 很小，只能说明新旧策略概率差别不大，不能说明输出质量没坏。`vf_loss` 很小，也只能说明 value head 和当前 return 目标接近；如果此时 reward 已经是 0，seq_len 又明显缩短，那它更像是训练进入死区，而不是 critic 终于学明白了。

### 7.1 GRPO 日志

典型行：

```text
Step 0/467 | Example step 0 | Pass 0 | loss: -0.001443 | Average reward: 0.9375
```

`Average reward=0.9375`，如果一共 16 条，就是 15 条答对。这个时候 advantage 很小：答对样本只有 `+0.0625`，答错样本是 `-0.9375`。loss 绝对值不大，说明这题基本会了，只是在微调。

另一种行：

```text
Step 0/467 | Example step 3 | Pass 0 | loss: -0.000000 | Average reward: 0.0
```

这是全错。reward 全是 0，advantage 全是 0，loss 也就是 0。看起来模型训练了一步，实际上没有得到可用信号。

GRPO 的评估轨迹是：

```text
Step 0   Pass@1: 0.0625
Step 60  Pass@1: 0.1225
Step 120 Pass@1: 0.1650
Step 180 Pass@1: 0.1300
Step 240 Pass@1: 0.1450
```

可以读成：它确实把 SFT 的能力往上推了一段，但很快遇到上限，后面开始波动。

### 7.2 DAPO 日志

典型行：

```text
Step 0/1868 | ex 0 | pass 0 | loss: -0.015651 | reward: 1.0000 | clip_frac: 0.0000
Step 0/1868 | ex 0 | pass 1 | loss:  0.032404 | reward: 0.8750 | clip_frac: 0.0000
Step 0/1868 | reward: 0.4844 | seq_len: 225.3 | clip_frac: 0.0000
```

这里的 `clip_frac=0` 不要过度解读。早期 ratio 接近 1，clip 本来就不该频繁触发。如果整个训练过程中都接近 0，那说明 clip 可能没有真正参与多少。

DAPO 真正值得看的是它的评估曲线：

```text
Step 0    Pass@1: 0.0600
Step 60   Pass@1: 0.1800
Step 600  Pass@1: 0.2300
Step 1080 Pass@1: 0.2800
Step 1140 Pass@1: 0.2800
```

它不是每一步都上升，step 180 还掉到过 10%。但整体趋势最好。这个结果最朴素的解释是：Dynamic Sampling 让它更少浪费在无信号题上，采样效率比 GRPO 高。

### 7.3 DPO 日志

典型行：

```text
Step 0/1868 | Example step 0 | loss: 0.346574 | r_chosen: 1.00 | r_rejected: 0.00 | implicit_margin: 0.0000
```

这行的意思是：这道题里至少采到了一条对的和一条错的，所以能构造偏好对。`r_chosen: 1.00` 是 chosen 回答的真实 reward，说明它答对了；`r_rejected: 0.00` 是 rejected 回答的真实 reward，说明它答错了。这里的 `r_` 不是模型内部的偏好分数，而是 GSM8K 规则打出来的 0/1 结果。

`implicit_margin` 是 DPO 真正关心的隐式偏好间隔，也就是当前模型相对 reference 对 chosen 和 rejected 的偏好差。初始模型和 reference 一样，margin 是 0，loss 是 `0.693 / examples_per_rank`。

后面如果看到：

```text
implicit_margin > 0
```

说明当前模型相对 reference 更偏向 chosen。如果长期小于 0，就是模型偏好方向反了。

DPO 的评估轨迹是：

```text
Step 0    Pass@1: 0.0600
Step 60   Pass@1: 0.0800
Step 180  Pass@1: 0.1200
Step 420  Pass@1: 0.1600
Step 1260 Pass@1: 0.2200
Step 1440 Pass@1: 0.1500
```

它能涨，但慢，而且后期不稳。这和它的数据利用方式对得上：每题只拿一对 chosen/rejected，信息压缩得比较狠。

### 7.4 PPO 日志

PPO 的日志字段最多：

```text
loss
reward
approx_kl
clip_frac
vf_loss
```

这里的 `approx_kl` 是新旧策略之间的近似 KL，用来观察策略有没有离 rollout 时的旧策略太远；它越大，说明更新越激进。`clip_frac` 是 PPO ratio 触发裁剪的比例：有多少 token 或样本的 `ratio` 超出了 `[1-eps, 1+eps]`。`vf_loss` 是 value head 的回归误差，衡量价值函数预测的 return/advantage 目标有多不准。

step 0 看起来并不坏：

```text
Step 0/1868 | reward: 0.2812 | seq_len: 187.9 | approx_kl: 0.0000 | clip_frac: 0.0000 | vf_loss: 0.008542
```

但是到 step 50：

```text
Step 50/1868 | reward: 0.0000 | seq_len: 104.1 | approx_kl: 0.0002 | clip_frac: 0.0028 | vf_loss: 0.000673
```

这基本就是训练事故现场。`approx_kl` 仍然很小，说明不是一次巨大的策略跳跃把模型打飞；`clip_frac` 也很低，说明 PPO clip 并没有频繁出手限制更新。真正危险的是 reward 归零、seq_len 缩短，同时 `vf_loss` 也在变小：这不一定代表 value head 学好了，更可能是 rollout 已经没有奖励信号，value 目标也跟着塌到接近 0。模型正在进入“短输出、无奖励、无有效梯度”的状态。

最终评估也证实了：

```text
Step 60   Pass@1: 0.0000
Step 120  Pass@1: 0.0000
Step 1860 Pass@1: 0.0000
```

PPO 不是晚点才学起来，而是在早期就塌了。

## 8. 结果对比：这组实验的主轴是有效信号

`Pass@1` 曲线可以整理成这样：

| 评估步 | GRPO | DAPO | DPO | PPO |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 6.25% | 6.00% | 6.00% | 5.75% |
| 60 | 12.25% | 18.00% | 8.00% | 0.00% |
| 120 | 16.50% | 17.00% | 8.00% | 0.00% |
| 180 | 13.00% | 10.00% | 12.00% | 0.00% |
| 420 | 16.25% | 18.00% | 16.00% | 0.00% |
| 600 | - | 23.00% | 9.00% | 0.00% |
| 1080 | - | 28.00% | 12.00% | 0.00% |
| 1140 | - | 28.00% | 14.00% | 0.00% |
| 1260 | - | 22.00% | 22.00% | 0.00% |

按 peak `Pass@1` 看：

| 算法 | Peak Pass@1 | 到达 step | 怎么理解 |
| --- | ---: | ---: | --- |
| DAPO | 28.0% | 1080 / 1140 | 最会利用有对比信号的题 |
| DPO | 22.0% | 1260 | 能学，但样本信息被压成一对，提升慢 |
| GRPO | 16.5% | 120 | 简单有效，但全对/全错浪费训练 |
| PPO | 5.75% 起点，之后归零 | 约 step 50 后崩溃 | value/GAE 在稀疏奖励下进入死区 |

这组实验最值得带走的结论，不是“DAPO 一定强于 DPO，DPO 一定强于 GRPO，PPO 一定不能用”。这个结论太粗了。

更准确的说法是：

> 在 nanochat 这个规模、GSM8K 这种 0/1 稀疏奖励、每题采样 16 条的设置下，谁能更稳定地拿到并利用“同题有对有错”的信号，谁就更占便宜。

GRPO 能学，是因为它有组内比较。DAPO 更强，是因为它跳过了无信号样本，让训练更集中。DPO 能学，但它把 16 条样本压缩成一对，信息利用率低。PPO 部件最多，但这版实现引入了 value head 和 GAE，在终局稀疏奖励下更容易失稳；一旦输出长度和 reward 同时塌掉，训练就很难恢复。

最后给一个读日志的快速诊断表：

| 现象 | 更可能说明什么 | 该怎么读 |
| --- | --- | --- |
| `reward` 单步波动 | 当前题目难度不同 | 正常，不要只看单步 |
| `Pass@1` 连续多次上升 | 模型真的在变强 | 这是最重要的验证指标 |
| 全对或全错很多 | 组内 advantage 没信号 | GRPO 会浪费，DAPO 会跳过 |
| `seq_len` 快速变短 | 模型可能提前结束或不写最终答案 | 尤其要警惕 reward 同时下降 |
| DPO `implicit_margin < 0` | 当前模型更偏向 rejected | 偏好方向反了 |
| PPO `reward=0` 且 `vf_loss≈0` | 可能进入死区 | 不是 value 学好了，而是目标没信号 |
| `clip_frac≈0` | ratio 很少越界 | 不一定是稳定，也可能是 clip 没参与 |
| `approx_kl` 很小但 reward 变差 | 策略没大幅偏离旧策略，但输出质量仍在掉 | KL 小不等于训练健康 |
| `r_chosen=1, r_rejected=0` | DPO 成功构造出一对对错样本 | 这是偏好训练的有效样本来源 |

这篇代码最适合初学者的地方，在于它把 RFT 的基本链路摊开了：采样、打分、构造训练信号、乘上 log probability、反向传播。看懂这条线，再去看 GRPO、DAPO、DPO、PPO，就不会只是在背算法名。

真正的重点不是名字，而是信号。

GSM8K 的 reward 只有 0 和 1。训练能不能成，首先取决于你能不能持续拿到有区分度的样本；其次才是 clip、value head、reference model 这些工具怎么接上去。工具接得好，是安全带。接不好，就是多出来的绳结。
