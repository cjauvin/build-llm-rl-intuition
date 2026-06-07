"""Builds from_sl_to_rl.ipynb — an intuition ladder from supervised learning to RL."""

import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

cells = []


def md(src):
    cells.append(new_markdown_cell(src.strip()))


def code(src):
    cells.append(new_code_cell(src.strip()))


# ----------------------------------------------------------------------------
md(r"""
# From Supervised Learning to RL: an intuition ladder

You know supervised learning (SL) deeply. This notebook builds RL intuition by **starting from SL and changing one thing at a time**, until you arrive at the algorithms used for LLM post-training. Every algorithm runs on the *same* tiny toy model and task, in seconds, on CPU — so you can diff the code and *feel* what each idea adds.

**The ladder:**

| Rung | Algorithm | The one new idea |
|---|---|---|
| 0 | **SFT** | your home turf: cross-entropy on labeled data |
| 1 | **Best-of-N (rejection sampling)** | no labels — train on your own *filtered* outputs; RL with zero new math |
| 2 | **REINFORCE** | from keep/drop to *continuous* weighting: the policy gradient |
| 3 | **REINFORCE + baseline** | only *relative* reward matters: grade on a curve |
| 4 | **PPO** | reuse expensive samples safely (ratio + clipping + a learned critic) |
| 5 | **GRPO** | fire the critic — a *group* of your own samples is the curve |
| 6 | **Reward model + hacking** | where rewards come from — and how optimizers exploit them |
| 7 | **DPO** | collapse the whole pipeline into one supervised contrastive loss |

Then **Phase 2** at the end maps all of this onto classic RL (gridworld, Q-learning) so you see which parts of "real RL" the LLM setting let us quietly ignore.

> Running in Colab or a fresh kernel? Everything needs only `torch` and `matplotlib`
> (`pip install torch matplotlib` — locally, this project uses `uv sync`).
""")

# ----------------------------------------------------------------------------
md(r"""
## The toy world

Real LLM post-training: a **prompt** goes in, the model generates a **response**, and something **scores** it (a human, a reward model, or a verifier that checks the math).

Our miniature version:

- The vocabulary is the **digits 0–9**.
- A *prompt* is a single digit, e.g. `3`.
- A *good response* **counts upward** (mod 10): `3 → 4 5 6 7 8`.
- The **reward** is the fraction of tokens that correctly continue the count — a number in $[0, 1]$.

This mimics **RLVR** (RL with *verifiable* rewards — e.g. "did the model's answer match the math solution?"), which is exactly the regime where GRPO became famous. The reward is a black box: it scores *any* output, but it can't tell you *what to output* — that asymmetry is the whole reason RL exists.
""")

code(r"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

torch.manual_seed(0)

VOCAB = 10   # the tokens are the digits 0..9
T = 5        # length of a "response"

def reward_fn(prompts, responses):
    '''Score responses: fraction of tokens that correctly count up (mod 10).
    prompts: (B,)   responses: (B, T)   ->   rewards: (B,) in [0, 1]'''
    prev = torch.cat([prompts.unsqueeze(1), responses[:, :-1]], dim=1)
    correct = (responses == (prev + 1) % VOCAB).float()
    return correct.mean(dim=1)

def correct_continuation(prompts):
    '''The ground-truth "label" a supervised dataset would contain.'''
    steps = torch.arange(1, T + 1)
    return (prompts.unsqueeze(1) + steps) % VOCAB

p = torch.tensor([3, 9])
good = correct_continuation(p)
flawed = torch.tensor([[4, 5, 9, 7, 8],
                       [1, 2, 3, 4, 5]])
print("prompts:          ", p.tolist())
print("perfect responses:", good.tolist(), "-> rewards", reward_fn(p, good).tolist())
print("flawed responses: ", flawed.tolist(), "-> rewards", reward_fn(p, flawed).tolist())
""")

# ----------------------------------------------------------------------------
md(r"""
## The "LLM"

A miniature autoregressive model: embedding → GRU → next-token logits. ~10k parameters instead of 10B, but the **interface is identical** to a real LLM:

- `generate()` — sample tokens one at a time, each conditioned on the ones before. This is `model.generate()`.
- `seq_logprobs()` — given an existing sequence, compute the log-probability the model assigns to each token (teacher forcing). **This is the exact forward pass you already know from supervised learning** — every algorithm below is built from these two operations and nothing else.
""")

code(r"""
class TinyLM(nn.Module):
    '''A miniature autoregressive "language model".'''
    def __init__(self, d_emb=32, d_hid=64):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, d_emb)
        self.gru = nn.GRU(d_emb, d_hid, batch_first=True)
        self.head = nn.Linear(d_hid, VOCAB)

    def forward(self, tokens, h=None):
        out, h = self.gru(self.emb(tokens), h)
        return self.head(out), h          # logits: (B, L, VOCAB)

def generate(model, prompts, greedy=False):
    '''Autoregressive generation, exactly like an LLM.
    Returns sampled tokens (B, T) and their per-token log-probs (B, T).'''
    inp, h = prompts.unsqueeze(1), None
    tokens, logps = [], []
    for _ in range(T):
        logits, h = model(inp, h)
        logits = logits[:, -1]
        if greedy:
            nxt = logits.argmax(dim=-1)
        else:
            nxt = torch.distributions.Categorical(logits=logits).sample()
        logp = F.log_softmax(logits, dim=-1).gather(1, nxt.unsqueeze(1)).squeeze(1)
        tokens.append(nxt)
        logps.append(logp)
        inp = nxt.unsqueeze(1)
    return torch.stack(tokens, dim=1), torch.stack(logps, dim=1)

def seq_logprobs(model, prompts, responses):
    '''Log-prob the model assigns to GIVEN sequences (teacher forcing).
    The same forward pass as the supervised loss.  ->  (B, T)'''
    inp = torch.cat([prompts.unsqueeze(1), responses[:, :-1]], dim=1)
    logits, _ = model(inp)
    return F.log_softmax(logits, dim=-1).gather(2, responses.unsqueeze(2)).squeeze(2)

@torch.no_grad()
def evaluate(model):
    '''Mean reward of greedy decoding over all 10 prompts.'''
    prompts = torch.arange(VOCAB)
    responses, _ = generate(model, prompts, greedy=True)
    return reward_fn(prompts, responses).mean().item()

@torch.no_grad()
def show(model, prompts=(2, 7, 9)):
    for d in prompts:
        p = torch.tensor([d])
        seq, _ = generate(model, p, greedy=True)
        print(f"  prompt {d} -> {seq[0].tolist()}   reward {reward_fn(p, seq).item():.2f}")

model = TinyLM()
print(f"parameters: {sum(x.numel() for x in model.parameters()):,}")
print(f"untrained model reward (chance is ~0.10): {evaluate(model):.2f}")
show(model)
""")

# ----------------------------------------------------------------------------
md(r"""
## Rung 0 — SFT: your home turf

Supervised fine-tuning is *exactly* the supervised learning you know: a dataset of (prompt, correct response) pairs, next-token cross-entropy, done. The loss for one example is

$$\mathcal{L}_{\text{SFT}} = -\log p_\theta(y^* \mid x) = -\sum_t \log p_\theta(y^*_t \mid x, y^*_{<t})$$

**One deliberate twist:** we only give SFT labels for prompts **0–4**. Prompts 5–9 have no labels — but our reward function can still *score* them. This is the standard situation that motivates RL post-training: *it is far easier to judge an output than to write one* (you can check a proof without being able to write it).
""")

code(r"""
torch.manual_seed(0)
sft_model = TinyLM()
opt = torch.optim.Adam(sft_model.parameters(), lr=3e-3)

SFT_PROMPTS = torch.arange(5)          # labels exist ONLY for prompts 0..4

for step in range(300):
    prompts = SFT_PROMPTS[torch.randint(0, 5, (64,))]
    targets = correct_continuation(prompts)            # the "labels"
    # plain next-token cross-entropy — ordinary supervised learning
    inp = torch.cat([prompts.unsqueeze(1), targets[:, :-1]], dim=1)
    logits, _ = sft_model(inp)
    loss = F.cross_entropy(logits.reshape(-1, VOCAB), targets.reshape(-1),
                           label_smoothing=0.1)        # keep the model a bit "unsure"
    opt.zero_grad(); loss.backward(); opt.step()

with torch.no_grad():
    seen, unseen = torch.arange(5), torch.arange(5, 10)
    r_seen = reward_fn(seen, generate(sft_model, seen, greedy=True)[0]).mean()
    r_unseen = reward_fn(unseen, generate(sft_model, unseen, greedy=True)[0]).mean()

print(f"reward on prompts WITH labels    (0-4): {r_seen:.2f}")
print(f"reward on prompts WITHOUT labels (5-9): {r_unseen:.2f}")
show(sft_model)
""")

md(r"""
SFT nails what it was shown and is shaky where it had no labels (typically the mod-10 wraparound, e.g. `9 → 0`, which never appears as a target in the 0–4 data). We have a reward that *knows* those outputs are wrong — but no labels. **Cross-entropy cannot eat a reward.** That's the gap RL fills.

*(Why `label_smoothing`? It keeps the model from becoming totally deterministic — some output randomness is what RL will use as **exploration**. Real LLMs are naturally entropic for the same effect.)*
""")

# ----------------------------------------------------------------------------
md(r"""
## Rung 1 — Best-of-N (rejection sampling): RL with zero new math

Before any new theory, here is the simplest possible way to use a reward — so simple it barely feels like a new algorithm:

> **Generate $N$ candidate responses per prompt. Keep the best one. Do ordinary SFT on the keepers. Repeat.**

The training loss is *literally the SFT loss* — the only new code is an `argmax` over rewards. Yet look at what just changed, because these are the two defining features of RL, and they are both already here:

1. the model **trains on its own outputs** (and as it improves, its training data improves with it),
2. the supervision is a **scalar judgment**, not a target — so we need no labels, and can train on **all 10 prompts**, including the 5 that SFT never had answers for.

This is **rejection sampling fine-tuning** (also: Best-of-N distillation, RAFT; with search in the loop it becomes *expert iteration*). It is not a pedagogical strawman — Llama's post-training leaned on it heavily, and reasoning pipelines use it constantly.

*(Note we start from the SFT checkpoint — that's why all of this is called* post*-training. From-scratch works on this toy too, just slower; try `TinyLM()` instead of the deepcopy.)*
""")

code(r"""
def run_best_of_n(rounds=20, n_prompts=32, N=8, sft_steps=20, lr=1e-3, log_every=10):
    torch.manual_seed(0)
    model = copy.deepcopy(sft_model)       # start from SFT, like real post-training
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history, gstep = [(0, evaluate(model))], 0
    for rnd in range(rounds):
        # -- 1. generate N candidates per prompt, keep the best (the only "RL") --
        with torch.no_grad():
            prompts = torch.randint(0, VOCAB, (n_prompts,)).repeat_interleave(N)
            responses, _ = generate(model, prompts)
            R = reward_fn(prompts, responses).view(n_prompts, N)
            best = torch.arange(n_prompts) * N + R.argmax(dim=1)
            kept_p, kept_y = prompts[best], responses[best]
        # -- 2. ordinary SFT on the keepers -------------------------------------
        for _ in range(sft_steps):
            loss = -seq_logprobs(model, kept_p, kept_y).mean()   # = cross-entropy
            opt.zero_grad(); loss.backward(); opt.step()
            gstep += 1
            if gstep % log_every == 0:
                history.append((gstep, evaluate(model)))
    return model, history

bon_model, bon_hist = run_best_of_n()
print(f"SFT start: {evaluate(sft_model):.2f}  ->  after Best-of-N: {bon_hist[-1][1]:.2f}")
show(bon_model)
""")

md(r"""
It reaches 1.00 — on a task this easy, *filter and imitate* is all you need. But the keep/drop filter throws information away, and that costs it twice:

- the $N-1$ discarded siblings were just as expensive to generate as the winner, and they taught **nothing** — even though a discarded 0.8 and a discarded 0.0 say very different things;
- it can only *imitate its own best samples* — there is no way to push probability **away** from bad behavior, only to crowd it out.

The next rung repairs both with one idea: replace the binary filter with continuous weights. That requires the only genuinely new math on this ladder.
""")

# ----------------------------------------------------------------------------
md(r"""
## The bridge: from labels to rewards — *the most important cell in this notebook*

**Supervised learning** moves probability toward a *given* answer:

$$\nabla_\theta \,\mathcal{L}_{\text{SFT}} = -\nabla_\theta \log p_\theta(y^* \mid x)$$

**RL** wants to maximize *expected reward over the model's own outputs*: $J(\theta) = \mathbb{E}_{y \sim p_\theta(\cdot \mid x)}\left[ R(y) \right]$. The difficulty: $y$ is *sampled*, and sampling isn't differentiable. The classic identity (the "log-derivative trick") fixes that:

$$\nabla_\theta J = \mathbb{E}_{y \sim p_\theta} \big[\, R(y)\, \nabla_\theta \log p_\theta(y \mid x) \,\big]$$

Stare at it next to the SFT gradient. It says:

> **Sample from yourself, then do SFT on your own samples — but scale each one's gradient by its reward.**

Best-of-N was the crude binary version of exactly this: keep = weight 1, drop = weight 0. The identity says the continuous version is not a heuristic — it is *the* gradient of expected reward.

- A sample with reward 0.9 → strong "learn this" signal.
- A sample with reward 0.1 → weak signal.
- (Later, with *advantages*) a **negative** score → actively **unlearn** it: gradient *ascent* on its log-prob becomes *descent*.

That's REINFORCE (Williams, 1992) and honestly, that's the only genuinely new math on this entire ladder. Every later rung — baselines, PPO, GRPO — is engineering to reduce the **variance** and **instability** of this one estimator. DPO is the move that sidesteps it altogether.

Two things changed versus SL, and they are *the* two defining features of RL:

1. **The data distribution depends on the model** (it trains on its own outputs — and as it changes, its data changes).
2. **The signal is a scalar judgment, not a target** (the reward says *how good*, never *what instead*).
""")

# ----------------------------------------------------------------------------
md(r"""
## Rung 2 — REINFORCE

The loop, in words: *generate → score → weighted-SFT on your own generations*. The data flow is Best-of-N's, but no sample is wasted and no information discarded: **every** sample contributes a gradient, scaled by — and soon, *signed* by — how good it was.
""")

code(r"""
def run_reinforce(steps=400, batch=64, lr=1e-3, use_baseline=False, log_every=10):
    torch.manual_seed(0)
    model = copy.deepcopy(sft_model)      # start from SFT, like real post-training
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    baseline, history = 0.5, []
    for step in range(steps + 1):
        prompts = torch.randint(0, VOCAB, (batch,))   # ALL prompts: no labels needed!
        responses, logps = generate(model, prompts)   # 1. the model writes its own data
        R = reward_fn(prompts, responses)             # 2. ...and gets graded
        if use_baseline:                              #    (rung 2 — ignore for now)
            adv = R - baseline
            baseline = 0.9 * baseline + 0.1 * R.mean().item()
        else:
            adv = R
        # 3. "SFT on your own samples, weighted by score"
        loss = -(adv * logps.sum(dim=1)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % log_every == 0:
            history.append((step, evaluate(model)))
    return model, history

reinforce_model, reinforce_hist = run_reinforce()
print(f"SFT start: {evaluate(sft_model):.2f}  ->  after REINFORCE: {reinforce_hist[-1][1]:.2f}")
show(reinforce_model)
""")

md(r"""
Compare the loss lines directly:

```python
loss = F.cross_entropy(logits, targets)        # SFT:       targets from a dataset
loss = -(R * logps.sum(dim=1)).mean()          # REINFORCE: targets from the model, weighted by R
```

It works — the reward climbs on prompts that never had labels. But notice the wobble in the curve (we'll plot it below). Two reasons:

1. **All rewards here are positive**, so *every* sample gets pushed up, good and mediocre alike — they only differ in *how hard*. The mediocre ones are mostly noise.
2. The gradient is a **Monte-Carlo estimate** from a handful of lucky/unlucky samples. Its variance is enormous; this is *the* classic disease of REINFORCE.
""")

# ----------------------------------------------------------------------------
md(r"""
## Rung 3 — Baselines: grade on a curve

Key fact: subtracting any constant $b$ from the reward **doesn't change the expected gradient** (because $\mathbb{E}[\nabla \log p] = \nabla \mathbb{E}[1] = 0$), but it can shrink the variance dramatically:

$$\nabla_\theta J = \mathbb{E}\big[\, (R(y) - b)\, \nabla_\theta \log p_\theta(y) \,\big]$$

$R - b$ is called the **advantage**: *how much better than expected was this sample?* With $b \approx$ the average reward:

- better-than-average samples get pushed **up**,
- worse-than-average samples get pushed **down** (negative weight = unlearning!),
- and an average sample correctly contributes ~nothing instead of noise.

This is "grading on a curve", and it's the conceptual seed of *everything* that follows: **PPO's critic and GRPO's group statistics are just two different ways to compute a good baseline.** Here we use the cheapest possible one — a running mean of recent rewards (that's the `use_baseline=True` branch you already saw).
""")

code(r"""
reinforce_b_model, reinforce_b_hist = run_reinforce(use_baseline=True)
print(f"final reward: {reinforce_b_hist[-1][1]:.2f}")

plt.figure(figsize=(8, 4))
plt.plot(*zip(*reinforce_hist), label="REINFORCE", alpha=0.8)
plt.plot(*zip(*reinforce_b_hist), label="REINFORCE + baseline", alpha=0.8)
plt.axhline(evaluate(sft_model), color="gray", ls="--", lw=1, label="SFT start")
plt.xlabel("iteration"); plt.ylabel("eval reward"); plt.ylim(0, 1.05)
plt.legend(); plt.grid(alpha=0.3); plt.title("One line of code, much less noise")
plt.show()
""")

# ----------------------------------------------------------------------------
md(r"""
## Rung 4 — PPO: reuse expensive samples, carefully

Two remaining pains, both *economic*:

1. **Each batch is used exactly once.** The math of rung 1 requires samples from the *current* policy ("on-policy"); after one gradient step the policy changed, so the data is stale. For LLMs, generation is *the* dominant cost — throwing samples away after one gradient step is painful.
2. **One bad update can wreck the policy** — and because the model generates its own training data, a wrecked policy produces wrecked data. SL never has this failure mode: your dataset can't be damaged by a bad step. In RL it can. This is why RL people are obsessed with *small, trusted* steps.

**PPO** (Proximal Policy Optimization, 2017) fixes both with one mechanism. Take several gradient steps on the same batch, but for each sample track the **ratio**

$$r_t(\theta) = \frac{p_\theta(y_t \mid \cdot)}{p_{\theta_\text{old}}(y_t \mid \cdot)}$$

— "how far has my policy already moved on this token?" — and **clip** the objective so that once the ratio leaves $[1-\epsilon,\, 1+\epsilon]$, that token stops contributing gradient:

$$\mathcal{L}_{\text{PPO}} = -\,\mathbb{E}\Big[ \min\big( r_t A,\; \text{clip}(r_t,\, 1\!-\!\epsilon,\, 1\!+\!\epsilon)\, A \big) \Big]$$

Squeeze the data, but never *too* hard. PPO also upgrades the baseline: instead of one global running mean, a small learned **critic** $V_\phi(\text{state})$ predicts the expected reward *for each prompt* (some prompts are intrinsically harder — they deserve their own curve). Policy + critic together = **actor-critic**.

> Sanity check for your SL brain: if you do exactly **one** gradient step per batch, the ratio is $1$, clipping does nothing, and PPO *is* REINFORCE with a learned baseline. PPO = REINFORCE + permission to take a few extra steps on data you already paid for.
""")

code(r"""
def run_ppo(steps=400, batch=64, lr=1e-3, clip_eps=0.2, k_epochs=4, log_every=10):
    torch.manual_seed(0)
    model = copy.deepcopy(sft_model)
    # the critic: a tiny second network predicting expected reward per prompt
    critic = nn.Sequential(nn.Embedding(VOCAB, 16), nn.Flatten(), nn.Linear(16, 1))
    opt = torch.optim.Adam(list(model.parameters()) + list(critic.parameters()), lr=lr)
    history = []
    for step in range(steps + 1):
        # -- 1. collect experience (no grad: this is just data acquisition) --------
        with torch.no_grad():
            prompts = torch.randint(0, VOCAB, (batch,))
            responses, old_logps = generate(model, prompts)
            R = reward_fn(prompts, responses)
        # -- 2. squeeze the batch for several epochs -------------------------------
        for _ in range(k_epochs):
            V = critic(prompts.unsqueeze(1)).squeeze(1)        # per-prompt baseline
            adv = (R - V).detach().unsqueeze(1)                # the advantage
            new_logps = seq_logprobs(model, prompts, responses)
            ratio = torch.exp(new_logps - old_logps)           # how far have we moved?
            policy_loss = -torch.min(
                ratio * adv,
                torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv,
            ).mean()
            value_loss = F.mse_loss(V, R)                      # teach critic to predict R
            loss = policy_loss + 0.5 * value_loss
            opt.zero_grad(); loss.backward(); opt.step()
        if step % log_every == 0:
            history.append((step, evaluate(model)))
    return model, history

ppo_model, ppo_hist = run_ppo()
print(f"final reward: {ppo_hist[-1][1]:.2f}")
show(ppo_model)
""")

md(r"""
What to notice in the code, top to bottom:

- **Data collection and optimization are now separate phases** (the `no_grad` block vs the `k_epochs` loop). In REINFORCE they were fused. This separation — *act, then learn from a buffer of experience* — is the standard shape of serious RL code.
- `old_logps` is the price of reuse: you must remember what the policy believed *when it generated the data*.
- The `min(...)`/`clamp(...)` line looks cryptic but says something simple: *take the pessimistic estimate, and give zero reward for pushing a token's probability beyond ±20% of where it started*.
- The critic costs us: a second model, a second loss, and in real RLHF it's a second *LLM-sized* network that's notoriously fiddly to train. Remember that pain — it's GRPO's whole reason to exist.
""")

# ----------------------------------------------------------------------------
md(r"""
## Rung 5 — GRPO: fire the critic, the group is the curve

GRPO (Group Relative Policy Optimization — DeepSeekMath 2024, then the engine of DeepSeek-R1) starts from one observation: the critic exists only to answer *"what reward should I have expected for this prompt?"*. But there's a free, dead-simple estimate of that:

> **Sample a *group* of $G$ responses for the same prompt and use the group's mean reward as the baseline.**

$$A_i = \frac{R_i - \text{mean}(R_1, \dots, R_G)}{\text{std}(R_1, \dots, R_G)}$$

Each response is graded *relative to its own siblings*: better than your siblings → reinforced; worse → suppressed; all identical (all right or all wrong) → zero gradient, nothing to learn from this prompt. It's a small tournament among the model's own outputs. Everything else — ratio, clipping, multiple epochs — is inherited from PPO unchanged.

Why this matters at LLM scale: no value network at all (in RLHF terms, you just deleted a 70B-parameter critic), and it pairs perfectly with *verifiable* rewards where $R$ is often binary — the group turns sparse 0/1 grades into a usable learning signal.

*(A cousin worth knowing: **RLOO** — plain REINFORCE with a leave-one-out group mean as baseline, no clipping. The 2024 "Back to Basics" paper argued it's often all you need; GRPO is the variant that stuck.)*
""")

code(r"""
def run_grpo(steps=400, n_prompts=8, G=8, lr=1e-3, clip_eps=0.2, k_epochs=4, log_every=10):
    torch.manual_seed(0)
    model = copy.deepcopy(sft_model)
    opt = torch.optim.Adam(model.parameters(), lr=lr)     # NO critic to optimize
    history = []
    for step in range(steps + 1):
        with torch.no_grad():
            # G responses PER PROMPT: e.g. prompts = [3,3,3,3,3,3,3,3, 7,7,...]
            prompts = torch.randint(0, VOCAB, (n_prompts,)).repeat_interleave(G)
            responses, old_logps = generate(model, prompts)
            R = reward_fn(prompts, responses)
            # the whole trick: baseline = your own group's statistics
            Rg = R.view(n_prompts, G)
            adv = (Rg - Rg.mean(dim=1, keepdim=True)) / (Rg.std(dim=1, keepdim=True) + 1e-4)
            adv = adv.view(-1, 1)
        for _ in range(k_epochs):                          # the rest is PPO verbatim
            new_logps = seq_logprobs(model, prompts, responses)
            ratio = torch.exp(new_logps - old_logps)
            loss = -torch.min(
                ratio * adv,
                torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv,
            ).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        if step % log_every == 0:
            history.append((step, evaluate(model)))
    return model, history

grpo_model, grpo_hist = run_grpo()
print(f"final reward: {grpo_hist[-1][1]:.2f}")
show(grpo_model)
""")

md(r"""
Diff GRPO against PPO — it's almost embarrassingly small:

| | PPO | GRPO |
|---|---|---|
| sampling | 64 different prompts | 8 prompts × 8 responses each |
| baseline | learned critic $V_\phi(\text{prompt})$ | group mean (and std) |
| extra parameters | a whole second network | **none** |
| ratio + clip + reuse | ✓ | ✓ (identical) |

*(One thing real GRPO adds that we skip for clarity: a **KL penalty toward the frozen SFT model**, $-\beta\,\mathrm{KL}(\pi_\theta \,\|\, \pi_{\text{ref}})$, so the policy can't drift into degenerate reward-hacking gibberish. Hold that thought — the same reference model is about to star in DPO.)*
""")

# ----------------------------------------------------------------------------
md(r"""
## Rung 6 — Where rewards come from: train a judge, then watch it get gamed

Everything so far called a *perfect* reward function — a verifier (the RLVR regime). But for "be helpful, don't be sycophantic", no verifier exists. What exists is **human preferences**: *response A beats response B*. Stage 1 of classic **RLHF** (InstructGPT, 2022) turns those into a reward by fitting a **reward model** $r_\phi$ under the Bradley–Terry assumption:

$$p(A \succ B) = \sigma\big(r_\phi(A) - r_\phi(B)\big)$$

Look at the loss in the code below: `-logsigmoid(r(chosen) - r(rejected))`. **That's logistic regression** — fitting a reward model is supervised learning, your home turf again. Stage 2 is then any RL rung you like (we'll use GRPO) with `reward_fn` swapped for $r_\phi$.

One deliberate handicap: our reward model judges the response **without seeing the prompt** — a caricature of an annotator who grades answers without reading the questions. Real reward models see everything and are still imperfectly fit (length bias, format fetishes, a soft spot for confident agreement). Ours is just *legibly* imperfect, so you can watch the mechanics of what a strong optimizer does to a weak judge.
""")

code(r"""
class BlindRM(nn.Module):
    '''A reward model that judges the response WITHOUT seeing the prompt.
    (Same backbone as TinyLM with a scalar head — real RMs are LLMs with a scalar head.)'''
    def __init__(self, d_emb=32, d_hid=64):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, d_emb)
        self.gru = nn.GRU(d_emb, d_hid, batch_first=True)
        self.head = nn.Linear(d_hid, 1)

    def forward(self, responses):
        _, h = self.gru(self.emb(responses))
        return self.head(h.squeeze(0)).squeeze(-1)     # one scalar score per sequence

def make_preference_pair(prompts):
    '''A "human" labeler: chosen = correct counting; rejected = same, ~half corrupted.'''
    chosen = correct_continuation(prompts)
    noise = torch.randint(1, VOCAB, chosen.shape)       # adding 1..9 guarantees a change
    mask = torch.rand(chosen.shape) < 0.5
    rejected = torch.where(mask, (chosen + noise) % VOCAB, chosen)
    return chosen, rejected

# ---- stage 1 of RLHF: fit the reward model on preferences. Pure SL. ----------
torch.manual_seed(0)
reward_model = BlindRM()
opt = torch.optim.Adam(reward_model.parameters(), lr=3e-3)
for step in range(300):
    prompts = torch.randint(0, VOCAB, (64,))
    chosen, rejected = make_preference_pair(prompts)
    loss = -F.logsigmoid(reward_model(chosen) - reward_model(rejected)).mean()
    opt.zero_grad(); loss.backward(); opt.step()

# ---- how good a judge is it? -------------------------------------------------
with torch.no_grad():
    prompts = torch.randint(0, VOCAB, (2000,))
    c, r = make_preference_pair(prompts)
    acc = (reward_model(c) > reward_model(r)).float().mean()
    # blind-spot probe: the right answer vs the right answer to the WRONG question
    wrong_q = (prompts + torch.randint(1, VOCAB, (2000,))) % VOCAB
    acc_blind = (reward_model(correct_continuation(prompts))
                 > reward_model(correct_continuation(wrong_q))).float().mean()
print(f"RM accuracy, correct vs corrupted:                   {acc:.2f}")
print(f"RM accuracy, correct vs right-answer-wrong-question: {acc_blind:.2f}  (chance = 0.50)")
""")

md(r"""
The probe says it all: the judge is near-perfect on the kind of comparison it was trained on, and **exactly at chance** on the one thing it cannot see — whether the response answers *the question that was asked*. Now hand this judge to GRPO and give an optimizer 400 iterations of patience to interrogate it. We track two numbers: the **proxy** reward (what the RM thinks) and the **true** reward (what we know).
""")

code(r"""
def run_grpo_vs_rm(steps=400, n_prompts=8, G=8, lr=1e-3, clip_eps=0.2, k_epochs=4, log_every=10):
    torch.manual_seed(0)
    model = copy.deepcopy(sft_model)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for step in range(steps + 1):
        with torch.no_grad():
            prompts = torch.randint(0, VOCAB, (n_prompts,)).repeat_interleave(G)
            responses, old_logps = generate(model, prompts)
            R = reward_model(responses)        # <- the ONLY change vs rung 5
            Rg = R.view(n_prompts, G)
            adv = (Rg - Rg.mean(dim=1, keepdim=True)) / (Rg.std(dim=1, keepdim=True) + 1e-4)
            adv = adv.view(-1, 1)
        for _ in range(k_epochs):
            new_logps = seq_logprobs(model, prompts, responses)
            ratio = torch.exp(new_logps - old_logps)
            loss = -torch.min(
                ratio * adv,
                torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv,
            ).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        if step % log_every == 0:
            with torch.no_grad():
                p = torch.arange(VOCAB)
                seqs, _ = generate(model, p, greedy=True)
                history.append((step, reward_model(seqs).mean().item(),
                                reward_fn(p, seqs).mean().item()))
    return model, history

hacked_model, hack_hist = run_grpo_vs_rm()

steps_, proxy, true = zip(*hack_hist)
fig, ax1 = plt.subplots(figsize=(8, 4))
ax1.plot(steps_, proxy, color="tab:red", label="proxy reward (RM score)")
ax1.set_xlabel("iteration"); ax1.set_ylabel("RM score", color="tab:red")
ax2 = ax1.twinx()
ax2.plot(steps_, true, color="tab:blue", label="TRUE reward")
ax2.axhline(1.0, color="tab:blue", ls="--", lw=1, alpha=0.5)
ax2.set_ylabel("true reward", color="tab:blue"); ax2.set_ylim(0, 1.05)
lines = ax1.get_lines() + ax2.get_lines()[:1]
ax1.legend(lines, [l.get_label() for l in lines], loc="lower right")
ax1.set_title("Goodhart's law, live (dashed: what rung 5 reached with the true reward)")
plt.show()

with torch.no_grad():
    p = torch.arange(VOCAB)
    seqs, _ = generate(hacked_model, p, greedy=True)
    print("greedy decodes of the 'hacked' model:")
    for d in range(VOCAB):
        print(f"  prompt {d} -> {seqs[d].tolist()}   true reward "
              f"{reward_fn(p[d:d+1], seqs[d:d+1]).item():.2f}")
""")

md(r"""
What you're looking at is **Goodhart's law** — *"when a measure becomes a target, it ceases to be a good measure"* — known in this field as **reward hacking**:

- The **proxy** climbs and climbs: as far as the judge can tell, the model keeps getting better.
- The **true** reward stalls below the 1.00 that the *same algorithm* reached against the true reward — and look at the decodes: several *different* prompts now receive the **same** answer, an RM-favorite counting run. The model learned to answer the question the judge can see — which is none.
- Nothing malfunctioned. GRPO did exactly its job: it found the highest-scoring behavior the judge admits. **The bug was the judge.**

At scale, this exact dynamic produces verbosity (RMs like length), sycophancy (RMs like agreement), and confident hallucination (RMs can't check facts). The standard defenses: bigger/better RMs, RM ensembles, fresh on-policy preference data — and, universally, the **KL leash to the reference model**: don't drift far from the SFT model in pursuit of proxy reward, because far-from-reference is exactly where the proxy is least trustworthy. That's the $\beta\,\mathrm{KL}(\pi_\theta \| \pi_{\text{ref}})$ term mentioned at rung 5 — and the same $\beta$ is about to reappear, one last time.
""")

# ----------------------------------------------------------------------------
md(r"""
## Rung 7 — DPO: skip the RL entirely

You have now run the classic two-stage RLHF pipeline yourself: **fit a reward model on preferences (SL), then run RL against it** — and you watched why the KL leash to the reference matters. Written as a single objective:

$$\max_\theta\; \mathbb{E}\left[ R(y) \right] - \beta\, \mathrm{KL}\!\left( \pi_\theta \,\|\, \pi_{\text{ref}} \right)$$

**DPO** (Direct Preference Optimization, 2023) notices that this objective has a *closed-form* optimal policy, which can be inverted: $R(y) = \beta \log \frac{\pi^*(y)}{\pi_\text{ref}(y)} + \text{const}$. Substituting that into the preference-fitting loss of stage 1 makes the explicit reward model — *and the entire RL loop* — cancel out:

$$\mathcal{L}_{\text{DPO}} = -\log \sigma \Big( \beta \big[ \underbrace{\log \tfrac{\pi_\theta(y_w)}{\pi_{\text{ref}}(y_w)}}_{\text{implicit reward of chosen}} - \underbrace{\log \tfrac{\pi_\theta(y_l)}{\pi_{\text{ref}}(y_l)}}_{\text{implicit reward of rejected}} \big] \Big)$$

Read it with SL eyes: **it's a logistic-regression loss on pairs of sequences.** No sampling during training. No reward function called. A fixed dataset. Gradients flow through the same teacher-forcing pass as SFT. The ladder comes full circle: *"raise the (reference-relative) log-prob of the preferred response, lower the rejected one, with a margin."* Contrastive SFT.
""")

code(r"""
def run_dpo(steps=400, batch=64, lr=1e-3, beta=0.5, log_every=10):
    torch.manual_seed(0)
    model = copy.deepcopy(sft_model)
    ref = copy.deepcopy(sft_model)                      # frozen reference model
    ref.requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for step in range(steps + 1):
        prompts = torch.randint(0, VOCAB, (batch,))
        chosen, rejected = make_preference_pair(prompts)   # the SAME pairs rung 6's RM
                                                           # was fit on — but consumed
                                                           # directly: no RM, no sampling,
                                                           # no reward calls. Pure SL!
        pi_c = seq_logprobs(model, prompts, chosen).sum(dim=1)
        pi_r = seq_logprobs(model, prompts, rejected).sum(dim=1)
        with torch.no_grad():
            ref_c = seq_logprobs(ref, prompts, chosen).sum(dim=1)
            ref_r = seq_logprobs(ref, prompts, rejected).sum(dim=1)
        # "do you prefer chosen over rejected MORE than the reference does?"
        margin = (pi_c - ref_c) - (pi_r - ref_r)
        loss = -F.logsigmoid(beta * margin).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % log_every == 0:
            history.append((step, evaluate(model)))
    return model, history

dpo_model, dpo_hist = run_dpo()
print(f"final reward: {dpo_hist[-1][1]:.2f}")
show(dpo_model)
""")

md(r"""
Why the **reference model**? Without it, the easiest way to widen the margin is to crush the rejected response's probability into oblivion — and the policy collapses onto a few degenerate outputs. Measuring both responses *relative to a frozen copy of yourself* anchors the optimization. It plays exactly the role the KL penalty plays in PPO/GRPO — that's not a coincidence, it's literally the same $\beta$ from the RLHF objective above.

The trade DPO makes: it is **offline** — it learns only from the pairs in the dataset, it never explores beyond them. PPO/GRPO discover and exploit *new* high-reward behavior the dataset never contained; DPO can't. (That's why frontier labs still run online RL, and why methods like *online DPO* try to split the difference.)

A sober footnote from rung 6: DPO's *implicit* reward has blind spots wherever its pairs lack coverage — exactly the disease our prompt-blind judge had. Its partial saving grace is being offline: it never goes *hunting* for those blind spots the way GRPO hunted down `BlindRM`'s. Less power, less danger — the trade-off in both directions.
""")

# ----------------------------------------------------------------------------
md(r"""
## The whole ladder on one plot
""")

code(r"""
plt.figure(figsize=(9, 5))
for name, hist in [("Best-of-N", bon_hist),
                   ("REINFORCE", reinforce_hist),
                   ("REINFORCE + baseline", reinforce_b_hist),
                   ("PPO", ppo_hist),
                   ("GRPO", grpo_hist),
                   ("DPO", dpo_hist)]:
    plt.plot(*zip(*hist), label=name, alpha=0.85)
plt.axhline(evaluate(sft_model), color="gray", ls="--", lw=1, label="SFT start")
plt.xlabel("iteration"); plt.ylabel("eval reward (greedy, all 10 prompts)")
plt.ylim(0, 1.05); plt.legend(loc="lower right"); plt.grid(alpha=0.3)
plt.title("From the same SFT checkpoint, six ways up")
plt.show()
""")

md(r"""
*(Honest caveats: the x-axes aren't equivalent units — Best-of-N's are plain SFT steps between generation rounds, PPO/GRPO take 4 gradient steps per iteration, and DPO consumes zero generated samples — and on a toy task with a clean reward, curves mostly show* shape*, not which method "wins". At real scale the trade-offs — critic memory, sample cost, offline vs online — dominate the choice.)*

### The summary table to keep

| | training data | calls a reward? | baseline / anchor | extra network | one-line soul |
|---|---|---|---|---|---|
| **SFT** | human labels | no | — | — | cross-entropy on answers |
| **Best-of-N** | own samples, best kept | yes (as a filter) | — | — | imitate your own best attempts |
| **REINFORCE** | own samples | yes | — | — | weighted SFT on your own outputs |
| **+ baseline** | own samples | yes | running mean | — | grade on a curve |
| **PPO** | own samples, **reused** | yes | learned critic | critic | small trusted steps on paid-for data |
| **GRPO** | own samples, in **groups** | yes | group mean/std | — | tournament among siblings |
| **RM + RL** ("RLHF") | preferences → then own samples | learned $r_\phi$ | per RL alg. | reward model | optimize a learned judge — gently |
| **DPO** | fixed preference pairs | **no** | frozen reference | ref model (frozen) | logistic regression on pairs |

### What real LLM post-training adds (the gap between this toy and the real thing)

- **A KL leash everywhere.** PPO-RLHF and GRPO add a per-token KL penalty toward the SFT reference; DPO bakes it in. The reason is always the same: the reward is *imperfect*, and an unleashed optimizer will find its blind spots — you watched it happen, live, in rung 6 (at scale it looks like verbose sycophancy that reward models adore).
- **Where rewards come from.** RLHF: a learned reward model — rung 6 scaled up, fit on millions of human comparisons. RLVR: a verifier — unit tests, math checkers — our `reward_fn`'s regime, where GRPO/R1-style training shines.
- **Token-level credit.** We scored whole sequences; real systems assign per-token advantages (GAE in PPO) and care a lot about loss normalization details (sum vs mean over tokens — surprisingly consequential).
- **Scale plumbing.** Generation engines (vLLM) feeding trainers, the critic's memory bill, batching off-policy staleness. Libraries: HF **TRL** (`SFTTrainer`, `PPOTrainer`, `GRPOTrainer`, `DPOTrainer`) — you'll now recognize every knob in their configs.
""")

# ----------------------------------------------------------------------------
md(r"""
---
# Phase 2 — out of the LLM bubble: the broader RL territory

Here's a secret about everything above: **LLM post-training is an unusually *easy corner* of RL.** The dictionary:

| LLM post-training | classic RL |
|---|---|
| prompt | initial **state** $s_0$ |
| the LLM | the **policy** $\pi_\theta(a \mid s)$ |
| one token | one **action** |
| the context so far | the **state** |
| a full response | an **episode** / trajectory |
| score at the end | **terminal reward** |
| `generate()` | **rollout** |

Now what the LLM setting let us quietly ignore:

1. **No environment dynamics.** The "next state" was just *your own tokens appended* — deterministic, known. In general the *world* responds: a robot's motor command meets friction; the next state is uncertain and not under your control.
2. **No intermediate rewards, no time preference.** We got one score at the end. In general rewards arrive *during* the episode, and a reward now beats a reward later — enter the **discount factor $\gamma$** and the **return** $G_t = \sum_k \gamma^k r_{t+k}$.
3. **Credit assignment gets serious.** Which of the 100 moves caused the win 50 steps later? (LLM RL has this per-token too, but a sequence-level score broadcast to all tokens turned out to be a workable dodge.)
4. **Exploration gets serious.** Our SFT model already started near the answer. A robot learning from scratch must systematically *seek* states it has never rewarded in — randomness in the policy stops being a detail and becomes the bottleneck.

To make this concrete: a 5×5 gridworld — start top-left, reach the goal bottom-right, reward only upon arrival. And the punchline: we'll train it with **the very same REINFORCE** from rung 1.
""")

code(r"""
import random
random.seed(0); torch.manual_seed(0)

N = 5                                            # 5x5 grid; state = cell index 0..24
GOAL = N * N - 1                                 # bottom-right corner
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]       # up, down, left, right
MAX_STEPS = 60

def env_step(state, action):
    '''THE NEW INGREDIENT: an environment. The agent proposes, the world disposes.'''
    r, c = divmod(state, N)
    dr, dc = MOVES[action]
    r, c = min(max(r + dr, 0), N - 1), min(max(c + dc, 0), N - 1)   # walls
    s2 = r * N + c
    done = s2 == GOAL
    return s2, (1.0 if done else 0.0), done      # reward ONLY at the goal

def rollout(policy):
    '''One episode — the gridworld twin of generate().'''
    s, logps, rewards = 0, [], []
    for _ in range(MAX_STEPS):
        x = F.one_hot(torch.tensor(s), N * N).float()
        dist = torch.distributions.Categorical(logits=policy(x))
        a = dist.sample()
        logps.append(dist.log_prob(a))
        s, r, done = env_step(s, a.item())
        rewards.append(r)
        if done:
            break
    return torch.stack(logps), rewards

torch.manual_seed(0)
policy = nn.Sequential(nn.Linear(N * N, 64), nn.Tanh(), nn.Linear(64, 4))
opt = torch.optim.Adam(policy.parameters(), lr=3e-3)
gamma, ep_lengths = 0.95, []

for update in range(150):
    batch_logps, batch_returns = [], []
    for _ in range(16):                          # a batch of 16 episodes
        logps, rewards = rollout(policy)
        # NEW vs the LLM case: per-timestep DISCOUNTED returns
        G, returns = 0.0, []
        for r in reversed(rewards):
            G = r + gamma * G
            returns.append(G)
        batch_logps.append(logps)
        batch_returns.append(torch.tensor(list(reversed(returns))))
        ep_lengths.append(len(rewards))
    logps = torch.cat(batch_logps)
    returns = torch.cat(batch_returns)
    adv = (returns - returns.mean()) / (returns.std() + 1e-6)   # the familiar curve-grading
    loss = -(adv * logps).mean()                                # the familiar loss!
    opt.zero_grad(); loss.backward(); opt.step()

plt.figure(figsize=(8, 3.5))
plt.plot(torch.tensor(ep_lengths, dtype=torch.float).view(-1, 16).mean(dim=1))
plt.xlabel("update"); plt.ylabel("avg steps to goal"); plt.grid(alpha=0.3)
plt.title(f"REINFORCE in a gridworld (optimum = 8 steps)")
plt.show()
print(f"final average episode length: {sum(ep_lengths[-160:]) / 160:.1f}  (optimal: 8)")
""")

md(r"""
Same loss line, new world. The genuinely new pieces were: an `env_step` the agent doesn't control, rewards arriving *mid-episode*, and discounted per-timestep returns $G_t$ instead of one sequence score.

## The other half of RL: value-based methods

Everything so far was **policy-based**: parameterize *what to do* and push its probabilities around. The other grand family flips it — **learn what things are worth, then act greedily on that**. Define the action-value

$$Q(s, a) = \text{expected return if I do } a \text{ in } s \text{ and act well afterwards}$$

If you knew $Q$, the policy is trivial: $\arg\max_a Q(s, a)$ — no gradient on a policy, no policy network at all. And $Q$ can be learned from a self-consistency condition (the **Bellman equation**) instead of waiting for episodes to finish:

$$Q(s, a) \leftarrow Q(s, a) + \alpha \big[\underbrace{r + \gamma \max_{a'} Q(s', a')}_{\text{one-step-ahead estimate ("target")}} - \;Q(s, a)\big]$$

For your SL brain: it's regression of $Q(s,a)$ onto a target — except the target is built from *your own current estimate one step later*. That self-referential move is called **bootstrapping**, and it's the deepest new idea in this whole notebook (it's also why these methods can be unstable: you're chasing your own predictions).

And here is the property that should genuinely surprise you: Q-learning is **off-policy** — the data doesn't have to come from the policy being learned. To make the point as starkly as possible, below we **behave completely at random** for 2000 episodes... and still recover the *optimal* policy. (Try that with REINFORCE — its math demands samples from the current policy.) In practice one behaves ε-greedily instead of fully randomly so that data concentrates where it matters, but pure randomness makes the off-policy miracle unmistakable. This is also the property that lets DQN-style methods learn from *replay buffers* of old experience.
""")

code(r"""
random.seed(0)
Q = torch.zeros(N * N, 4)                 # a TABLE, not a network — no gradients anywhere
alpha, gamma = 0.5, 0.95

for episode in range(2000):
    s = 0
    for _ in range(100):
        a = random.randrange(4)           # behave COMPLETELY at random (off-policy!)
        s2, r, done = env_step(s, a)
        target = r + (0.0 if done else gamma * Q[s2].max().item())   # bootstrap!
        Q[s, a] += alpha * (target - Q[s, a])                        # nudge toward target
        s = s2
        if done:
            break

# visualize the learned policy: best action per cell
arrows = ["↑", "↓", "←", "→"]
for r in range(N):
    print("  " + "  ".join("G" if r * N + c == GOAL else arrows[int(Q[r * N + c].argmax())]
                           for c in range(N)))

s, steps = 0, 0
while s != GOAL and steps < 50:
    s, _, _ = env_step(s, int(Q[s].argmax()))
    steps += 1
print(f"\ngreedy path reaches the goal in {steps} steps (optimal: 8)")
""")

# ----------------------------------------------------------------------------
md(r"""
## The map of the territory — and where to go next

You now hold both ends of the field. A family tree, with everything you've implemented in **bold**:

```text
                          RL
            ┌──────────────┴──────────────┐
      policy-based                   value-based
            │                              │
      **REINFORCE**                 **Q-learning** (tabular)
            │                              │
      + baselines ──┐               DQN (Q-table → deep net; Atari 2013)
            │       │                      │
            │   actor-critic ←─ critic is a learned value function
            │       │ (A2C/A3C)
        **PPO** ────┘ (+ also: TRPO, SAC, DDPG for continuous control)
            │
        **GRPO** (critic removed; the LLM-era specialization)

   ...and two members that sit outside the tree:
      **Best-of-N / rejection sampling** — the no-math fringe: filter your own
        samples, imitate the keepers (SFT in a loop);
      **DPO** — answers an RL question (align with preferences) using a purely
        supervised loss.
```

The coordinates that locate any RL algorithm you'll ever meet:

- **Policy-based vs value-based vs actor-critic** — do you learn *what to do*, *what things are worth*, or both?
- **On-policy vs off-policy** — must the training data come from the current policy (REINFORCE, PPO-ish) or can it be stale/foreign (Q-learning, DQN)? This is *the* axis for data economics.
- **Monte-Carlo vs bootstrapping** — wait for the true return (REINFORCE) or chase your own one-step estimate (Q-learning)?
- **Model-free vs model-based** — all of the above never *predict the world*; model-based methods (MuZero, world models) also learn the dynamics and plan inside them.

**Suggested experiments on this notebook** (each teaches a real lesson):

1. RL **from scratch**: replace `copy.deepcopy(sft_model)` with `TinyLM()` in any RL rung — watch how much exploration suffers without an SFT prior.
2. **Leash the hack**: in `run_grpo_vs_rm`, add a KL penalty toward the SFT model to the loss — `+ 0.05 * (new_logps - seq_logprobs(sft_model, prompts, responses).detach()).sum(1).mean()` — and see how much of rung 6's hacking it prevents. Then crank the coefficient until learning stops entirely: you've met the *alignment tax*.
3. **Sparse rewards**: make `reward_fn` return 1.0 only for *perfect* sequences, else 0. REINFORCE will struggle; GRPO's groups handle it noticeably better — exactly the R1 story.
4. In GRPO, set `G=2` vs `G=32` — feel the variance/cost trade-off of group baselines.
5. Shrink DPO's `beta` and watch the policy drift further from the reference.

**Reading, in order:** Sutton & Barto *Reinforcement Learning: An Introduction* (free online; ch. 1–6 and 13 cover everything here) → OpenAI *Spinning Up in Deep RL* → the papers, which you can now read fluently: REINFORCE (Williams '92), PPO ('17), InstructGPT ('22), DPO ('23), DeepSeekMath/GRPO ('24), DeepSeek-R1 ('25).
""")

nb = new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3"},
})
nbformat.write(nb, "from_sl_to_rl.ipynb")
print(f"wrote from_sl_to_rl.ipynb with {len(cells)} cells")
