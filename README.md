# From Supervised Learning to RL: an intuition ladder

A single self-contained notebook — **`from_sl_to_rl.ipynb`** — that builds RL intuition
starting from a solid supervised-learning foundation, changing one idea at a time:

**SFT → Best-of-N (rejection sampling) → REINFORCE → REINFORCE+baseline → PPO → GRPO →
reward-model training (+ a live reward-hacking demo) → DPO**, all implemented on the
same tiny toy "LLM" (a ~20k-parameter counting model), then a **Phase 2** that steps out
of the LLM bubble into classic RL (gridworld REINFORCE + tabular Q-learning).

Everything runs on CPU in about a minute.

## Run it

```bash
uv sync
uv run jupyter lab from_sl_to_rl.ipynb
```

Or upload the notebook to [Colab](https://colab.research.google.com) — it only needs
`torch` and `matplotlib`.

## Files

- `from_sl_to_rl.ipynb` — the notebook (with pre-executed outputs)
- `build_notebook.py` — generates the notebook from source
- `run_notebook.py` — executes the notebook in-place (used for verification)
