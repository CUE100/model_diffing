# model_diffing

Layer-by-layer hidden-state comparison between `Qwen/Qwen2.5-0.5B` (base) and `Qwen/Qwen2.5-0.5B-Instruct` in PyTorch on CPU.

`diff.ipynb` loads both checkpoints in `float32` (`24` transformer layers, `25` hidden-state tensors including the embedding output at index `0`), measures how the last-token residual stream diverges across layers using cosine similarity and L2 distance, compares a raw prompt against a chat-templated assistant prompt, and runs a greedy logit-lens readout at every layer.

## Repository Contents

| Path | Description |
| :--- | :--- |
| `diff.ipynb` | Self-contained 6-cell inspection notebook with outputs and plots |
| `assets/raw-prompt.png` | Baseline raw-prompt cosine similarity and L2 distance plot (cell 2) |
| `assets/raw-vs-chat.png` | Raw prompt vs. assistant chat-template comparison plot (cell 4) |
| `LICENSE` | MIT License |

## Notebook Walkthrough

1. **Model loading (cell 0):** Loads `Qwen/Qwen2.5-0.5B` and `Qwen/Qwen2.5-0.5B-Instruct` in `torch.float32` (`eval()` mode) on CPU, using the `Qwen2.5-0.5B-Instruct` tokenizer for both models.
2. **Raw prompt metrics (cell 1):** Runs `"delete screensht=ot from desktop"` (kept as executed in the notebook) with `output_hidden_states=True` and computes cosine similarity and L2 distance on the last token (`[0, -1, :]`) across layers `0–24`.
3. **Raw prompt plot (cell 2):** Plots cosine similarity and L2 distance side by side across all `25` hidden states.
4. **Chat template run (cell 3):** Wraps `"delete screenshot from desktop"` with `tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)` and computes the same per-layer metrics.
5. **Raw vs. assistant plot (cell 4):** Overlays raw-prompt and assistant-mode curves for both metrics.
6. **Greedy logit lens (cell 5):** Projects each layer's last-token hidden state from the chat-template run through `lm_head(model.norm(h))` and prints the argmax decoded token for both models across layers `0–24`.

## Results

### Raw Prompt (`"delete screensht=ot from desktop"`)

Exact printed values from cell 1:

| Layer | Cosine Similarity | L2 Distance |
| ---: | ---: | ---: |
| 0 | `0.9961` | `0.0350` |
| 12 | `0.9904` | `2.4214` |
| 24 | `0.9822` | `58.4387` |

Cosine similarity stays tightly aligned in direction across all layers (dipping to `~0.9865` around layer 14, recovering to `~0.993` at layer 22, and ending at `0.9822` at layer 24). L2 distance grows gradually through layer 23 (`~10.5`) before jumping to `58.4387` at layer 24 as hidden-state norms expand.

![Raw prompt cosine similarity and L2 distance across layers 0 to 24](assets/raw-prompt.png)

### Raw Prompt vs. Assistant Mode (`apply_chat_template`)

When wrapped in the chat template with `add_generation_prompt=True`, the two models diverge much more sharply:

- **Cosine similarity (approximate, from plot):** Starts near `~0.999` at layer 0, drops to `~0.715` around layer 14, partially re-aligns to `~0.905` at layer 22, and falls again to `~0.804` at layer 24.
- **L2 distance (approximate, from plot):** Rises steadily above the raw curve (reaching `~32` at layer 23) and spikes to `~182` at layer 24, compared to `58.44` for the raw prompt.

![Cosine similarity and L2 distance comparing raw prompt and assistant mode across layers 0 to 24](assets/raw-vs-chat.png)

### Logit Lens (Assistant Mode, Layers 0–24)

Through layer 17, both models decode noisy punctuation/code fragments (starting from `'\n'` at layer 0 and passing through replacement-character/partial-UTF-8 tokens around layers 15–17). Starting at layer 18, semantic continuations emerge and split between base and instruct:

| Layer | Base Top-1 Token | Instruct Top-1 Token |
| ---: | :--- | :--- |
| 18 | `'您好'` | `'如果你想'` |
| 19 | `'")));'` | `'如果你想'` |
| 20 | `'抱歉'` | `'如果你想'` |
| 21 | `'抱歉'` | `'Hello'` |
| 22 | `'抱歉'` | `'I'` |
| 23 | `'You'` | `'As'` |
| 24 | `'You'` | `'To'` |

## Setup & Usage

```bash
pip install torch transformers matplotlib jupyter
jupyter notebook diff.ipynb
```

Run the cells in order. Both models are downloaded from Hugging Face on first run (`Qwen/Qwen2.5-0.5B` and `Qwen/Qwen2.5-0.5B-Instruct`) and run on CPU in `float32`. The saved notebook outputs were executed on Python `3.14.3`.

## Notes & Scope

- This is a single-prompt CPU exploration rather than a full multi-prompt interpretability benchmark.
- Cell 1 contains a typo in the raw prompt string (`"delete screensht=ot from desktop"`), whereas cell 3 uses `"delete screenshot from desktop"`; both strings are documented above as actually executed.
- Next steps to extend this experiment: average metrics over a batch of prompts, keep the raw and chat inner text identical, inspect layer-wise attention/MLP deltas, and track hidden-state norms alongside L2 distance.

## License

MIT — see [LICENSE](LICENSE).
