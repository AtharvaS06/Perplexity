# Perplexity Explorer

Interactive client-side **Language Model Perplexity & Token Probability Explorer** running `Xenova/distilgpt2` (ONNX CausalLM) directly in the browser via [`@huggingface/transformers@3`](https://cdn.jsdelivr.net/npm/@huggingface/transformers@3).

**Live Demo:** https://perplexity0671-five.vercel.app

## Problem Statement

Perplexity is a core evaluation metric for autoregressive language models, yet students often learn only the closed-form formula $\text{PPL} = \exp\left(-\frac{1}{N}\sum \log P(t_i \mid t_{<i})\right)$ without inspecting real per-token softmax probabilities from an actual transformer model.

## Architecture & Key Features

- **Zero-Backend Browser Inference**: Loads `AutoTokenizer` and `AutoModelForCausalLM` (`Xenova/distilgpt2`) directly in browser memory, passing explicit `attention_mask` and `position_ids` tensors to the ONNX CausalLM graph.
- **Section 1 — Sentence Input & Model Loader**: Real-time model download progress indicator and interactive prompt evaluation.
- **Section 2 — Per-Token Probability Breakdown**: Visualizes each token's softmax probability, negative log-likelihood, and step-by-step geometric mean perplexity calculation.
- **Section 3 — Next-Token Predictions**: Displays top candidate next-token probabilities predicted by the CausalLM logits.
- **Section 4 — Manual Sandbox**: Hands-on manual token probability editor to build intuition for how high-confidence vs. surprising tokens affect perplexity.
- **UI Design**: Single-file HTML5/CSS3/ES-Module application styled with a custom Liquid Glass & Sunset Orange design system and ambient particle background.

## Tech Stack

- HTML5, CSS3 (Custom Glassmorphism Design Tokens)
- Vanilla JavaScript (ES Modules)
- `@huggingface/transformers@3` (`AutoTokenizer`, `AutoModelForCausalLM`, `Tensor`)
- ONNX CausalLM (`Xenova/distilgpt2`)

## Run Locally

Serve the directory over any local static HTTP server (ES modules require HTTP rather than `file://`):

```bash
python3 -m http.server 8000
```

Then open `http://localhost:8000`.
