# Transformer & LLM Development from Scratch

A complete, educational implementation of modern Large Language Model (LLM) architectures, parameter scaling analysis, and fine-tuning pipelines from first principles. Built to clarify the mathematics behind attention mechanisms, rotary embeddings (RoPE), normalization (RMSNorm), activations (SwiGLU), and parameter-efficient tuning (QLoRA).

---

## 🚀 Features & Architecture

### 1. Encoder-Decoder Transformer (EN ➔ FR Translation)
*   **Core Logic**: Full encoder-decoder transformer implemented from scratch in PyTorch. Includes Multi-Head Attention, Scaled Dot-Product Attention, Positional Encoding, and Feed-Forward networks.
*   **GPU Optimized**: Custom training pipeline with learning rate warmup and cosine decay running on CUDA (RTX 4050 GPU), achieving perfect translation metrics in early epochs.
*   **Visualizations**: Visualizes attention weight matrices across layers, heads, and positional encoding vectors.

### 2. Decoder-Only GPT & Llama Architectures
*   **GPT-Style (Standard)**: Pre-layer normalization, casual masking, and standard GELU activations.
*   **Llama-Style (Modern)**: Pre-activation RMSNorm, SwiGLU (Swish-Gated Linear Unit) feed-forward blocks, and Rotary Position Embeddings (RoPE) for relative positional awareness.

### 3. LoRA (Low-Rank Adaptation) from Scratch
*   A mathematical recreation of the LoRA adapter paper (`lora_model.py`) demonstrating how weight updates ($\Delta W = B \times A$) project high-dimensional inputs down to low-rank spaces.
*   Includes parameter efficiency estimators and inference weight-merging math to eliminate runtime latency.

### 4. QLoRA Fine-Tuning Pipeline
*   **Quantization**: Configures 4-bit Normal Float (NF4) double quantization with bfloat16 computation scaling.
*   **Memory Efficiency**: Utilizes gradient checkpointing and Paged AdamW optimizers, squeezing 3.8B parameters fine-tuning into just **3.27 GB VRAM** (compatible with 6 GB GPUs).
*   **Persona Tuning**: Automatically tokenizes and trains on Custom ChatML formats, creating **Mimir** — a specialized coding helper.

### 5. 6B Parameter Scaling Profile
*   Instantiates models up to 70B parameters on PyTorch `meta` devices (zero memory footprint) to trace exact tensor layouts.
*   Provides analytical profiles calculating parameter splits, VRAM storage requirements for FP32/BF16/INT4, and hardware budget planning.

---

## 📁 Repository Structure

```
├── src/
│   ├── gpt_model.py       # Decoder-only architectures (GPT-2, Llama, RoPE, SwiGLU)
│   ├── transformer.py     # Base Encoder-Decoder module
│   ├── attention.py       # Custom Multi-Head Attention implementation
│   ├── layers.py          # LayerNorm, RMSNorm, and helper layers
│   ├── train.py           # EN->FR training loop
│   └── inference.py       # EN->FR inference interpreter
│
├── finetune/
│   ├── lora_model.py      # Mathematical LoRA layers implemented from scratch
│   ├── dataset_prep.py    # ChatML formatting and dataset loaders
│   ├── qlora_train.py     # QLoRA fine-tuning scripts
│   └── inference_ft.py    # Base vs. Mimir side-by-side evaluation & CLI chat REPL
│
├── scale_6b.py            # Traces, budgets, and benchmarks models (Up to 70B)
├── run_training.py        # Top-level GPU training coordinator
├── my_dataset.json        # 20 high-quality Python assistant custom QA samples
└── gpu_env.bat            # Windows environment activator
```

---

## ⚡ Quick Start

### 1. Set Up Environment
Configure the Python 3.12 + CUDA 12.4 virtual environment:
```powershell
# Activates venv automatically
.\gpu_env.bat
```

### 2. Train the EN->FR Translator
Train the small from-scratch translator on your local GPU:
```powershell
python run_training.py --epochs 1000 --lr 5e-4 --dropout 0.0
```

### 3. Profile 6B Scaling & GPU Benchmarks
Analyze parameter splits and VRAM profiles:
```powershell
python scale_6b.py
```

### 4. Fine-Tune Phi-3.5-mini into Mimir
Train the 3.8B model using QLoRA adapters:
```powershell
python finetune/qlora_train.py --dataset my_dataset.json --epochs 3
```

### 5. Chat with Mimir (Interactive REPL)
Compare base vs. fine-tuned outputs or chat directly:
```powershell
python finetune/inference_ft.py --adapter_path ./phi35_finetuned/final_adapter --interactive
```
