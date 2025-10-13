# The Optimization of Large Language Models for Execution on Edge AI Platforms

### 🧠 Project Overview
This repository contains research materials, scripts, and reports from the **Tufts–National Cheng Kung University Summer Research Exchange (2025)** project titled:

> “The Optimization of Large Language Models (LLMs) for Execution on Edge AI Platforms.”

The project investigates **quantization**, **low-rank adaptation (LoRA)**, and **parameter-efficient fine-tuning (PEFT)** methods to compress large transformer-based models for deployment on **edge devices** with limited compute and memory resources.

---

### 🚀 Objectives
- Reduce model size and memory footprint while maintaining accuracy.  
- Evaluate **Post-Training Quantization (PTQ)**, **LoRA**, and **BitsAndBytes (BNB)** approaches.  
- Benchmark model performance on **MMLU** and **ARC Challenge**.  
- Design an optimized workflow for quantized inference.  
- Prepare for **hardware deployment** using FPGA through MemSysExplorer.

---
---

### ⚙️ Environment Setup
```bash
# Clone this repository
git clone https://github.com/<your-username>/edge-llm-optimization.git
cd edge-llm-optimization

# Create a new environment
conda create -n edge_llm python=3.10
conda activate edge_llm

# Install dependencies
pip install torch transformers bitsandbytes accelerate peft
```

---

### 🧪 Experiments and Evaluation

1. **Fine-tuning**
   - Implemented using **BNB + LoRA (4-bit)** for efficient gradient updates.
   - Evaluated using `lm-eval-harness` from [EleutherAI](https://github.com/EleutherAI/lm-evaluation-harness).

2. **Quantization**
   - Formats tested: `signed`, `unsigned`, `AdaptiveFloat (Afloat)`
   - Workflow: PTQ → LoRA Integration → Evaluation
   - Benchmarks: `MMLU`, `ARC`
   - quantization using using [MemSysExplorer](https://github.com/TuftsECS/MemSysExplorer).
     
3. **Hardware Simulation**
   - Fault injection and bitstream testing using [MemSysExplorer](https://github.com/TuftsECS/MemSysExplorer).
   - Future steps include FPGA deployment and memory optimization.

---

### 📊 Key Findings
- **Afloat quantization** achieves the best accuracy-efficiency balance across reasoning and comprehension benchmarks.  
- **ARC tasks** benefit from higher integer bit allocation, while **MMLU** favors balanced int/frac ratios.  
- The optimized inference workflow reduces memory usage and runtime overhead.  
- Demonstrates the potential of **hardware-aware quantization** for on-device AI inference.

---

### 🧠 Future Work
- FPGA deployment with hardware-friendly precision (INT8/INT4).  
- Verilog-based quantized model translation.  
- Further exploration of **mixed precision** and **fault tolerance** via memory-level fault injection.

---

### 🧾 Citation and References
If you use this repository or methodology in your work, please cite:

> Chih-Shan Yen. *The Optimization of Large Language Models for Execution on Edge AI Platforms.*  
> Tufts–National Cheng Kung University Exchange Program, August 2025.

Referenced tools:
- **[EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)** – Framework for few-shot evaluation of LLMs.  
- **[TuftsECS/MemSysExplorer](https://github.com/TuftsECS/MemSysExplorer)** – Memory system exploration tool for fault injection and quantized inference simulation.

---

### 👩‍🔬 Acknowledgments
Special thanks to **Prof. Marco Donato (Tufts University)** for supervision and guidance, and the **Tufts–NCKU Exchange Program** for research support.

---

### 📄 License
This repository is released under the **MIT License**.  
See the `LICENSE` file for more information.
