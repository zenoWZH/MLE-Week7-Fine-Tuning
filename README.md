# Week 7: Fine-tuning with LoRA/QLoRA

**Machine Learning Engineer in Generative AI Era - Professional Homework Repository**

Fine-tune LLMs for domain-specific research tasks using parameter-efficient methods.

---

## Overview

### What You'll Build

Fine-tune a language model for your research agent:
- **Synthetic Dataset Generation** with GPT-4
- **LoRA/QLoRA Training** for efficient fine-tuning
- **Domain Adaptation** for research tasks
- **Evaluation Framework** to measure improvements
- **Model Deployment** for inference

### Why This Matters

Fine-tuning adapts pre-trained models to your specific domain, improving performance on specialized tasks without the cost of training from scratch.

---

## Learning Objectives

1. **✓ Generate Synthetic Training Data**
2. **✓ Implement LoRA Fine-tuning**
3. **✓ Train with QLoRA (Quantized)**
4. **✓ Evaluate Model Performance**
5. **✓ Deploy Fine-tuned Model**

---

## Installation

```bash
cd Week7_Homework
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add your HuggingFace token to .env
```

---

## Repository Structure

```
Week7_Homework/
├── notebooks/              # 8 modular notebooks
├── src/                    # Fine-tuning modules
├── outputs/                # Deliverables & checkpoints
└── data/                   # Training datasets
```

---

## Grading Rubric

**Total Points: 100**

| Component | Points | Criteria |
|-----------|--------|----------|
| Dataset Generation | 20 | 500+ quality examples |
| LoRA Implementation | 25 | Successful training |
| Evaluation | 20 | Before/after comparison |
| Domain Performance | 20 | Improved on research tasks |
| Documentation | 10 | Complete deliverables |
| Code Quality | 5 | Clean, reproducible |

---

**Version:** 1.0.0  
**Maintained by:** Course Staff

## 🛠️ Setup Instructions

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended) or CPU
- 8GB+ RAM (16GB+ recommended)

### Installation

1. **Clone or download the class7 directory**

2. **Install dependencies:**
```bash
pip install torch transformers datasets peft gradio trl openai python-dotenv numpy
```

3. **Optional: Set up OpenAI API** (for enhanced evaluation)
```bash
# Create .env file
echo "OPENAI_API_KEY=your_api_key_here" > .env
```

### Quick Start

**Option 1: Full Interactive Experience**
```bash
python class7_1.py
```

**Option 2: Step-by-Step Learning**
```bash
jupyter notebook class7_code.ipynb
```

## 🎓 Learning Path

### 1. **Start with Concepts** (`class7_code.ipynb`)
- Understanding preference data
- PPO vs DPO vs GRPO theory
- Mathematical foundations
- Practical trade-offs

### 2. **Hands-on Implementation** (`class7_1.py`)
- Load and prepare datasets
- Train models with each method
- Compare results
- Generate reports

### 3. **Advanced Exploration**
- Custom preference datasets
- Model evaluation
- Production considerations

## 📚 What You'll Learn

### Core Concepts

| Method | Description | Key Advantage | Best Use Case |
|--------|-------------|---------------|---------------|
| **PPO** | Classic RLHF with reward model | Proven, fine control | Safety-critical applications |
| **DPO** | Direct preference optimization | Simple, stable | General alignment tasks |
| **GRPO** | Group-based relative optimization | Sample efficient, flexible | Research and complex reasoning |

### Practical Skills

- ✅ **Preference Data Collection**: Build annotation interfaces
- ✅ **Model Training**: Implement all three alignment methods
- ✅ **Evaluation**: Compare method performance across tasks
- ✅ **Production**: Scale from demos to real applications

### Mathematical Understanding

- **PPO Loss**: `L_PPO = min(r_t(θ)A_t, clip(r_t(θ), 1-ε, 1+ε)A_t)`
- **DPO Loss**: `L_DPO = -log(σ(β * preference_diff))`
- **GRPO Loss**: Relative advantage with group comparisons

## 🔧 Usage Examples

### Basic Usage

```python
from class7_1 import AlignmentComparisonManager

# Initialize the manager
manager = AlignmentComparisonManager()

# Load preference datasets
datasets_info = manager.load_preference_datasets()

# Setup models for training
model_info = manager.setup_models()

# Run all alignment methods
results = manager.demonstrate_alignment_methods(model_info, datasets)

# Generate comparison report
report = manager.generate_report(results, evaluation_results)
```

### Interactive Annotation

```python
# Create preference annotation interface
annotation_demo = manager.create_annotation_platform()
annotation_demo.launch()  # Opens in browser
```

### Method Comparison

```python
# Create comparison interface
comparison_demo = manager.create_comparison_demo()
comparison_demo.launch()  # Compare all methods side-by-side
```

## 📊 Expected Outputs

After running the complete workflow, you'll have:

- **`alignment_comparison_report.json`** - Comprehensive analysis and recommendations
- **`evaluation_results.json`** - Detailed performance metrics
- **`collected_annotations.json`** - Your custom preference data
- **`final_summary.json`** - Learning outcomes and artifacts
- **Trained models** - DPO and GRPO models saved locally

## 🎯 Key Learning Outcomes

### Conceptual Understanding
- Deep knowledge of modern alignment techniques
- Understanding of preference-based training
- Trade-offs between different approaches

### Practical Skills
- Implement PPO, DPO, and GRPO from scratch
- Build preference annotation systems
- Evaluate and compare alignment methods
- Scale from demos to production

### Industry Relevance
- Current best practices in LLM alignment
- Methods used by leading AI companies
- Future directions in alignment research

## 🔍 Method Comparison Summary

| Aspect | PPO | DPO | GRPO |
|--------|-----|-----|------|
| **Complexity** | High | Medium | Medium-High |
| **Training Time** | Long | Medium | Medium-Long |
| **Memory Usage** | Very High | Medium | High |
| **Stability** | Moderate | High | High |
| **Flexibility** | Low | Moderate | High |
| **Data Requirements** | Preferences → Reward → RL | Direct preferences | Multiple feedback types |

## 🏆 Best Practices & Recommendations

### For Beginners
- Start with DPO - best balance of simplicity and performance
- Use the Jupyter notebook for step-by-step learning
- Focus on understanding the mathematical foundations

### For Production
- DPO for most applications
- PPO for safety-critical systems
- GRPO for cutting-edge research

### For Research
- GRPO offers the most flexibility
- Combine methods for multi-objective optimization
- Experiment with custom preference formats

## 🚨 Important Notes

- **Educational Focus**: Implementations are simplified for learning
- **Real Training**: Models are actually trained (limited epochs for demo)
- **Memory Requirements**: Reduce batch sizes if running into memory issues
- **GPU Recommended**: Training is much faster with CUDA support

## 🔧 Troubleshooting

### Common Issues

**Memory Errors**
```python
# Reduce model size
USE_SMALL_MODELS = True  # Use DistilGPT-2 instead of larger models
```

**Training Failures**
```python
# Check dataset preparation
prepared_datasets = manager._prepare_datasets_for_training(datasets, tokenizer)
```

**Gradio Issues**
```python
# Install Gradio
pip install gradio
# Launch with specific port
demo.launch(server_port=7860)
```

## 📖 Additional Resources

### Academic Papers
- **PPO**: "Proximal Policy Optimization Algorithms" (Schulman et al.)
- **DPO**: "Direct Preference Optimization" (Rafailov et al.)
- **GRPO**: Latest research on group-based optimization

### Industry Applications
- ChatGPT (PPO-based RLHF)
- Claude (Constitutional AI + DPO-like methods)
- Modern alignment pipelines

## 🤝 Contributing

This is an educational resource! Feel free to:
- Extend with new alignment methods
- Add more evaluation metrics
- Improve the annotation interfaces
- Create additional examples

## 📧 Support

For questions about the implementation or concepts:
1. Check the detailed comments in `class7_1.py`
2. Review the step-by-step notebook `class7_code.ipynb`
3. Consult the presentation slides
4. Experiment with the interactive demos

---

**Happy Learning! 🎓**

*Master the art of language model alignment with hands-on experience in PPO, DPO, and GRPO!* 