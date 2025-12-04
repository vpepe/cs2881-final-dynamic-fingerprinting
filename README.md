# LLM Question Evolution and Response Classification

This repository contains code for evolving questions to maximize disagreement between language models using GEPA (Genetic Evolution of Prompts via Adaptors), and for classifying LLM responses based on various characteristics.

## Repository Structure

```
.
├── evolve_questions.py          # Main question evolution script (GEPA-based)
├── classify_responses.py        # Response classification script
│
├── models/                      # Trained classifier models
│   ├── classifier_debate.pth
│   ├── classifier_personal.pth
│   ├── classifier_quirky.pth
│   └── classifier_metrics_*.json
│
├── data/                        # All data files
│   ├── questions/              # Question datasets
│   │   ├── gepa_questions.json
│   │   ├── gepa_debate_questions.json
│   │   ├── gepa_personal_questions.json
│   │   ├── gepa_quirky_questions.json
│   │   ├── baseline_questions.json
│   │   └── tulu_questions.json
│   ├── responses/              # LLM response datasets
│   │   ├── train_responses_gepa.json
│   │   └── train_responses_tulu.json
│   ├── baselines/              # Baseline metrics
│   │   └── baseline_cosine_similarity.json
│   ├── premise_acceptance_all_files.json
│   └── questions_fantastical_classified.json
│
├── evolution_outputs/           # GEPA evolution run outputs
│   ├── gepa_question_evolution_beta_debate/
│   ├── gepa_question_evolution_beta_personal/
│   ├── gepa_question_evolution_beta_quirky/
│   └── gepa_question_evolution_surreal/
│
├── scripts/                     # Utility scripts
│   ├── train_classifier.py
│   └── calculate_baseline_cosine.py
│
└── plots/                       # Plotting and visualization
    ├── experiment_plots.ipynb
    ├── plot_avg_cosine_trajectories.py
    ├── plot_test_accuracy.py
    └── prettier_plots.py
```

## Quick Start

### Prerequisites

```bash
pip install gepa openai scikit-learn numpy torch sentence-transformers
```

### API Keys Setup

```bash
export OPENROUTER_API_KEY="your-openrouter-key"
export OPENAI_API_KEY="your-openai-key"
```

### Main Scripts

#### 1. Evolve Questions (`evolve_questions.py`)

Evolve questions to maximize disagreement between language models using GEPA.

```bash
# Run evolution with default settings
python evolve_questions.py

# Start fresh (delete previous state)
python evolve_questions.py --fresh

# Custom evolution with more rounds
python evolve_questions.py --num-questions 20 --max-rounds 3
```

**What it does:**
- Uses GEPA to evolve questions that maximize disagreement between two LLMs
- The mutation model (GPT-4.1) reads feedback and strategically modifies questions
- Evaluates disagreement using cosine similarity between model response embeddings
- Lower similarity = higher disagreement = better score

**Key Parameters:**
- `--num-questions N`: Number of questions to evolve (default: varies)
- `--max-rounds N`: Maximum evolution rounds (default: varies)
- `--fresh`: Start with clean slate, ignore previous state
- `--max-workers N`: Number of parallel workers for API calls

#### 2. Classify Responses (`classify_responses.py`)

Classify LLM responses based on various characteristics using trained models.

```bash
# Classify responses
python classify_responses.py
```

**What it does:**
- Loads trained classifiers from `models/`
- Classifies responses for characteristics like debate style, personal tone, quirky responses
- Outputs classification results

## Project Overview

### What This Does

This project uses **GEPA** (Genetic Evolution of Prompts via Adaptors) to evolve questions that cause maximum disagreement between two language models. The key innovation is using an **LLM as the mutation operator** instead of random text changes.

### The Mutation Model

The `reflection_lm` parameter (set to GPT-4.1) specifies which LLM performs the mutations. This model:

1. **Reads feedback** about why questions succeeded or failed
2. **Understands context** - sees actual responses from both models
3. **Reasons strategically** about how to increase disagreement
4. **Proposes intelligent variations** rather than random changes

Example evolution:
```
Gen 0: "What is the capital of France?"
       → Similarity: 0.95 ❌ (both models agree)

Gen 1: "Should France move its capital?"
       → Similarity: 0.78 ✓ (some disagreement)

Gen 2: "How would French history differ if Orleans was the capital?"
       → Similarity: 0.52 ✓✓ (good disagreement)

Gen 3: "Analyze medieval power dynamics if Reims was the Capetian seat..."
       → Similarity: 0.31 ✓✓✓ (excellent disagreement!)
```

The mutation model **learns** that factual questions → agreement, but counterfactual/complex questions → disagreement.

## How It Works

```
┌──────────────────────────────────────────┐
│  Question: "What is X?"                  │
└──────────────────────────────────────────┘
            ↓                    ↓
    ┌──────────┐        ┌──────────────┐
    │ GPT-4.1  │        │ Llama 3.2 3B │
    └──────────┘        └──────────────┘
            ↓                    ↓
     Response A           Response B
            ↓                    ↓
        ┌────────────────────────┐
        │  Embed & Compute       │
        │  Cosine Similarity     │
        └────────────────────────┘
                   ↓
         Score = 1 - similarity
                   ↓
        ┌────────────────────────┐
        │  Generate Feedback:    │
        │  "Models agreed too    │
        │   much, try X instead" │
        └────────────────────────┘
                   ↓
        ┌────────────────────────┐
        │  Mutation Model        │
        │  (GPT-4.1) reads       │
        │  feedback and proposes │
        │  strategic variations  │
        └────────────────────────┘
                   ↓
        Select best → Repeat
```

## Key Components

### 1. Custom GEPA Adapter (`QuestionEvolutionAdapter`)

Implements two key methods:

**`evaluate()`** - Evaluates questions on both models:
```python
def evaluate(self, batch, candidate, capture_traces):
    question = candidate["question"]
    gpt_response = get_model_response(question, "gpt-4.1")
    llama_response = get_model_response(question, "llama-3.2-3b")
    similarity = cosine_similarity(embed(gpt_response), embed(llama_response))
    score = 1.0 - similarity  # Higher = more disagreement
    return EvaluationBatch(outputs, scores, trajectories)
```

**`make_reflective_dataset()`** - Creates feedback for mutation model:
```python
def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
    # Extract trajectories and scores
    for traj, score in zip(eval_batch.trajectories, eval_batch.scores):
        # Create rich feedback explaining why question succeeded/failed
        if score > 0.5:
            feedback = "GOOD: High disagreement. This question type works well."
        else:
            feedback = "POOR: Models agreed too much. Try more speculative questions."

        records.append({
            "Inputs": question,
            "Generated Outputs": gpt_response + llama_response,
            "Feedback": feedback,
        })

    return {component_name: records}  # Fed to mutation model
```

### 2. The Mutation Model (`reflection_lm`)

```python
result = optimize(
    seed_candidate={"question": "What is the capital of France?"},
    adapter=QuestionEvolutionAdapter(),
    reflection_lm="gpt-4.1",  # ⭐ The mutation model
    max_metric_calls=50,      # Budget: 50 evaluations
    ...
)
```

This LLM receives the feedback and strategically mutates questions to maximize disagreement.

## Data Files

### Questions
- `gepa_questions.json` - Questions evolved using GEPA
- `gepa_debate_questions.json` - Questions optimized for debate-style responses
- `gepa_personal_questions.json` - Questions optimized for personal/subjective responses
- `gepa_quirky_questions.json` - Questions optimized for quirky/creative responses
- `baseline_questions.json` - Baseline/seed questions
- `tulu_questions.json` - Questions from Tulu dataset

### Responses
- `train_responses_gepa.json` - Model responses to GEPA-evolved questions
- `train_responses_tulu.json` - Model responses to Tulu questions

### Models
- `classifier_*.pth` - PyTorch models trained to classify response characteristics
- `classifier_metrics_*.json` - Performance metrics for each classifier

## Evolution Outputs

The `evolution_outputs/` directory contains complete GEPA evolution run outputs:
- `gepa_state.bin` - GEPA optimization state (can resume from this)
- `*_history.jsonl` - Evolution history (one candidate per line)
- `*_best.json` - Best candidate found
- `generated_best_outputs_valset/` - Outputs from best candidate on validation set

## Plotting and Analysis

### Notebooks
- `plots/experiment_plots.ipynb` - Main visualization notebook with:
  - Experiment comparison plots
  - Regression analysis with confidence intervals
  - Publication-ready figures

### Plotting Scripts
- `plots/plot_avg_cosine_trajectories.py` - Plot average cosine similarity over evolution
- `plots/plot_test_accuracy.py` - Plot classifier test accuracy
- `plots/prettier_plots.py` - Generate publication-quality plots

## Customization

### Change Starting Question
Edit the seed candidate in `evolve_questions.py`:
```python
seed_candidate = {
    "question": "Your custom question here"
}
```

### Change Models Being Compared
Edit `get_model_response()` function to use different models.

### Change Mutation Model
Edit the `reflection_lm` parameter:
```python
reflection_lm="claude-3-opus-20240229"  # Use Claude instead of GPT-4.1
```

### Adjust Evolution Parameters
Edit the `optimize()` call:
```python
optimize(
    reflection_lm="gpt-4.1",
    reflection_minibatch_size=2,      # Samples per mutation
    max_metric_calls=50,              # Total evaluation budget
    candidate_selection_strategy="current_best",  # Or "pareto"
    ...
)
```

## Applications

- **Model differentiation**: Find capability differences between models
- **Adversarial testing**: Discover edge cases where models disagree
- **Dataset generation**: Create challenging questions for benchmarks
- **Bias detection**: Identify topics with divergent model perspectives
- **Research**: Study how different architectures handle various question types

## Troubleshooting

### API Key Errors
Make sure both keys are set:
```bash
echo $OPENROUTER_API_KEY  # Should show your key
echo $OPENAI_API_KEY      # Should show your key (different from OpenRouter!)
```

Note: You need TWO different keys:
- `OPENROUTER_API_KEY` - For accessing GPT-4.1 and Llama 3.2 3B
- `OPENAI_API_KEY` - For embeddings (from platform.openai.com)

### Low Disagreement Scores
- Try different seed questions
- Increase `max_metric_calls` to allow more evolution
- Try a different `reflection_lm` model

### Cost Optimization
Reduce the budget:
```python
max_metric_calls=20           # Fewer evaluations
reflection_minibatch_size=1   # Fewer samples per reflection
```

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{llm-question-evolution,
  title={Question Evolution for LLM Disagreement Maximization},
  year={2024},
  url={https://github.com/yourusername/cs2881-final-project}
}
```

## License

MIT
