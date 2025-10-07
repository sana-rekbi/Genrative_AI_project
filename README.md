# mT5 Fine-tuning for XLSum Text Summarization
# Porject realised by SANA REKBI, Celine ZAYNA RAHME, Stephanie OUNANIAN
This repository contains three comprehensive Jupyter notebooks for fine-tuning mT5 models on the XLSum dataset for text summarization tasks. The implementation supports both **monolingual** and **multilingual** approaches with advanced evaluation metrics.

##  Repository Contents

### 🇫🇷 Monolingual French Fine-tuning
- **File**: `Fine_Tuning_XLSum_monolingual_French.ipynb`
- **Focus**: Dedicated French language summarization
- **Approach**: Language-specific optimization for superior French performance

###  Multilingual Fine-tuning
- **File**: `Fine_Tuning_XLSum_multilangual.ipynb`
- **Focus**: Cross-lingual summarization across multiple languages
- **Approach**: Joint training on Arabic, French, English, and other languages
### Multilingual Prompting 

##  Quick Start

### Prerequisites

- **Python 3.8+**
- **CUDA-compatible GPU** (recommended for training)
- **Google Colab** or **Jupyter Notebook** environment
- **Minimum 12GB GPU memory** (for mT5-small) or **16GB+** (for mT5-base)

### Required Dependencies

Both notebooks will automatically install the following packages:

```bash
pip install transformers datasets torch accelerate rouge-score sacrebleu nltk
```

##  How to Run the Notebooks

### Google Colab (Recommended)

1. **Upload notebooks to Google Colab**
2. **Enable GPU runtime**:
   - Runtime → Change runtime type → Hardware accelerator → GPU
3. **Run cells sequentially** from top to bottom
4. **Follow the execution order** described below


##  Execution Order and Instructions

### For Monolingual French Fine-tuning (`Fine_Tuning_XLSum_monolingual_French.ipynb`)

#### **Step 1: Environment Setup (Section 1)**
- Installs all required dependencies
- Configures GPU settings
- **Runtime**: ~2-3 minutes

#### **Step 2: Data Download & Extraction (Section 2)**
- Downloads XLSum dataset from Google Drive (~1.4GB)
- Extracts and organizes French data
- **Runtime**: ~5-10 minutes

#### **Step 3: Data Processing (Section 3)**
- Processes French JSONL files
- Creates source/target file pairs
- **Runtime**: ~3-5 minutes

#### **Step 4: Legacy Dataset Classes (Section 4)**
- Defines custom dataset classes for compatibility
- Sets up data loading infrastructure
- **Runtime**: <1 minute

#### **Step 5: Data Preparation (Section 5)**
- Implements French text preprocessing
- Configures tokenization functions
- **Runtime**: ~1-2 minutes

#### **Step 6: Training Configuration (Section 6)**
- **IMPORTANT**: Configure model settings here
- **Default**: `MODEL_PRESET = "small"` (for mT5-small)
- **Alternative**: Change to `"base"` for mT5-base (requires more GPU memory)
- **Runtime**: <1 minute

```python
# Key configuration options:
MODEL_PRESET = "small"  # or "base"
CONFIG = {
    "model_name": "google/mt5-small",  # or "google/mt5-base"
    "max_source_length": 256,         # 512 for base model
    "max_target_length": 64,          # 84 for base model
    "learning_rate": 3e-4,
    "batch_size": 4,                  # 8 for base model
    "num_epochs": 1,                  # 3 for base model
    # ... other parameters
}
```

#### **Step 7: Model Loading (Section 7)**
- Loads pre-trained mT5 model and tokenizer
- **Runtime**: ~2-5 minutes (depending on model size)

#### **Step 8: Zero-shot Testing (Section 8)**
- Tests model performance before fine-tuning
- Establishes baseline metrics
- **Runtime**: ~1-2 minutes

#### **Step 9: Data Loading (Section 9)**
- Loads and preprocesses French dataset
- Creates training/validation splits
- **Runtime**: ~2-3 minutes

#### **Step 10: Dataset Verification (Section 10)**
- Validates data integrity and format
- **Runtime**: <1 minute

#### **Step 11: Evaluation Metrics (Section 11)**
- Sets up ROUGE evaluation functions
- **Runtime**: <1 minute

#### **Step 12: CHRF Metrics (Section 12)**
- Configures character-level evaluation
- **Runtime**: <1 minute

#### **Step 13: Training Execution (Section 13)**
- **MAIN TRAINING PHASE**
- **Runtime**: 
  - mT5-small: ~30-60 minutes
  - mT5-base: ~2-4 hours
- **Note**: Monitor GPU memory usage

#### **Step 14: Test Set Generation (Section 14)**
- Generates summaries on complete test set
- Computes final evaluation metrics
- **Runtime**: ~10-20 minutes

#### **Step 15: Model Saving (Section 15)**
- Saves fine-tuned model and tokenizer
- Exports evaluation results
- **Runtime**: ~2-3 minutes

#### **Step 16: Model Usage (Section 16)**
- Demonstrates inference with fine-tuned model
- **Runtime**: <1 minute

### For Multilingual Fine-tuning (`Fine_Tuning_XLSum_multilangual.ipynb`)

The execution order is similar to the monolingual version with these key differences:

#### **Key Configuration Differences:**
```python
CONFIG = {
    "languages": ["arabic", "french", "english"],  # Multiple languages
    "training_mode": "multilingual",               # vs "monolingual"
    "target_language": None,                       # Not applicable
    # ... other parameters similar to monolingual
}
```

#### **Additional Sections:**
- **Section 4.1**: Multilingual Scoring System
- **Extended Data Loading**: Handles multiple languages simultaneously
- **Cross-lingual Evaluation**: Evaluates performance across all target languages

#### **Runtime Expectations:**
- **Total Training Time**: 2-6 hours (depending on model size and number of languages)
- **Memory Requirements**: Higher due to multilingual data

##  Configuration Options

### Model Size Selection

| Model | Parameters | GPU Memory | Training Time | Performance |
|-------|------------|------------|---------------|-------------|
| mT5-small | 300M | 8-12GB | 30-60 min | Good |
| mT5-base | 580M | 12-16GB | 2-4 hours | Better |

### Training Modes

#### Monolingual (French)
- **Advantages**: Better French-specific performance, faster training
- **Use case**: French-only applications

#### Multilingual
- **Advantages**: Cross-lingual transfer, handles multiple languages
- **Use case**: Multi-language applications, resource-limited languages

##  Troubleshooting

### Common Issues

#### **GPU Memory Errors**
- Reduce `batch_size` in CONFIG
- Use mT5-small instead of mT5-base
- Enable gradient checkpointing (already implemented)

#### **Data Download Failures**
- Check internet connection
- Re-run data download cells
- Verify Google Drive access

#### **Training Interruptions**
- Models are saved at regular intervals
- Resume from last checkpoint if needed
- Monitor GPU memory usage

#### **Evaluation Errors**
- Ensure all dependencies are installed
- Check data format consistency
- Verify tokenizer compatibility

##  Output Files

After successful execution, you'll find:

```
./models/
├── mt5-xlsum-french/              # Monolingual model
│   ├── pytorch_model.bin
│   ├── config.json
│   ├── tokenizer.json
│   ├── eval_results.json
│   └── training_config.json
└── mt5-xlsum-multilingual-ara-fre-eng/  # Multilingual model
    ├── pytorch_model.bin
    ├── config.json
    ├── tokenizer.json
    ├── eval_results.json
    └── training_config.json
```

##  Usage After Training

### Loading the Fine-tuned Model

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Load your fine-tuned model
model_path = "./models/mt5-xlsum-french"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSeq2SeqLM.from_pretrained(model_path)

# Generate summary
def generate_summary(text, max_length=84):
    input_text = "résumer: " + text  # French prefix
    inputs = tokenizer(input_text, max_length=256, truncation=True, return_tensors="pt")
    outputs = model.generate(**inputs, max_length=max_length, num_beams=4)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)
```

##  Technical Details

### Model Architecture
- **Base**: mT5 (multilingual T5)
- **Task**: Text-to-text generation
- **Approach**: Encoder-decoder transformer

### Dataset
- **Source**: XLSum (BBC articles)
- **Languages**: French (monolingual) or Arabic/French/English (multilingual)
- **Size**: ~8K French articles, ~50K total multilingual

### Evaluation Metrics
- **ROUGE-1/2/L**: Content overlap and fluency
- **CHRF**: Character-level F-score for morphologically rich languages

Multilingual Prompting Evaluation

In addition to fine-tuning with mT5, this experiment investigates prompt-based summarization as a zero- or few-shot alternative using large language models (LLMs).
Prompting allows multilingual generation without gradient updates, providing a direct evaluation of reasoning and language adaptability across Arabic, French, and English.

Prompting Strategies
Three prompting methods were tested:
Few-shot prompting – the model is given a few examples of input–output pairs before generating a new summary.
Chain-of-Thought Few-Shot (CoT-FS) – the same as few-shot but includes intermediate reasoning steps to encourage structured thinking.
Role-based prompting – explicitly instructs the model to act as a “professional summarizer” to enhance coherence and adherence to the summarization task.


Installation and Environment Setup

Dataset check
Make sure the folder XLSum_input/ contains the multilingual samples for each target language.

Groq API setup
Create a free account on https://console.groq.com
Generate an API key and set it in your script as follows:

from groq import Groq
client = Groq(api_key="YOUR_GROQ_API_KEY")  # 👈 Replace here
GROQ_MODEL = "llama-3.1-8b-instant"

Load helper functions and XLSumPrompter class
Ensure the code block defining helper utilities and XLSumPrompter is executed in one cell before starting the evaluation.

Run prompting experiments
Each language batch (≈32 samples) takes around 30–35 minutes to process, depending on API latency and model size.

Evaluate saved results
The script generates one JSON output file per language, e.g.,
english_results.json, french_results.json, arabic_results.json.
Each file contains:
best_method – the prompting strategy with highest score
bert_scores – semantic similarity scores
rouge – lexical overlap metrics
best_summary – the generated text
source_summary – the ground-truth summary

Inspect outputs
Manually check examples where BERTScore is high but ROUGE is low, especially for non-Latin scripts (Arabic), to detect encoding or tokenization issues.

Observed Outputs

After running the evaluation:
For English, BERTScore ≈ 0.86 and ROUGE-L ≈ 0.44, showing strong fluency and overlap.
For French, BERTScore ≈ 0.84 and ROUGE-L ≈ 0.41, with consistent summaries despite minor contraction errors.
For Arabic, BERTScore ≈ 0.79 but ROUGE-L ≈ 0.32, reflecting good semantic consistency but weaker lexical alignment due to tokenization and diacritics.

##  License

This project is provided for educational and research purposes. Please cite appropriately if used in academic work.
