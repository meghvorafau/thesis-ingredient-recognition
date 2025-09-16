-----

# 🍽️ Food Ingredient Detection with BLIP-2, LLaMA, and BLS

This project implements a multi-modal AI pipeline for ingredient recognition and nutritional analysis from food images. It combines **BLIP-2 for captioning**, **LLaMA for ingredient extraction**, **RecipeBERT for semantic matching**, and the **German Bundeslebensmittelschlüssel (BLS) nutritional database** for intolerance estimation (lactose, fructose, sorbitol).

-----

## 📂 Project Structure

```yaml
├── app.py                      # Streamlit app for interactive testing
├── blip2_llama_pipeline.py     # Core pipeline script (BLIP-2 → LLaMA → BLS)
├── blip-lora-finetuned.py      # Fine-tuning script for BLIP-2 with LoRA
├── requirements.txt            # Python dependencies
├── annotations.json            # Ground-truth dataset (images + captions + ingredients)
└── BLS_3.02_BesserEsser_englisch.csv # Nutritional database
```

-----

## ⚙️ Installation

Create a virtual environment and install dependencies:

```bash
python3 -m venv venv
source venv/bin/activate    # Linux/Mac
venv\Scripts\activate       # Windows

pip install -r requirements.txt
```

**Requirements**

  - Python ≥ 3.10
  - CUDA-enabled GPU (recommended)
  - Hugging Face account for model access

-----

## 🚀 Quick Start

### 1\. Prepare Dataset

Make sure you have:

  - An `annotations.json` file with images + captions + ingredients
  - A folder of corresponding food images

**Example entry in `annotations.json`:**

```json
{
  "image": "img_12.jpg",
  "dish_name": "Käsespätzle",
  "ingredients_english": ["egg", "flour", "milk", "cheese"],
  "ingredients_german": ["Eier", "Mehl", "Milch", "Käse"],
  "caption": "A plate of Käsespätzle made with eggs, flour, milk, and cheese."
}
```

### 2\. Fine-tune BLIP-2 with LoRA

Train BLIP-2 on your dataset using LoRA adapters:

```bash
python blip-lora-finetuned.py
```

Outputs are saved in:

```bash
/home/vault/iwso/iwso187h/models/blip2-lora-finetuned
```

### 3\. Run the Ingredient Detection Pipeline

After fine-tuning, run the inference pipeline:

```bash
python blip2_llama_pipeline.py
```

It will:

  - Use BLIP-2 to caption the image.
  - Use LLaMA to extract ingredients with estimated weights.
  - Match ingredients against RecipeBERT embeddings + BLS.
  - Compute lactose, fructose, and sorbitol contributions.

### 4\. Launch the Streamlit App

For a user-friendly demo:

```bash
streamlit run app.py
```

Upload a food image and see:

  - Detected ingredients
  - Confidence scores
  - Nutrient intolerance warnings

-----

## 🧾 Data

### Annotations (`annotations.json`)

Custom dataset containing image → caption → ingredients mapping. Supports both English and German ingredient names.

### BLS Database (`BLS_3.02_BesserEsser_englisch.csv`)

Nutritional database with per-100g values for lactose, fructose, sorbitol. Used for intolerance estimation.

-----

## 📊 Features

  - 🔎 **Ingredient detection** from real-world food images
  - 🧠 **BLIP-2 captioning** + **LLaMA ingredient reasoning**
  - 📖 **Semantic matching** with RecipeBERT
  - ⚖️ **Nutrient estimation** using BLS
  - 💡 Support for **food intolerances** (lactose, fructose, sorbitol)
  - 🌐 **Streamlit app** for easy testing

-----

## 📝 Notes

  - Update `CONFIG["image_path"]` in scripts to test your own images.
  - If `annotations.json` only stores filenames, set the image folder in config.
  - For large models (BLIP-2, LLaMA), use a GPU with ≥24GB VRAM or enable quantization.
  - Fine-tuning is optional — the pipeline also works with pretrained models.

-----

## 🔮 Next Steps

  - Extend dataset with more German dishes
  - Add evaluation pipeline (BLEU, ROUGE, F1 for ingredient extraction)
  - Optimize models for deployment (8-bit / 4-bit inference)
