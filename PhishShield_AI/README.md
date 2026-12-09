# PhishShield AI

AI520 team project by Mrunali Manohar Vaidya, Akshita Modi, Anushree Raut, and Yashasree Duggiempudi.

Can three zero-shot language models distinguish legitimate email from suspicious email as reliably as TF-IDF with multinomial Naïve Bayes or logistic regression? The dataset groups spam, scams, and phishing under one positive label.

## Set up

Use Python 3.9 or later. Open a terminal in this folder.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download **Merged_Dataset.csv** from the [Zenodo version 2 release](https://zenodo.org/records/17314806) and place it in this folder. The [dataset paper](https://doi.org/10.3390/app15063396) reports 206,057 rows across nine corpora before this project's preprocessing. The script accepts the release's `body` and `label` columns, where 0.0 means legitimate and 1.0 means suspicious. It also accepts integer labels 0 and 1. The published paper reports the corpus size, while the run manifest independently counts rows in the downloaded CSV and after cleaning.

## Train and evaluate the two baselines

```sh
python phishshield.py prepare Merged_Dataset.csv --run runs/course
python phishshield.py score --run runs/course
```

Use a new run folder for a rerun. Preparation masks email addresses, IPv4-like strings, and long numeric strings. It excludes unusable rows, deduplicates normalized bodies, and excludes duplicate groups with conflicting labels. It then uses seed 42 for a stratified 80/20 split and a second stratified selection of 100 emails from the holdout. TF-IDF and both baseline models are fitted using the full training partition only. TF-IDF uses up to 100,000 terms.

The run folder contains the dataset checksum and class counts in `manifest.json`, the locked 100 email IDs and bodies in `sample.csv`, the labels in `truth.csv`, model predictions, and baseline metrics. Review the sample for personal information before any approved transfer. The masking rules do not catch every identifier. Avoid opening links embedded in messages.

## Evaluate the three language models

Use GPT-4, Gemini 1.5, and Llama 3 8B Instruct if your team can access those exact models. If an endpoint is unavailable, document the exact replacement, provider, and reason before testing. Attribute results to the version you actually used.

For a provider or local server with a chat-completions-compatible endpoint, set `PHISHSHIELD_API_KEY` in the terminal environment if authentication is required. Enter the verified full endpoint URL, model ID, and an output file for each run. For example, after setting `MODEL_URL` and `MODEL_ID` in your shell:

```sh
python phishshield.py infer --run runs/course --url "$MODEL_URL" --model "$MODEL_ID" --output runs/course/openai.csv
```

Repeat with the Google and Meta models using distinct output filenames. For other interfaces, export the same two CSV columns, `email_id,prediction`, using the IDs from `sample.csv`. Use the system instruction defined in the script (`SYSTEM`) and pass only the corresponding email body as the user message. Request `LEGITIMATE` or `SUSPICIOUS` without examples. Keep the ground-truth labels out of the model input. Save the provider, exact model ID, inference date, prompt, and settings alongside each CSV.

```sh
python phishshield.py score --run runs/course runs/course/openai.csv runs/course/google.csv runs/course/meta.csv
```

Use `comparison.csv` and `comparison.json` for TP03 and TP04. Overall accuracy uses all 100 records and counts invalid or missing responses as incorrect. Precision, recall, F1, macro-F1, and confusion matrices use the valid responses, with their denominators reported. Matrix rows are actual labels and columns are predicted labels. The order is legitimate, then suspicious. Use the cleaned data counts from the manifest and distinguish missed suspicious emails (FN) from false alarms on legitimate emails (FP). A 100-email test gives an initial estimate and the dataset's labels do not support separate spam and phishing scores.
