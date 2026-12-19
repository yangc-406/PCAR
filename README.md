# PCAR-RAG

This repository provides a reference implementation of the PCAR-RAG retrieval rule in Section 3 of the paper. The code runs inference with a pretrained causal language model and a BM25 index. Complete experiment configurations and reproduction instructions are planned for release upon paper acceptance.

The [earlier GCDT implementation](https://github.com/yangc-406/PCAR/tree/01c39d8b622ebe47cb8611fb312484f403465457) used different attention pooling and entropy smoothing. The two versions can trigger at different positions. The reference implementation has not been benchmarked against the reported scores.

## Repository Structure

```text
.
├── README.md
├── data.py
├── evaluate_.py
├── generate.py
├── main.py
├── prep_elastic.py
├── requirements.txt
├── retriever.py
└── run_all_datasets.sh
```

### File Description

- `main.py`: run PCAR inference with Hugging Face Transformers
- `retriever.py`: retrieval utilities
- `prep_elastic.py`: build the Elasticsearch index for Wikipedia passages
- `generate.py`: generation-related utilities
- `data.py`: dataset loading and preprocessing
- `evaluate_.py`: evaluation script
- `run_all_datasets.sh`: run inference and evaluation for four datasets

---

## Method Summary

At each step the visible context contains the task input, any passages retrieved so far and the accepted answer prefix. The model proposes a greedy continuation. A second causal forward pass reads the row that **predicts** each candidate token. For a prefix of length `L`, row `L - 1` scores the next token using keys `0` through `L - 1`.

1. **Attention.** Average the final layer's heads and sum the subword weights of each preceding word. The tokenizer's word starters, whitespace, special tokens and punctuation mark boundaries. Divide the word weights by their sum plus $10^{-10}$. Their population standard deviation (divisor $n$) is $D_t$.
2. **Entropy.** Compute $H_t$ from the full vocabulary logits for the same prediction. The first two trend values are zero. Thereafter, $m_t = 0.9(H_t - 2H_{t-1} + H_{t-2}) + 0.1m_{t-1}$. Function words contribute to this history.
3. **Decision.** Tag the answer prefix through the candidate with spaCy. The indicator $I_t$ is one for nouns, proper nouns, verbs, adjectives and numerals. Retrieve only if the signed score $D_t m_t I_t$ strictly exceeds the threshold.
4. **Continuation.** QFS selects the highest-attention content words in the visible context and restores their original order. BM25 returns three passages by default. Accumulate unique passages in retrieval order, discard the candidate and its proposed suffix, and predict again from the accepted prefix. Only accepted tokens advance the entropy history. The same position can request retrieval once.

The data loaders and retrieval setup build on [ETC](https://arxiv.org/abs/2511.09980). The query formulation follows DRAGIN.

---

## Installation

Use Python 3.10 and a Llama-compatible model that exposes full attention weights. The reference environment pins PyTorch 2.2.1 and Transformers 4.44.0.

```bash
conda create -n pcar python=3.10
conda activate pcar
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm-3.7.1 --direct
```

---

## Prepare the Retriever

This repository uses a Wikipedia passage collection together with Elasticsearch to build the retriever.

### 1. Download Wikipedia Passages

```bash
mkdir -p data/dpr
wget -O data/dpr/psgs_w100.tsv.gz https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz
pushd data/dpr
gzip -d psgs_w100.tsv.gz
popd
```

### 2. Install and Start Elasticsearch

```bash
cd data
wget -O elasticsearch-7.17.9.tar.gz https://artifacts.elastic.co/downloads/elasticsearch/elasticsearch-7.17.9-linux-x86_64.tar.gz
tar zxvf elasticsearch-7.17.9.tar.gz
rm elasticsearch-7.17.9.tar.gz
cd elasticsearch-7.17.9
nohup bin/elasticsearch &
cd ../..
```

### 3. Build the Wikipedia Index

Wait for Elasticsearch to start. This command deletes and recreates the named index. Choose an unused index name if you need to keep an existing index.

```bash
python prep_elastic.py --data_path data/dpr/psgs_w100.tsv --index_name wiki
```

---

## Datasets

The data loaders support six QA benchmarks.

- **2WikiMultihopQA**
- **HotpotQA**
- **StrategyQA**
- **IIRC**
- **BioASQ**
- **PubMedQA**

### Download Instructions

#### 2WikiMultihopQA

Download the dataset manually from its official repository, then unzip it and move the folder to:

```text
data/2wiki
```

Reference download link:

```text
https://www.dropbox.com/s/ms2m13252h6xubs/data_ids_april7.zip?e=1
```

#### StrategyQA

```bash
wget -O data/strategyqa_dataset.zip https://storage.googleapis.com/ai2i/strategyqa/data/strategyqa_dataset.zip
mkdir -p data/strategyqa
unzip data/strategyqa_dataset.zip -d data/strategyqa
rm data/strategyqa_dataset.zip
```

#### HotpotQA

```bash
mkdir -p data/hotpotqa
wget -O data/hotpotqa/hotpotqa-dev.json http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json
```

#### IIRC

```bash
wget -O data/iirc.tgz https://iirc-dataset.s3.us-west-2.amazonaws.com/iirc_train_dev.tgz
tar -xzvf data/iirc.tgz
mv iirc_train_dev/ data/iirc
rm data/iirc.tgz
```

#### BioASQ

```bash
mkdir -p data/bioasq_7b_yesno
wget -O data/bioasq_7b_yesno/Task7B_yesno_train.json \
  https://huggingface.co/datasets/nanyy1025/bioasq_7b_yesno/resolve/main/Task7B_yesno_train.json
wget -O data/bioasq_7b_yesno/Task7B_yesno_validation.json \
  https://huggingface.co/datasets/nanyy1025/bioasq_7b_yesno/resolve/main/Task7B_yesno_validation.json
wget -O data/bioasq_7b_yesno/Task7B_yesno_test.json \
  https://huggingface.co/datasets/nanyy1025/bioasq_7b_yesno/resolve/main/Task7B_yesno_test.json
```

#### PubMedQA

```bash
mkdir -p data/pubmedQA
wget -O data/pubmedQA/pqal_train_set.json \
  https://huggingface.co/datasets/tan9/pubmedQA/resolve/main/pqal_train_set.json
wget -O data/pubmedQA/test_set.json \
  https://huggingface.co/datasets/tan9/pubmedQA/resolve/main/test_set.json
```

---

## Configuration

Create a local `config/<dataset>/config.json` for each dataset. Git ignores these files. For a one-question check, save the example below as `config/hotpotqa/config.json` and point `model_name_or_path` to your model. The values illustrate the file format and do not specify benchmark settings.

```json
{
    "model_name_or_path": "./models/llama2-chat-hf",
    "dataset": "hotpotqa",
    "data_path": "./data/hotpotqa",
    "fewshot": 6,
    "sample": 1,
    "shuffle": false,
    "generate_max_length": 128,
    "query_formulation": "real_words",
    "retrieve_keep_top_k": 35,
    "output_dir": "./result/hotpotqa",
    "retriever": "BM25",
    "es_index_name": "wiki",
    "retrieve_topk": 3,
    "hallucination_threshold": 0.01,
    "check_real_words": true,
    "use_counter": true,
    "thres_abs": false
}
```

Set `sample` to `-1` to process the full dataset. Keep `thres_abs` false for the signed rule. Setting `check_real_words` to false disables the content-word indicator for ablation. The index name must match the one used by `prep_elastic.py`. Allow enough context space for the demonstrations, accumulated passages and answer.

---

## Quick Start

From the repository root, pass a dataset name or an absolute path to a JSON file.

```bash
python main.py -c hotpotqa
```

Alternatively, prepare local configs for `hotpotqa`, `2wiki`, `iirc` and `strategyqa`, then run inference and evaluation for all four.

```bash
bash run_all_datasets.sh
```

---

## Evaluation

For a single run, pass the numbered directory printed by `main.py`. Each run stores its own `config.json` and `output.txt`. The evaluator writes `details.txt` and `result.tsv` in that directory.

```bash
python evaluate_.py --dir ./result/hotpotqa/0
```
