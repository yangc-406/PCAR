# PCAR

This repository currently provides the core inference code of PCAR. The full implementation, including training, preprocessing, and complete reproduction scripts, will be fully released upon paper acceptance.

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

PCAR scores each generated word by multiplying the standard deviation of its normalized attention distribution by a smoothed second difference of entropy. When the score crosses the configured threshold, PCAR retrieves passages with BM25 and regenerates the continuation using those passages.

---

## Installation

We recommend using **Python 3.9**.

```bash
conda create -n pcar python=3.9
conda activate pcar
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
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

Set `sample` to `-1` to process the full dataset. Set `thres_abs` to `true` to compare the absolute score with `hallucination_threshold`. The index name must match the one used by `prep_elastic.py`.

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
