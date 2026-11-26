import os
import json
import argparse
import logging
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from data import StrategyQA, WikiMultiHopQA, HotpotQA, IIRC, BIOASQ, PubmedQA
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from vllm import LLM, SamplingParams
    VLLM_AVAILABLE = True
except ImportError:
    LLM = None
    SamplingParams = None
    VLLM_AVAILABLE = False

logging.basicConfig(level=logging.INFO) 
logger = logging.getLogger(__name__)

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=str, required=True)
    tmp = parser.parse_args()
    config_path = os.path.join(tmp.dir, "config.json")
    if not os.path.exists(config_path):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        nested_config_path = os.path.join(
            script_dir,
            "config",
            "llama2-7b-chat-hf",
            tmp.dir,
            "config.json",
        )
        legacy_config_path = os.path.join(
            script_dir, "config", tmp.dir, "config.json"
        )
        config_path = (
            nested_config_path
            if os.path.isfile(nested_config_path)
            else legacy_config_path
        )
    with open(config_path, "r") as f:
        args = json.load(f)
    args = argparse.Namespace(**args)
    args.output_dir = tmp.dir
    return args


def resolve_torch_dtype(value):
    dtype = {
        "float32": torch.float32,
        "float": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "half": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }.get(str(value).lower())
    if dtype is None:
        raise ValueError(f"Unsupported hf_dtype: {value}")
    return dtype


def regenerate_answer(cot, backend, case, demo, use_vllm, args, seed):
    # print("##### origin #####")
    # print(cot)
    split_words = ["Question:", "#10000000", "Note:"]
    # split_words = ["Question:", "#10000000", "\n"]
    for word in split_words:
        pos = cot.find(word)
        if pos != -1 and pos > 0:
            cot = cot[:pos]
    if "the answer is" in cot:
        return cot 

    cot += " So the answer is "
    prompt = "".join([d["case"]+"\n" for d in demo])
    prompt += case + " " + cot
    do_sample = bool(getattr(args, "generation_do_sample", True))
    temperature = getattr(args, "generation_temperature", 0.6)
    top_p = getattr(args, "generation_top_p", 0.9)
    if use_vllm:
        sampling_params = SamplingParams(
            temperature=temperature if do_sample else 0.0,
            top_p=top_p if do_sample else 1.0,
            max_tokens=20,
            stop=["\n", "Question:", "#10000000", "Note:"],
            seed=seed,
        )
        output = backend.generate(
            [prompt], sampling_params, use_tqdm=False
        )[0].outputs[0]
        continuation = output.text.strip()
    else:
        tokenizer, model = backend
        inputs = tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(model.device)
        attention_mask = inputs["attention_mask"].to(model.device)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        generation_kwargs = {"do_sample": do_sample}
        if do_sample:
            generation_kwargs.update(temperature=temperature, top_p=top_p)
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=20,
            pad_token_id=tokenizer.eos_token_id,
            **generation_kwargs,
        )
        continuation = tokenizer.decode(
            outputs[0, input_ids.shape[1]:], skip_special_tokens=True
        ).strip()
    text = cot + continuation
    for word in split_words:
        pos = text.find(word)
        if pos != -1:
            text = text[:pos] 
    return text


def main():
    args = get_args()
    logger.info(f"{args}")
    
    if args.dataset == 'strategyqa':
        data = StrategyQA(args.data_path)
    elif args.dataset == '2wiki':
        data = WikiMultiHopQA(args.data_path)
    elif args.dataset == 'hotpotqa':
        data = HotpotQA(args.data_path)
    elif args.dataset == 'iirc':
        data = IIRC(args.data_path)
    elif args.dataset == 'bioasq_7b_yesno':
        data = BIOASQ(args.data_path)
    elif args.dataset == 'pubmedQA':
        data = PubmedQA(args.data_path)
    else:
        raise NotImplementedError
    data.format(fewshot=args.fewshot)

    dataset = {}
    for i in range(len(data.dataset)):
        t = data.dataset[i]
        dataset[t["qid"]] = [
        # dataset[i] = [
            t["answer"], 
            t["answer_id"] if "answer_id" in t else None,
            t["case"] if "case" in t else None
        ]

    metrics = ["EM", "F1", "Precision", "Recall", "Accuracy"]  
    if not hasattr(args, "use_counter") or args.use_counter:
        count_list = ["retrieve_count", "generate_count", "hallucinated_count", "token_count", "sentence_count"]
        metrics += count_list
    value = [[] for _ in range(len(metrics))]
    with open(os.path.join(args.output_dir, "output.txt"), "r") as fin:
        lines = fin.readlines()
    
    need_generate = args.dataset in ['2wiki', "hotpotqa", "iirc", "strategyqa", "bioasq_7b_yesno", "medmcqa", "pubmedQA"] 
    if need_generate:
        # 评测补全后端与主生成后端分离，默认沿用原始 HF 评测流程。
        use_vllm = bool(getattr(args, "eval_use_vllm", False))
        if use_vllm:
            if not VLLM_AVAILABLE:
                raise ImportError(
                    "config 中 use_vllm=true，但当前环境没有安装 vllm。"
                )
            backend = LLM(
                model=args.model_name_or_path,
                tokenizer=args.model_name_or_path,
                tensor_parallel_size=1,
                dtype=getattr(args, "vllm_dtype", "float16"),
                gpu_memory_utilization=getattr(
                    args, "eval_vllm_gpu_memory_utilization", 0.80
                ),
                max_model_len=getattr(args, "vllm_max_model_len", 2048),
                enforce_eager=getattr(args, "vllm_enforce_eager", True),
                max_num_seqs=getattr(args, "vllm_max_num_seqs", 1),
            )
        else:
            tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
            model = AutoModelForCausalLM.from_pretrained(
                args.model_name_or_path,
                device_map="auto",
                torch_dtype=resolve_torch_dtype(
                    getattr(args, "hf_dtype", "float32")
                ),
            )
            model.eval()
            backend = (tokenizer, model)
        demo = data.dataset[0]["demo"]

    pred_out = open(f"{args.output_dir}/details.txt", "w")
    
    total_correct = 0  

    for row_index, line in enumerate(tqdm(lines)):
        rd = json.loads(line)
        qid = rd["qid"]
        pred = rd["prediction"]
        ground_truth, ground_truth_id, case = dataset[qid]
        if need_generate:
            pred = regenerate_answer(
                pred,
                backend,
                case,
                demo,
                use_vllm,
                args,
                getattr(args, "generation_seed", 0) + row_index,
            )
        pred = data.get_real_prediction(pred)

        em_ret = data.exact_match_score(pred, ground_truth, ground_truth_id)
        f1_ret = data.f1_score(pred, ground_truth, ground_truth_id)
        
        value[0].append(em_ret["correct"])
        for i, k in enumerate(f1_ret.keys()):
            value[i+1].append(f1_ret[k])

        if em_ret["correct"]:
            total_correct += 1  

        if not hasattr(args, "use_counter") or args.use_counter:
            for i, k in enumerate(count_list):
                value[i+5].append(rd[k])
        
        detail = {
            "qid": qid, 
            "final_pred": pred,
            "EM": str(em_ret["correct"]), 
            "F1": str(f1_ret["f1"]) 
        }
        pred_out.write(json.dumps(detail)+"\n")

    acc = total_correct / len(lines)  
    ret = []
    for i, metric in enumerate(metrics):
        if metric == "Accuracy":
            ret.append([metric, acc]) 
        else:
            val = np.array(value[i])
            ret.append([metric, val.mean()])
    df = pd.DataFrame(ret)
    df.to_csv(f"{args.output_dir}/result.tsv", index=False, header=False)


if __name__ == "__main__":
    with torch.no_grad():
        main()
