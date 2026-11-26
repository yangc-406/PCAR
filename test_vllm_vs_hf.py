"""在两个独立进程中用同一批 5 条数据对比 HF 与 vLLM。"""

import argparse
import json
import re
import string
import subprocess
import sys
from datetime import datetime
from pathlib import Path


COUNTER_KEYS = (
    "retrieve_count",
    "generate_count",
    "hallucinated_count",
    "token_count",
    "sentence_count",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="依次运行 HuggingFace 和 vLLM，并直接打印逐条一致性。"
    )
    parser.add_argument(
        "-c",
        "--config",
        required=True,
        help="配置名（如 hotpotqa）或 config.json 的路径",
    )
    parser.add_argument("--sample", type=int, default=5, help="对比条数，默认 5")
    parser.add_argument(
        "--output-dir",
        help="两次测试的输出根目录；默认放在项目的 comparison_runs 下",
    )
    parser.add_argument(
        "--python", default=sys.executable, help="运行 main.py 的 Python 可执行文件"
    )
    return parser.parse_args()


def resolve_config(script_dir, value):
    candidate = Path(value).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    if candidate.is_dir() and (candidate / "config.json").is_file():
        return (candidate / "config.json").resolve()
    candidates = (
        script_dir / "config" / "llama2-7b-chat-hf" / value / "config.json",
        script_dir / "config" / value / "config.json",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"找不到配置文件：{value}")


def write_run_config(base_config, path, output_dir, use_vllm, sample):
    config = dict(base_config)
    config["sample"] = sample
    config["shuffle"] = False
    config["use_vllm"] = use_vllm
    config["output_dir"] = str(output_dir)
    config["hf_dtype"] = "float32"
    config["vllm_dtype"] = "float16"
    config["vllm_gpu_memory_utilization"] = 0.32
    config["vllm_max_num_seqs"] = 1
    # 一致性测试使用确定性的贪心解码，避免比较“HF 随机采样”和“vLLM 贪心”。
    config["generation_do_sample"] = False
    config["generation_seed"] = 0
    # 两组中间结果统一交给原始 HF 评测后端抽取答案。
    config["eval_use_vllm"] = False
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fout:
        json.dump(config, fout, ensure_ascii=False, indent=2)


def read_jsonl(path):
    with path.open("r", encoding="utf-8") as fin:
        return [json.loads(line) for line in fin if line.strip()]


def run_backend(script_dir, python, config_path, mode_dir, label):
    print(f"\n{'=' * 20} 开始运行 {label} {'=' * 20}", flush=True)
    subprocess.run(
        [python, str(script_dir / "main.py"), "-c", str(config_path)],
        cwd=script_dir,
        check=True,
    )
    result_dirs = sorted(
        (path for path in mode_dir.iterdir() if (path / "output.txt").is_file()),
        key=lambda path: int(path.name) if path.name.isdigit() else -1,
    )
    if not result_dirs:
        raise RuntimeError(f"{label} 没有生成 output.txt")
    result_dir = result_dirs[-1]
    intermediate_rows = read_jsonl(result_dir / "output.txt")

    print(f"\n{label} 开始运行 evaluate_.py 抽取最终答案", flush=True)
    subprocess.run(
        [python, str(script_dir / "evaluate_.py"), "--dir", str(result_dir)],
        cwd=script_dir,
        check=True,
    )
    details_path = result_dir / "details.txt"
    if not details_path.is_file():
        raise RuntimeError(f"{label} 评测后没有生成 details.txt")
    final_rows = read_jsonl(details_path)
    print(f"{label} 生成与评测完成：{result_dir}", flush=True)
    return intermediate_rows, final_rows


def normalized(text):
    return " ".join(text.split())


def answer_normalized(text):
    text = text.lower()
    text = "".join(character for character in text if character not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def print_comparison(hf_rows, vllm_rows, hf_final_rows, vllm_final_rows):
    if len(hf_rows) != len(vllm_rows):
        print(f"\n条数不一致：HF={len(hf_rows)}，vLLM={len(vllm_rows)}")

    exact_count = 0
    normalized_count = 0
    final_exact_count = 0
    final_normalized_count = 0
    answer_normalized_count = 0
    counter_count = 0
    total = min(
        len(hf_rows), len(vllm_rows), len(hf_final_rows), len(vllm_final_rows)
    )

    print(f"\n{'=' * 20} 逐条对比 {'=' * 20}")
    paired_rows = zip(hf_rows, vllm_rows, hf_final_rows, vllm_final_rows)
    for index, (hf, vllm, hf_final, vllm_final) in enumerate(paired_rows, start=1):
        same_qid = hf.get("qid") == vllm.get("qid")
        same_prediction = hf.get("prediction") == vllm.get("prediction")
        same_normalized = normalized(hf.get("prediction", "")) == normalized(
            vllm.get("prediction", "")
        )
        same_final_qid = hf_final.get("qid") == vllm_final.get("qid")
        same_final = hf_final.get("final_pred") == vllm_final.get("final_pred")
        same_final_normalized = normalized(hf_final.get("final_pred", "")) == normalized(
            vllm_final.get("final_pred", "")
        )
        same_answer_normalized = answer_normalized(
            hf_final.get("final_pred", "")
        ) == answer_normalized(vllm_final.get("final_pred", ""))
        same_counters = all(hf.get(key) == vllm.get(key) for key in COUNTER_KEYS)
        exact_count += int(same_qid and same_prediction)
        normalized_count += int(same_qid and same_normalized)
        final_exact_count += int(same_final_qid and same_final)
        final_normalized_count += int(same_final_qid and same_final_normalized)
        answer_normalized_count += int(same_final_qid and same_answer_normalized)
        counter_count += int(same_qid and same_counters)

        print(f"\n[{index}] QID: {hf.get('qid')} / {vllm.get('qid')}")
        print("--- 模型生成的中间结果（output.txt）---")
        print(f"中间结果完全一致: {'是' if same_qid and same_prediction else '否'}")
        print(f"中间结果忽略空白后一致: {'是' if same_qid and same_normalized else '否'}")
        print(f"HF 中间结果   : {hf.get('prediction', '')}")
        print(f"vLLM 中间结果 : {vllm.get('prediction', '')}")
        print("--- 评测脚本抽取结果（details.txt）---")
        print(f"最终答案完全一致: {'是' if same_final_qid and same_final else '否'}")
        print(
            "最终答案忽略空白后一致: "
            f"{'是' if same_final_qid and same_final_normalized else '否'}"
        )
        print(
            "最终答案按评测规则标准化后一致: "
            f"{'是' if same_final_qid and same_answer_normalized else '否'}"
        )
        print(f"HF 最终答案   : {hf_final.get('final_pred', '')}")
        print(f"vLLM 最终答案 : {vllm_final.get('final_pred', '')}")
        print(
            f"HF 指标: EM={hf_final.get('EM')}，F1={hf_final.get('F1')} | "
            f"vLLM 指标: EM={vllm_final.get('EM')}，F1={vllm_final.get('F1')}"
        )
        print(f"计数器一致: {'是' if same_qid and same_counters else '否'}")
        if not same_counters:
            for key in COUNTER_KEYS:
                if hf.get(key) != vllm.get(key):
                    print(f"  {key}: HF={hf.get(key)}，vLLM={vllm.get(key)}")

    print(f"\n{'=' * 20} 汇总 {'=' * 20}")
    print(f"有效对比条数: {total}")
    print(f"中间结果完全一致: {exact_count}/{total}")
    print(f"中间结果忽略空白后一致: {normalized_count}/{total}")
    print(f"最终答案完全一致: {final_exact_count}/{total}")
    print(f"最终答案忽略空白后一致: {final_normalized_count}/{total}")
    print(f"最终答案按评测规则标准化后一致: {answer_normalized_count}/{total}")
    print(f"计数器一致: {counter_count}/{total}")


def main():
    args = parse_args()
    if args.sample <= 0:
        raise ValueError("--sample 必须大于 0")

    script_dir = Path(__file__).resolve().parent
    base_config_path = resolve_config(script_dir, args.config)
    with base_config_path.open("r", encoding="utf-8") as fin:
        base_config = json.load(fin)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_root = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else script_dir / "comparison_runs" / timestamp
    )
    hf_dir = run_root / "hf"
    vllm_dir = run_root / "vllm"
    hf_config = run_root / "hf_config.json"
    vllm_config = run_root / "vllm_config.json"
    write_run_config(base_config, hf_config, hf_dir, False, args.sample)
    write_run_config(base_config, vllm_config, vllm_dir, True, args.sample)

    print(f"基础配置：{base_config_path}")
    print(f"样本数量：{args.sample}（固定取前 {args.sample} 条，不打乱）")
    print("一致性模式：HF/vLLM 均使用贪心解码，评测抽取均使用 FP32 HF。")
    print("两个后端会在独立进程中依次运行，前一个退出后才加载后一个。")

    hf_rows, hf_final_rows = run_backend(
        script_dir, args.python, hf_config, hf_dir, "HuggingFace"
    )
    vllm_rows, vllm_final_rows = run_backend(
        script_dir, args.python, vllm_config, vllm_dir, "vLLM"
    )
    print_comparison(hf_rows, vllm_rows, hf_final_rows, vllm_final_rows)
    print(f"\n运行文件保存在：{run_root}")


if __name__ == "__main__":
    main()
