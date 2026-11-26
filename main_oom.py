"""
OOM 样本补跑脚本 main_oom.py
读取 OOM_id.txt 中记录的失败 qid，重新推理并替换 output.txt 中的占位行

用法:
    python main_oom.py --dir ./result/0_1
"""

import os
import json
import argparse
from tqdm import tqdm
from copy import copy
import logging
from data import StrategyQA, WikiMultiHopQA, HotpotQA, IIRC, BIOASQ, PubmedQA
from generate import *

logging.basicConfig(level=logging.INFO) 
logger = logging.getLogger(__name__)


def get_args():
    """
    解析命令行参数，从指定目录读取配置
    """
    parser = argparse.ArgumentParser(description="OOM 样本补跑脚本")
    parser.add_argument("--dir", type=str, required=True, 
                       help="结果目录路径，例如: ./result/0_1")
    cli_args = parser.parse_args()
    
    # 从目录读取 config.json
    config_path = os.path.join(cli_args.dir, "config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    with open(config_path, "r") as f:
        args = json.load(f)
    
    args = argparse.Namespace(**args)
    # 覆盖输出目录为指定目录
    args.output_dir = cli_args.dir
    args.config_path = config_path
    
    if "shuffle" not in args.__dict__:
        args.shuffle = False
    if "use_counter" not in args.__dict__:
        args.use_counter = True
    
    return args


def get_oom_qids(output_dir):
    """
    读取 OOM_id.txt 获取需要补跑的 qid 集合
    
    Returns:
        set: 需要补跑的 qid 集合
    """
    oom_qids = set()
    oom_file = os.path.join(output_dir, "OOM_id.txt")
    
    if os.path.exists(oom_file):
        with open(oom_file, "r", encoding="utf-8") as f:
            for line in f:
                qid = line.strip()
                if qid:
                    oom_qids.add(qid)
    
    return oom_qids


def replace_in_output(output_dir, qid, new_entry):
    """
    替换 output.txt 中指定 qid 的占位行
    
    Args:
        output_dir: 结果目录
        qid: 要替换的 qid
        new_entry: 新的结果字典
    
    Returns:
        bool: 是否成功替换
    """
    output_path = os.path.join(output_dir, "output.txt")
    lines = []
    replaced = False
    
    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                lines.append(line)
                continue
            try:
                entry = json.loads(stripped)
                if entry.get("qid") == qid:
                    lines.append(json.dumps(new_entry) + "\n")
                    replaced = True
                else:
                    lines.append(line)
            except json.JSONDecodeError:
                lines.append(line)
    
    if replaced:
        with open(output_path, "w", encoding="utf-8") as f:
            f.writelines(lines)
    
    return replaced


def main():
    args = get_args()
    logger.info(f"配置信息: {args}")
    logger.info(f"结果目录: {args.output_dir}")
    
    # 获取需要补跑的 OOM qid 集合
    oom_qids = get_oom_qids(args.output_dir)
    
    if not oom_qids:
        logger.info("没有 OOM 样本需要补跑")
        return
    
    logger.info(f"需要补跑的 OOM 样本数: {len(oom_qids)}")
    for qid in oom_qids:
        logger.info(f"  待补跑 qid: {qid}")
    
    # 加载数据集
    if args.dataset == "strategyqa":
        data = StrategyQA(args.data_path)
    elif args.dataset == "2wikimultihopqa":
        data = WikiMultiHopQA(args.data_path)
    elif args.dataset == "hotpotqa":
        data = HotpotQA(args.data_path)
    elif args.dataset == "iirc":
        data = IIRC(args.data_path)
    elif args.dataset == "bioasq_7b_yesno":
        data = BIOASQ(args.data_path)
    elif args.dataset == "pubmedQA":
        data = PubmedQA(args.data_path)
    else:
        raise NotImplementedError(f"不支持的数据集: {args.dataset}")
    
    data.format(fewshot=args.fewshot)
    data = data.dataset
    
    if args.shuffle:
        data = data.shuffle()
    if args.sample != -1:
        samples = min(len(data), args.sample)
        data = data.select(range(samples))
    
    # 加载模型
    model = ETC(args)
    
    logger.info("开始补跑 OOM 样本")
    success_count = 0
    still_oom = []
    
    for i in tqdm(range(len(data)), desc="补跑进度"):
        entry = data[i]
        qid = entry["qid"]
        
        # 只处理 OOM 样本
        if qid not in oom_qids:
            continue
        
        try:
            last_counter = copy(model.counter)
            pred = model.inference(entry["question"], entry["demo"], entry["case"])
            pred = pred.strip()
            
            ret = {
                "qid": qid,
                "prediction": pred,
            }
            
            if args.use_counter:
                ret.update(model.counter.calc(last_counter))
            
            # 就地替换 output.txt 中的占位行
            if replace_in_output(args.output_dir, qid, ret):
                success_count += 1
                logger.info(f"成功补跑 qid={qid}")
            else:
                logger.warning(f"qid={qid} 在 output.txt 中未找到占位行，追加写入")
                # 如果 output.txt 中没有占位行，则追加
                with open(os.path.join(args.output_dir, "output.txt"), "a", encoding="utf-8") as f:
                    f.write(json.dumps(ret) + "\n")
                success_count += 1
                
        except OOMError as e:
            logger.warning(f"qid={qid} 补跑仍然 OOM")
            still_oom.append(qid)
    
    # 更新 OOM_id.txt
    oom_file_path = os.path.join(args.output_dir, "OOM_id.txt")
    if still_oom:
        # 只保留仍然失败的 qid
        with open(oom_file_path, "w", encoding="utf-8") as f:
            for qid in still_oom:
                f.write(f"{qid}\n")
        logger.info(f"仍有 {len(still_oom)} 个样本 OOM，已更新 OOM_id.txt")
    else:
        # 全部成功，删除 OOM_id.txt
        if os.path.exists(oom_file_path):
            os.remove(oom_file_path)
        logger.info("所有 OOM 样本补跑成功，已删除 OOM_id.txt")
    
    logger.info(f"补跑完成：成功 {success_count} 个，仍 OOM {len(still_oom)} 个")


if __name__ == "__main__":
    with torch.no_grad():
        main()
