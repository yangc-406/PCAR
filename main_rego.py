"""
断点续跑脚本 main_rego.py
从指定的结果目录读取配置和已完成的进度，继续执行未完成的推理任务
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
    parser = argparse.ArgumentParser(description="断点续跑脚本")
    parser.add_argument("--dir", type=str, required=True, 
                       help="已完成的结果目录路径，例如: ./result/0_1")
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


def get_completed_qids(output_dir):
    """
    读取 output.txt 获取已完成的 qid 集合
    注意：prediction 为 "OOM" 的条目视为未完成，不加入 completed 集合
    
    Returns:
        completed: 已完成的 qid 集合（不含 OOM）
        oom_qids: OOM 占位的 qid 集合
        total_count: output.txt 中的总条目数
    """
    completed = set()
    oom_qids = set()
    output_file = os.path.join(output_dir, "output.txt")
    
    if os.path.exists(output_file):
        with open(output_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        entry = json.loads(line)
                        if "qid" in entry:
                            if entry.get("prediction") == "OOM":
                                oom_qids.add(entry["qid"])
                            else:
                                completed.add(entry["qid"])
                    except json.JSONDecodeError as e:
                        logger.warning(f"解析 output.txt 行时出错: {e}")
    
    return completed, oom_qids, len(completed) + len(oom_qids)


def replace_oom_in_output(output_dir, qid, new_entry):
    """
    就地替换 output.txt 中指定 qid 的 OOM 占位行
    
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
                if entry.get("qid") == qid and entry.get("prediction") == "OOM":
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
    
    # 获取已完成的 qid 集合（OOM 条目不算完成）
    completed_qids, oom_qids, total_in_file = get_completed_qids(args.output_dir)
    logger.info(f"已完成的样本数量: {len(completed_qids)}")
    if oom_qids:
        logger.info(f"之前 OOM 的样本数量: {len(oom_qids)}（将尝试重跑）")
    
    output_path = os.path.join(args.output_dir, "output.txt")
    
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
    
    # 计算需要处理的样本（不在 completed 中的，包括 OOM 和全新的）
    total_samples = len(data)
    new_count = 0  # 全新样本（不在 output.txt 中）
    for i in range(total_samples):
        qid = data[i]["qid"]
        if qid not in completed_qids and qid not in oom_qids:
            new_count += 1
    
    logger.info(f"总样本数: {total_samples}")
    logger.info(f"需要重跑的 OOM 样本数: {len(oom_qids)}")
    logger.info(f"全新待处理样本数: {new_count}")
    
    if len(oom_qids) == 0 and new_count == 0:
        logger.info("所有样本已完成，无需继续处理")
        return
    
    # 加载模型
    model = ETC(args)
    
    # ========== 第一阶段：重跑 OOM 样本，就地替换 ==========
    if oom_qids:
        logger.info("=" * 50)
        logger.info("第一阶段：重跑之前 OOM 的样本")
        oom_success = 0
        oom_skip = 0
        
        for i in tqdm(range(len(data)), desc="重跑OOM"):
            entry = data[i]
            qid = entry["qid"]
            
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
                if replace_oom_in_output(args.output_dir, qid, ret):
                    oom_success += 1
                    logger.info(f"成功重跑 qid={qid}，已替换占位行")
                else:
                    logger.warning(f"qid={qid} 在 output.txt 中未找到占位行")
                    
            except OOMError as e:
                logger.warning(f"qid={qid} 重跑仍然 OOM，跳过保留占位行")
                oom_skip += 1
        
        logger.info(f"OOM 重跑完成：成功 {oom_success} 个，跳过 {oom_skip} 个")
    
    # ========== 第二阶段：处理全新样本，追加写入 ==========
    if new_count > 0:
        logger.info("=" * 50)
        logger.info("第二阶段：处理全新样本")
        
        # OOM 记录文件
        oom_file_path = os.path.join(args.output_dir, "OOM_id.txt")
        oom_file = open(oom_file_path, "a", encoding="utf-8")
        output_file = open(output_path, "a", encoding="utf-8")
        
        processed_count = 0
        new_oom_count = 0
        
        for i in tqdm(range(len(data)), desc="推理进度"):
            entry = data[i]
            qid = entry["qid"]
            
            # 跳过已完成和 OOM 的样本（OOM 在第一阶段已处理）
            if qid in completed_qids or qid in oom_qids:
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
            except OOMError as e:
                logger.warning(f"OOM for qid={qid}, writing placeholder")
                ret = {"qid": qid, "prediction": "OOM"}
                oom_file.write(f"{qid}\n")
                oom_file.flush()
                new_oom_count += 1
            
            output_file.write(json.dumps(ret) + "\n")
            output_file.flush()
            processed_count += 1
        
        output_file.close()
        oom_file.close()
        logger.info(f"新样本处理完成：{processed_count} 个，其中 OOM {new_oom_count} 个")
    
    logger.info("断点续跑全部完成")


if __name__ == "__main__":
    with torch.no_grad():
        main()
