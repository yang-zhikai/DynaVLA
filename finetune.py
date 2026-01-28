"""
@desc: 基于 qwenvl 的机器人动作规划模型的训练脚本。
@time: 2024/11/14 17:02
@author: Yang Zhikai 
"""
import os 
import argparse
import deepspeed
import logging
import math
import random
import torch
import transformers

from torch.utils.tensorboard import SummaryWriter

from modeling_qwenvl3 import Qwen3VLConfig, Qwen3VLProcessor

from modeling_qwenvl3.modeling_qwen3_diffusion import Qwen3VLForConditionalGeneration
from functools import partial
from tqdm import tqdm


from datasets import TrainingDatasetAR as TrainingDataset
from datasets import data_collator_ar as data_collator
from datasets import convert_data_to_features


def get_parse():
    """添加参数。
    """
    parser = argparse.ArgumentParser()
    # 模型相关的参数。
    parser.add_argument("--model_name_or_path", required=True, type=str,help="模型名称或者保存路径。")
    parser.add_argument("--peft_model_name_or_path", type=str, default=None, help="Peft 模型的保存路径。")
    parser.add_argument("--freeze_llm",action="store_true",help="在不使用 Lora 训练时，训练过程中是否冻结 LLM 部分的参数。")
    parser.add_argument("--lora", action="store_true",help="是否使用 Lora 对 LLM 部分进行训练。")
    parser.add_argument("--lora_rank",type=int,default=8,help="LoRA 的秩。")
    parser.add_argument("--lora_dropout",type=float,default=0.1,help="LoRA 的 dropout 比例。")
    parser.add_argument("--num_images",type=int,default=2,help="LoRA 的 alpha 参数。")
    # 数据相关的参数。
    parser.add_argument("--data_path",type=str,required=True,help="数据集保存路径。")
    parser.add_argument("--max_seq_length",type=int,default=384,help="训练过程中文本的最大长度。")
    parser.add_argument("--processed_data_save_path",type=str,default=None,help="处理过的数据的保存路径。")
    # 混合动作解码器参数。
    parser.add_argument("--num_chunks", type=int, default=5, help="action chunk 的数量。")
    parser.add_argument("--num_dof", type=int, default=16, help="机械臂动作的自由度。")
    # 训练相关的参数。
    parser.add_argument("--loss_type", type=str, default="huber", help="训练过程中使用的损失函数类型。")
    parser.add_argument("--ramp_up_steps",type=int,default=30000,help="训练过程中噪声参数的变化步数。")
    parser.add_argument("--log_dir",type=str,default=None,help="tensorbord 日志文件的路径。")
    parser.add_argument("--learning_rate",type=float,default=1e-4,help="训练过程的最大学习率。")
    parser.add_argument("--gradient_accumulation_steps",type=int,default=24)
    parser.add_argument("--train_batch_size_per_device",type=int,default=8,required=True,help="每个设备上的训练批次大小")
    parser.add_argument("--warmup_steps",type=int,default=100,help="训练开始阶段学习率上升的步骤。")
    parser.add_argument("--weight_decay", type=float, default=0.1, help="权重衰减系数")
    parser.add_argument("--num_train_steps",type=int,default=100000,help="训练bu shu")
    parser.add_argument("--checkpoint_step",type=int,default=20000,help="保存模型的步数")  
    parser.add_argument("--output_dir",type=str,default=None,required=True,help="模型保存文件夹的路径")
    parser.add_argument("--local_rank",default=-1)
    parser.add_argument("--seed", default=42)
    args = parser.parse_args()
    return args


def load_models(args):
    # 加载模型。
    config = Qwen3VLConfig.from_pretrained(args.model_name_or_path)
    processer = Qwen3VLProcessor.from_pretrained(args.model_name_or_path)  
    
    config.action_dim = args.num_dof
    config.text_config.pad_token_id = processer.tokenizer.pad_token_id 
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.model_name_or_path, config=config)

    if args.lora:
        from peft import LoraConfig, PeftModelForCausalLM
        lora_config = LoraConfig(
            r=args.lora_rank,
            lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "k_proj","v_proj","o_proj", "up_proj", "down_proj"],
            modules_to_save=[
                            "action_head",
                            "action_tokens",
                            "patch_difference_calculator" 
                            ]
        )
        if args.peft_model_name_or_path is not None:
            peft_model = PeftModelForCausalLM.from_pretrained(model, args.peft_model_name_or_path, peft_config=lora_config, adapter_name="qwen_vla_lora", is_trainable=True)
        else:
            peft_model = PeftModelForCausalLM(model, peft_config=lora_config, adapter_name="qwen_vla_lora")
        peft_model.print_trainable_parameters()
        
        return peft_model, processer 
    return model, processer

    
def process_data(args):
    # 指令数据
    instruction_data = torch.load(args.data_path, weights_only=False)
    random.seed(args.seed)
    random.shuffle(instruction_data)
    features = convert_data_to_features(args, instruction_data)
    train_dataset = TrainingDataset(features)
    return train_dataset


def get_ds_config(args):
    return {
            "train_micro_batch_size_per_gpu": args.train_batch_size_per_device,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "bf16":{
                "enabled":True
            },
            # 设置优化器
            "optimizer": {
                "type": "Adam",
                # 使用 AdamW 优化器
                "adam_w_mode":True,
                "params": {
                    "lr": args.learning_rate,
                    "weight_decay": args.weight_decay
                }
            },
            # 设置学习率表
            "scheduler": {
      
                "type": "WarmupCosineLR", 
                "params": {
                    "warmup_min_ratio": 0.1 * args.learning_rate,
                    "warmup_num_steps": args.warmup_steps,
                    "total_num_steps": args.num_train_steps//args.gradient_accumulation_steps,
                    "cos_min_ratio": 0.0001,
                    "last_batch_iteration": -1
            }
            },
            "zero_optimization": {
                "stage": 1,
                # "offload_optimizer": {
                #     "device": "cpu"
                # },
                "allgather_partitions": True,
                "allgather_bucket_size": 5e8,
                "contiguous_gradients": True
            },
            "steps_per_print":1000,
            "gradient_clipping": 1.0
        }   


def get_scheduled_noise_params(current_step: int, ramp_up_steps: int, max_mu: float, max_sigma: float) -> tuple[float, float]:
    """
    根据当前训练步数，计算高斯噪声的均值和标准差。
    
    Args:
        current_step (int): 当前的训练步数 (从 0 开始)。
        ramp_up_steps (int): 噪声达到最大值所需的步数。
        max_mu (float): 噪声的最大均值。
        max_sigma (float): 噪声的最大标准差。
        
    Returns:
        tuple[float, float]: 当前步数对应的 (均值, 标准差)。
    """
    # 计算线性增长的比例因子，当超过 ramp_up_steps 时，因子为 1.0
    if ramp_up_steps == 0:
        return max_mu, max_sigma
    scale = min(1.0, float(current_step) / ramp_up_steps)
    
    # 根据比例因子计算当前的均值和标准差
    current_mu = max_mu * scale
    current_sigma = max_sigma * scale
    
    return current_mu, current_sigma


def main():
    args = get_parse()

    logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(filename)s - %(levelname)s: %(message)s')
    transformers.logging.set_verbosity_error()

    # tensorboard 日志地址
    writer = SummaryWriter(log_dir=args.log_dir)
    # 设置全局随机种子
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.enabled = True

    if args.local_rank == 0 :
        logging.info("初始化模型和处理器...")
    # 加载模型的图片处理器。
    model, processor = load_models(args=args)

    if args.local_rank == 0 :
        logging.info("处理训练数据和验证数据...")
    train_dataset = process_data(args)

    # 冻结不被训练的参数    
    model_parameters = list(model.named_parameters())
    
    # 需要被优化的参数组。
    optimizer_grouped_parameters = [
        {
            "params": [p for n,p in model_parameters if p.requires_grad],
            "weight_decay": args.weight_decay
        }
    ]

    # deepspeed config
    ds_config = get_ds_config(args)

    engine, optimizer, trian_dataloader, lr_scheduler = deepspeed.initialize(
        model=model,
        training_data = train_dataset,
        model_parameters=optimizer_grouped_parameters,
        collate_fn=partial(data_collator, processor=processor),
        config=ds_config
    )

    if args.local_rank == 0:
        logging.info("开始训练...")
        logging.info("training_steps:{}".format(args.num_train_steps))
        logging.info("train_data_size:{}".format(len(train_dataset)))

    global_step = 0
    process_bar = tqdm(total=args.num_train_steps,desc=f"Training", ascii=False, ncols=120)
    engine.train()
    trian_dataloader = iter(trian_dataloader)
    
    loss_num_summary = 0.0
    loss_generate_summary = 0.0

    while global_step < args.num_train_steps:

        try:
            batch=next(trian_dataloader)
        except StopIteration:
            trian_dataloader = iter(trian_dataloader)
            batch=next(trian_dataloader)
        
        
        batch = {k:v.to("cuda") for k,v in batch.items()}
        model_output = engine(**batch)
        loss = model_output.loss
        loss_num_summary += loss.item()

        # 每100步打印一次损失值。
        if global_step % 100 == 0:
            writer.add_scalar("loss_num/train", loss_num_summary/100, global_step)
            loss_num_summary = 0.0
        

        engine.backward(loss)
        engine.step()

        process_bar.set_postfix(loss_num=loss.item())
        process_bar.update(1)
        global_step += 1
        torch.cuda.empty_cache()
        if isinstance(args.checkpoint_step, int) and global_step % args.checkpoint_step == 0:
            prefix = f"step_{global_step}"
            if args.lora:
                # 保存 lora 的权重
                logging.info("保存 lora 的权重...")
                prefix = prefix+"/lora"
                engine.module.save_pretrained(
                    os.path.join(args.output_dir, prefix),
                    is_main_process=True,
                    safe_serialization=True
                    
                )
            else:
                engine.module.save_pretrained(
                    os.path.join(args.output_dir, prefix),
                    max_shard_size="7GB",
                    is_main_process=True,
                    safe_serialization=True
                )

if __name__ == "__main__":

    if torch.cuda.is_available():
        # 获取当前可见的第一个 GPU 的计算能力
        major, minor = torch.cuda.get_device_capability(0)
        
        # 将其格式化为 PyTorch 需要的 "major.minor" 格式
        arch_list = f"{major}.{minor}"
        
        # 设置环境变量
        os.environ['TORCH_CUDA_ARCH_LIST'] = arch_list
        
        print(f"PyTorch CUDA Arch List is set to: {arch_list}")

    main()