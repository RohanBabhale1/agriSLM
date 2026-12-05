# Run as: NCCL_P2P_DISABLE=1 torchrun --nproc_per_node 2 train_epoch2.py
#
# Continues training from the epoch-1 LoRA adapter. One process per GPU (DDP).
# Each rank loads its own full copy of the model onto its own GPU using
# device_map={"": local_rank}. This is NOT model sharding (that would be
# device_map="auto"/"balanced"); it just pins each rank to the GPU torchrun gave it.

import os

from unsloth import FastLanguageModel   # import unsloth first, before other ML imports
import torch
from datasets import load_dataset
from unsloth.chat_templates import get_chat_template, train_on_responses_only
from trl import SFTTrainer, SFTConfig

local_rank = int(os.environ.get("LOCAL_RANK", 0))
torch.cuda.set_device(local_rank)

ADAPTER_DIR = "/kaggle/working/qwen3_4b_agri_lora"          # epoch-1 adapter (read only)
LORA_SAVE_DIR = "/kaggle/working/qwen3_4b_agri_lora_epoch2"  # NEW folder, don't overwrite epoch 1
assert ADAPTER_DIR.rstrip("/") != LORA_SAVE_DIR.rstrip("/"), "Save dir must differ from adapter dir"

DATA_FILE = "mini_train.parquet"          # verify this matches the filename gdown actually saved
CHAT_TEMPLATE = "qwen-2.5"                # Qwen3 uses the same ChatML-style template
MAX_SEQ_LENGTH = 2048
OUTPUT_DIR = "outputs_epoch2"

SYSTEM_PROMPT = (
    "You are an agricultural extension assistant helping farmers in Kenya "
    "with practical, region-specific farming advice."
)

# Loads the base model named in adapter_config.json and attaches your adapter as trainable.
# Do NOT call FastLanguageModel.get_peft_model() afterwards.
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=ADAPTER_DIR,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,              # T4: Unsloth picks fp16
    load_in_4bit=True,
    device_map={"": local_rank},
)

tokenizer = get_chat_template(tokenizer, chat_template=CHAT_TEMPLATE)

dataset = load_dataset("parquet", data_files=DATA_FILE, split="train")


def to_chatml(example):
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": example["question"]},
            {"role": "assistant", "content": example["answer"]},
        ]
    }


dataset = dataset.map(to_chatml)


def formatting_prompts_func(examples):
    texts = [
        tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=False)
        for convo in examples["messages"]
    ]
    return {"text": texts}


dataset = dataset.map(formatting_prompts_func, batched=True)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LENGTH,
    dataset_num_proc=2,
    packing=False,
    args=SFTConfig(
        per_device_train_batch_size=8,
        gradient_accumulation_steps=4,      # effective batch = 8 x 4 x 2 GPUs = 64
        warmup_steps=10,                    # slightly longer: the optimizer state is fresh
        num_train_epochs=1,                 # this is epoch 2 overall
        learning_rate=1e-4,                 # lowered from 2e-4 for a resumed run
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=1,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=42,                            # different seed so the data order differs from epoch 1
        output_dir=OUTPUT_DIR,
        save_strategy="epoch",
        save_total_limit=1,
        report_to="none",
        ddp_find_unused_parameters=False,
    ),
)

trainer = train_on_responses_only(
    trainer,
    instruction_part="<|im_start|>user\n",
    response_part="<|im_start|>assistant\n",
)

trainer_stats = trainer.train()

# Only rank 0 writes the final adapter, otherwise both processes race on the same files.
if int(os.environ.get("RANK", "0")) == 0:
    model.save_pretrained(LORA_SAVE_DIR)
    tokenizer.save_pretrained(LORA_SAVE_DIR)
    print(trainer_stats)
