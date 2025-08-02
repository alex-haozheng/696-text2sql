import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig
from trl import DPOTrainer, DPOConfig
from datasets import load_dataset
from peft import PeftModel
import os
import argparse

os.environ["WANDB_DISABLED"] = "true"
import numpy as np
np.float_ = np.float64

if __name__ == "__main__":
    args_parser = argparse.ArgumentParser()
    args_parser.add_argument("--output_dir", type=str, required=True)
    args_parser.add_argument("--base_model_path", type=str, required=True)
    args_parser.add_argument("--peft_model_path", type=str, required=True)
    args_parser.add_argument("--dataset_path", type=str, required=True)
    args_parser.add_argument("--lr", type=float, required=True)
    args_parser.add_argument("--beta", type=float, required=True)
    args = args_parser.parse_args()
    
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
        
    # Define model and dataset paths
    base_model_path = args.base_model_path
    peft_model_path = args.peft_model_path
    dataset_path = args.dataset_path
    output_dir = args.output_dir

    # NOTE: Instantiating base-model and peft-model
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        device_map="auto",
        torch_dtype=torch.float16
    )

    # Step 2: Load PEFT (LoRA) adapter
    peft_model = PeftModel.from_pretrained(base_model, peft_model_path)
    peft_model.gradient_checkpointing_enable()

    # Step 3: Merge LoRA weights into the base model
    # merged_model = peft_model.merge_and_unload()

    # Load reference model
    ref_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.float16,
        device_map="auto"
    )

    # Load and preprocess dataset
    dataset = load_dataset("json", data_files=dataset_path)["train"]

    # Limit the dataset to 750 examples
    # dataset = dataset.select(range(5000))

    def preprocess(example):
        return {
            "prompt": example["messages"]["content"],
            "chosen": example["chosen"]["content"],
            "rejected": example["rejected"]["content"]
        }

    dataset = dataset.map(preprocess, num_proc=8)

    # Apply PEFT configuration
    peft_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
    )

    dpo_config = DPOConfig(
        beta=args.beta,
        max_prompt_length=3783,
        max_length=2048,
        per_device_train_batch_size=2,
        learning_rate=args.lr,
        output_dir=output_dir,
        gradient_accumulation_steps=16,
        max_steps=2000,
        logging_steps=5,
        save_steps=100,
        dataloader_num_workers=8,
        bf16=True,
    )

    # Initialize DPOTrainer (correct way)
    trainer = DPOTrainer(
        model=peft_model,
        ref_model=None,
        args=dpo_config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    # --- Check for existing checkpoints ---
    resume_from_checkpoint = None
    if os.path.isdir(output_dir):
        checkpoints = [d for d in os.listdir(output_dir) if d.startswith("checkpoint-") and os.path.isdir(os.path.join(output_dir, d))]
        if checkpoints:
            # Sort checkpoints by step number (assuming format "checkpoint-STEP")
            latest_checkpoint = max(checkpoints, key=lambda x: int(x.split('-')[-1]))
            resume_from_checkpoint = os.path.join(output_dir, latest_checkpoint)
            print(f"Found checkpoint. Resuming training from: {resume_from_checkpoint}")
        else:
            print("No checkpoint found. Starting training from scratch.")
    else:
        os.makedirs(output_dir, exist_ok=True) # Ensure output_dir exists
        print(f"Output directory {output_dir} created. Starting training from scratch.")

    print('resume_from_checkpoint:', resume_from_checkpoint)
    # Start training
    if resume_from_checkpoint:
        trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    else:
        trainer.train()

    # Save the fine-tuned model
    # The trainer already saves the model at specified save_steps and at the end of training
    # in the output_dir. If you want an additional save or a specific naming, you can do:
    final_model_path = os.path.join(output_dir, "final_model")
    trainer.model.save_pretrained(final_model_path)
    tokenizer.save_pretrained(final_model_path)
    print(f"Final model saved to {final_model_path}")