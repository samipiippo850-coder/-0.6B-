---
library_name: peft
license: other
base_model: C:/Users/13155/Desktop/LlamaFactory-main/LlamaFactory-main/models/Qwen/Qwen2___5-0___5B-Instruct
tags:
- base_model:adapter:C:/Users/13155/Desktop/LlamaFactory-main/LlamaFactory-main/models/Qwen/Qwen2___5-0___5B-Instruct
- llama-factory
- lora
- transformers
pipeline_tag: text-generation
model-index:
- name: qwen_trade_cls_lora
  results: []
---

<!-- This model card has been generated automatically according to the information the Trainer had access to. You
should probably proofread and complete it, then remove this comment. -->

# qwen_trade_cls_lora

This model is a fine-tuned version of [C:/Users/13155/Desktop/LlamaFactory-main/LlamaFactory-main/models/Qwen/Qwen2___5-0___5B-Instruct](https://huggingface.co/C:/Users/13155/Desktop/LlamaFactory-main/LlamaFactory-main/models/Qwen/Qwen2___5-0___5B-Instruct) on the trade_fixed_label_classification dataset.
It achieves the following results on the evaluation set:
- Loss: 0.2342

## Model description

More information needed

## Intended uses & limitations

More information needed

## Training and evaluation data

More information needed

## Training procedure

### Training hyperparameters

The following hyperparameters were used during training:
- learning_rate: 0.0001
- train_batch_size: 1
- eval_batch_size: 1
- seed: 42
- gradient_accumulation_steps: 4
- total_train_batch_size: 4
- optimizer: Use OptimizerNames.ADAMW_TORCH_FUSED with betas=(0.9,0.999) and epsilon=1e-08 and optimizer_args=No additional optimizer arguments
- lr_scheduler_type: cosine
- lr_scheduler_warmup_steps: 0.05
- num_epochs: 1.0

### Training results



### Framework versions

- PEFT 0.18.1
- Transformers 5.2.0
- Pytorch 2.10.0+cpu
- Datasets 4.0.0
- Tokenizers 0.22.2