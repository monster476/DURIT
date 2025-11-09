CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 -m verl.trainer.fsdp_align_trainer \
    data.train_files=xxx/verl/codebook/data/durit2_qwen15b_data/align_data_stage2/train.parquet \
    data.val_files=xxx/verl/codebook/data/durit2_qwen15b_data/align_data_stage2/test.parquet \
		data.max_length=2536 \
    data.micro_batch_size_per_gpu=2 \
    model.partial_pretrain=xxx \
    teacher_model.partial_pretrain=xxx \
    trainer.default_hdfs_dir=hdfs://user/verl/experiments/gsm8k/Llama3.2-1B-Instruct/ \
    trainer.project_name=gsm8k-codebook-kd \
    trainer.experiment_name=gsm8k-codebook-kd-llama3.2-1b-instruct \
    trainer.default_local_dir=xxx \
    trainer.total_epochs=1 \
    trainer.logger=['console','tensorboard']