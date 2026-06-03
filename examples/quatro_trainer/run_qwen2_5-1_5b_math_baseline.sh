set -x

export WANDB_API_KEY="WANDB_API_KEY"

HOME=/home/work/LLM-PO

unset ROCR_VISIBLE_DEVICES
unset HIP_VISIBLE_DEVICES

model_name=Qwen/Qwen2.5-Math-1.5B

math_train_path=$HOME/data/math/train.parquet
aime24_test_path=$HOME/data/aime24/test.parquet
aime25_test_path=$HOME/data/aime25/test.parquet
amc23_test_path=$HOME/data/amc23/test.parquet
math500_test_path=$HOME/data/math500/test.parquet
math_test_path=$HOME/data/math/test.parquet
minervamath_test_path=$HOME/data/minervamath/test.parquet
olympiadbench_test_path=$HOME/data/olympiadbench/test.parquet

train_files="['$math_train_path']"
test_files="['$aime24_test_path', '$aime25_test_path', '$amc23_test_path', '$math500_test_path', '$math_test_path', '$minervamath_test_path', '$olympiadbench_test_path']"

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="$train_files" \
    data.val_files="$test_files" \
    data.train_batch_size=256 \
    data.max_prompt_length=512 \
    data.max_response_length=1024 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=$model_name \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.policy_loss.loss_mode="gspo" \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name='Qwen2_5_grpo_math_h200' \
    trainer.experiment_name='qwen2_5-1_5b_math_gSpo' \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.save_freq=10 \
    trainer.test_freq=5 \
    trainer.total_epochs=30 $@  > './log/1029_qwen2_5_math_gSpo.log' 2>&1