"""
Checkpoint evaluation with pass@k and avg@k metrics.
Workflow:
1. Convert FSDP checkpoint to HuggingFace format (if needed)
2. Generate responses using vLLM directly
3. Compute pass@k and avg@k metrics
"""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import ray
import torch
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams

from verl.trainer.ppo.reward import get_custom_reward_fn


def convert_fsdp_to_hf(fsdp_path, output_path, base_model_name, world_size):
    """Convert FSDP checkpoint to HuggingFace format"""
    print(f"Converting FSDP checkpoint to HuggingFace format...")
    print(f"  FSDP path: {fsdp_path}")
    print(f"  Output path: {output_path}")
    print(f"  Base model: {base_model_name}")
    
    if os.path.exists(output_path) and os.path.exists(f"{output_path}/config.json"):
        print(f"HuggingFace checkpoint already exists at {output_path}, skipping conversion")
        return output_path
    
    state_dict = defaultdict(list)
    
    # Load FSDP shards
    for rank in range(world_size):
        filepath = f"{fsdp_path}/model_world_size_{world_size}_rank_{rank}.pt"
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"FSDP checkpoint not found: {filepath}")
        
        print(f"  Loading rank {rank}: {filepath}")
        checkpoint = torch.load(filepath, map_location="cpu")
        
        for key, value in checkpoint.items():
            # Handle FSDP DTensor/ShardedTensor
            if hasattr(value, "to_local"):
                v = value.to_local()
            else:
                v = value
            state_dict[key].append(v)
    
    # Concatenate shards
    print("  Concatenating shards...")
    for key in state_dict:
        state_dict[key] = torch.cat(state_dict[key], dim=0)
    
    # Load model and save
    print(f"  Loading config from {base_model_name}")
    config = AutoConfig.from_pretrained(base_model_name)
    model = AutoModelForCausalLM.from_config(config)
    
    print("  Loading state dict...")
    model.load_state_dict(state_dict)
    
    print(f"  Saving to {output_path}")
    os.makedirs(output_path, exist_ok=True)
    model.save_pretrained(output_path, max_shard_size="10GB")
    
    # Copy tokenizer
    print("  Copying tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    tokenizer.save_pretrained(output_path)
    
    print("  Conversion complete!")
    return output_path


def pass_at_k_estimator(n: int, c: int, k: int) -> float:
    """Unbiased estimator for pass@k: 1 - C(n-c,k)/C(n,k)"""
    # (1) No correct completions → always fail
    if c == 0:
        return 0.0

    # (2) If we sample more than n, equivalent to checking all samples
    if n <= k:
        return 1.0

    # (3) Otherwise unbiased estimator via stable product form
    return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))


def avg_at_k(correct_flags: list, k: int) -> float:
    """Average correctness in top-k samples"""
    topk = correct_flags[:k] if len(correct_flags) >= k else correct_flags
    return np.mean(topk) if topk else 0.0


@ray.remote
def evaluate_single_item(reward_fn, data_source, responses, ground_truth):
    """Evaluate one problem: return number of correct among n samples"""
    score_lst = [reward_fn(data_source, r, ground_truth) for r in responses]
    correct_count = sum(score_lst)
    return data_source, correct_count


def generate_responses_vllm(model_path, prompts, num_samples, temperature, top_p, max_tokens, tensor_parallel_size, batch_size=None):
    """Generate responses using vLLM directly"""
    print(f"Initializing vLLM with model: {model_path}")
    print(f"  Tensor parallel size: {tensor_parallel_size}")
    print(f"  Num samples per prompt: {num_samples}")
    
    llm = LLM(
        model=model_path,
        tensor_parallel_size=tensor_parallel_size,
        dtype="bfloat16",
        gpu_memory_utilization=0.9,
        max_model_len=2048,
        enforce_eager=True,
        # vLLM batching configuration
        max_num_seqs=batch_size if batch_size else 256,  # maximum concurrent sequences
        max_num_batched_tokens=None,  # automatic if None
    )
    
    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        n=num_samples,
    )
    
    print(f"Generating {len(prompts)} prompts with {num_samples} samples each...")
    
    # Option 1: let vLLM batch internally (single call)
    if batch_size is None or batch_size >= len(prompts):
        outputs = llm.generate(prompts, sampling_params)
        all_responses = []
        for output in outputs:
            responses = [o.text for o in output.outputs]
            all_responses.append(responses)
    else:
        # Option 2: manual batching for large prompt lists
        all_responses = []
        for i in tqdm(range(0, len(prompts), batch_size), desc="Batch generation"):
            batch_prompts = prompts[i:i+batch_size]
            batch_outputs = llm.generate(batch_prompts, sampling_params)
            for output in batch_outputs:
                responses = [o.text for o in output.outputs]
                all_responses.append(responses)
    
    return all_responses


def run_generation(model_path, dataset_path, output_path, num_samples, temperature, top_p, max_tokens, tensor_parallel_size, batch_size=None):
    """Generate responses for a dataset"""
    print(f"\nGenerating responses for {dataset_path}")

    # Load dataset
    df = pd.read_parquet(dataset_path)

    # Extract prompts based on actual column structure
    if 'prompt' in df.columns:
        prompts_raw = df['prompt']
    elif 'input' in df.columns:
        prompts_raw = df['input']
    elif 'question' in df.columns:
        prompts_raw = df['question']
    else:
        raise ValueError(f"No prompt column found. Available columns: {df.columns.tolist()}")
    
    # Check the first prompt format and convert to a list of strings
    first_prompt = prompts_raw.iloc[0]
    prompts = []
    if isinstance(first_prompt, str):
        prompts = prompts_raw.tolist()
    elif isinstance(first_prompt, np.ndarray) or isinstance(first_prompt, list):
        for p in prompts_raw:
            if isinstance(p, (list, np.ndarray)):
                messages = []
                for msg in p:
                    if isinstance(msg, dict):
                        messages.append(msg.get('content', ''))
                    else:
                        messages.append(str(msg))
                prompts.append('\n'.join(messages))
            else:
                prompts.append(str(p))
    elif isinstance(first_prompt, dict):
        for p in prompts_raw:
            if isinstance(p, dict):
                prompts.append(p.get('content') or p.get('text') or str(p))
            else:
                prompts.append(str(p))
    else:
        prompts = [str(p) for p in prompts_raw]
    
    print(f"\nLoaded {len(prompts)} prompts")
    print(f"First prompt after processing (first 200 chars): {prompts[0][:200]}...")
    
    # Generate responses
    all_responses = generate_responses_vllm(
        model_path, prompts, num_samples, temperature, top_p, max_tokens, tensor_parallel_size, batch_size
    )
    
    # Add responses to dataframe and save
    df['responses'] = all_responses
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_parquet(output_path)
    print(f"Saved results to {output_path}")


def evaluate_dataset(exp_name, dataset_name, num_samples, ks, reward_config):
    """Evaluate generated responses for one dataset"""
    parquet_path = f"generations/{exp_name}/{dataset_name}.parquet"
    if not os.path.exists(parquet_path):
        raise FileNotFoundError(f"Generation file not found: {parquet_path}")

    dataset = pd.read_parquet(parquet_path)
    responses_col = dataset["responses"]
    data_sources = dataset["data_source"]
    
    # Extract ground truth based on dataset type
    if data_sources.iloc[0] in [
        "math-ai/amc23",
        "math-ai/aime24",
        "math-ai/aime25",
        "lighteval/MATH",
        "DigitalLearningGmbH/MATH-lighteval",
        "math-ai/olympiadbench",
        "math-ai/minervamath",
    ]:
        ground_truths = [item["ground_truth"] for item in dataset["reward_model"]]
    else:
        ground_truths = dataset["answer"]

    # Use default compute_score function from verl
    from verl.utils.reward_score import default_compute_score

    compute_score = default_compute_score

    # Evaluate all items in parallel
    total = len(dataset)
    for i in range(3):
        print(f"Sample {i}:")
        print(f"  Data source: {data_sources.iloc[i]}")
        print(f"  Ground truth: {ground_truths[i]}")
        print(f"  Responses: {responses_col.iloc[i][:3]}")  # Show first 3 responses
    remote_tasks = [
        evaluate_single_item.remote(compute_score, data_sources.iloc[i], responses_col.iloc[i], ground_truths[i])
        for i in range(total)
    ]

    # Collect results
    correct_counts = []
    with tqdm(total=total, desc=f"Evaluating {dataset_name}") as pbar:
        while remote_tasks:
            done_ids, remote_tasks = ray.wait(remote_tasks)
            for result_id in done_ids:
                _, c = ray.get(result_id)
                correct_counts.append(c)
                pbar.update(1)

    # Compute metrics
    results = {}
    for k in ks:
        # 1. pass@k (unbiased estimator)
        pass_k_scores = [pass_at_k_estimator(num_samples, c, k) for c in correct_counts]
        results[f"pass@{k}"] = np.mean(pass_k_scores)
        
        # 2. avg@k (average of top-k)
        avg_k_scores = [min(c, k) / k for c in correct_counts]
        results[f"avg@{k}"] = np.mean(avg_k_scores)
        
    # 3. mean@k (wandb-style validation)
    # mean correctness across all samples (independent of k)
    mean_k_scores = [c / num_samples for c in correct_counts]
    results[f"mean@1"] = np.mean(mean_k_scores)

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate checkpoint with pass@k and avg@k")
    parser.add_argument("--exp_name", required=True, help="Experiment name")
    parser.add_argument("--checkpoint_path", required=True, help="Path to FSDP checkpoint (actor dir)")
    parser.add_argument("--base_model", required=True, help="Base model name for config/tokenizer")
    parser.add_argument("--world_size", type=int, default=2, help="FSDP world size")
    parser.add_argument("--hf_output", default=None, help="HuggingFace output path (default: checkpoint_path-hf)")
    parser.add_argument("--skip_convert", action="store_true", help="Skip FSDP->HF conversion")
    parser.add_argument("--datasets", nargs="+", required=True, help="Dataset names to evaluate")
    parser.add_argument("--data_dir", default="/home/work/LLM-PO/data", help="Base data directory")
    parser.add_argument("--num_samples", type=int, default=64, help="Number of samples per prompt")
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 5, 10, 20, 50], help="k values for pass@k")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature")
    parser.add_argument("--top_p", type=float, default=0.95, help="Nucleus sampling top_p")
    parser.add_argument("--max_tokens", type=int, default=1024, help="Max tokens to generate")
    parser.add_argument("--tensor_parallel_size", type=int, default=1, help="Tensor parallel size for vLLM")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size for generation (None=auto)")
    parser.add_argument("--max_num_seqs", type=int, default=256, help="Max number of sequences in vLLM engine")
    parser.add_argument("--skip_generation", action="store_true", help="Skip generation if files exist")
    parser.add_argument("--output", default=None, help="Output JSON file")
    parser.add_argument("--ray_cpus", type=int, default=16, help="Ray CPU count")
    
    args = parser.parse_args()

    print("="*60)
    print("Configuration:")
    for arg, value in vars(args).items():
        print(f"  {arg}: {value}")
    print("="*60)

    # Convert checkpoint path to absolute path
    args.checkpoint_path = os.path.abspath(args.checkpoint_path)
    
    # Convert FSDP checkpoint to HuggingFace format
    if args.hf_output is None:
        args.hf_output = f"{args.checkpoint_path}-hf"
    
    args.hf_output = os.path.abspath(args.hf_output)
    
    if not args.skip_convert:
        hf_model_path = convert_fsdp_to_hf(
            args.checkpoint_path,
            args.hf_output,
            args.base_model,
            args.world_size
        )
    else:
        hf_model_path = args.hf_output
        print(f"Using existing HuggingFace checkpoint: {hf_model_path}")

    # Verify HF checkpoint exists
    if not os.path.exists(f"{hf_model_path}/config.json"):
        raise FileNotFoundError(f"HuggingFace checkpoint not found or incomplete: {hf_model_path}")

    # Initialize Ray for evaluation only
    if not ray.is_initialized():
        print(f"Initializing Ray with {args.ray_cpus} CPUs for evaluation")
        ray.init(
            runtime_env={"env_vars": {"TOKENIZERS_PARALLELISM": "true"}},
            num_cpus=args.ray_cpus,
        )

    # Create output directory
    os.makedirs(f"generations/{args.exp_name}", exist_ok=True)

    # Generate responses for each dataset
    for dataset_name in args.datasets:
        data_path = os.path.abspath(f"{args.data_dir}/{dataset_name}/test.parquet")
        
        if not os.path.exists(data_path):
            print(f"WARNING: Dataset not found: {data_path}, skipping...")
            continue
        
        output_file = os.path.abspath(f"generations/{args.exp_name}/{dataset_name}.parquet")
        
        if args.skip_generation and os.path.exists(output_file):
            print(f"Skipping generation for {dataset_name} (file exists)")
        else:
            run_generation(
                hf_model_path,
                data_path,
                output_file,
                args.num_samples,
                args.temperature,
                args.top_p,
                args.max_tokens,
                args.tensor_parallel_size,
                args.batch_size  # 배치 사이즈 전달
            )

    # Evaluate all datasets
    all_results = {}
    reward_config = {}  # Not used anymore, using default_compute_score directly
    
    for dataset_name in args.datasets:
        print(f"\n{'='*60}\nEvaluating {dataset_name}\n{'='*60}")
        try:
            results = evaluate_dataset(args.exp_name, dataset_name, args.num_samples, args.ks, reward_config)
            all_results[dataset_name] = results
            
            print(f"\nResults for {dataset_name}:")
            for metric, value in results.items():
                print(f"  {metric}: {value:.4f}")
        except FileNotFoundError as e:
            print(f"WARNING: Skipping {dataset_name}: {e}")
            continue
        except Exception as e:
            print(f"ERROR: Failed to evaluate {dataset_name}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Save results
    if args.output is None:
        args.output = f"eval_results/{args.exp_name}_results.json"
    
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Add metadata
    results_with_metadata = {
        "metadata": {
            "exp_name": args.exp_name,
            "checkpoint_path": args.checkpoint_path,
            "hf_model_path": hf_model_path,
            "base_model": args.base_model,
            "num_samples": args.num_samples,
            "ks": args.ks,
            "temperature": args.temperature,
            "top_p": args.top_p,
        },
        "results": all_results
    }
    
    with open(output_path, "w") as f:
        json.dump(results_with_metadata, f, indent=2)
    
    print(f"\n{'='*60}\nResults saved to {output_path}\n{'='*60}")


if __name__ == "__main__":
    main()