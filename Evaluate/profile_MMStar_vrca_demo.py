"""
MMStar A/B benchmark for direct feedback versus VRCA.

Example:
CUDA_VISIBLE_DEVICES=0 python profile_MMStar_vrca_demo.py \
    --model_path /mnt/bn/toutiao-ai/junyangji/model/vrca \
    --data_path /mnt/bn/toutiao-ai/junyangji/data/mmstar.parquet \
    --max_new_tokens 128 \
    --max_latent_steps 16
"""

import argparse
import gc
import json
import os
import statistics
from types import SimpleNamespace

import torch

from eval_MMStar import (
    extract_answer,
    load_dataset,
    load_model_and_processor,
    prepare_input,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Profile direct-feedback and VRCA decoding on MMStar samples."
    )
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument(
        "--data_path",
        type=str,
        default="/mnt/bn/toutiao-ai/junyangji/data/mmstar.parquet",
    )
    parser.add_argument(
        "--sample_offset",
        type=int,
        default=0,
        help="Zero-based row offset in the MMStar file.",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=1,
        help="Number of consecutive MMStar rows to profile.",
    )
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument(
        "--max_latent_steps",
        type=int,
        default=16,
        help="Use the same latent-step limit for both modes.",
    )
    parser.add_argument("--warmup_runs", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--image_min_pixels", type=int, default=128 * 28 * 28)
    parser.add_argument("--image_max_pixels", type=int, default=16384 * 28 * 28)
    parser.add_argument(
        "--output_path",
        type=str,
        default="./mmstar_vrca_overhead_demo.json",
    )
    args = parser.parse_args()
    if args.sample_offset < 0 or args.num_samples < 1:
        parser.error("--sample_offset must be non-negative and --num_samples >= 1")
    if args.warmup_runs < 0 or args.repeats < 1:
        parser.error("--warmup_runs must be >= 0 and --repeats must be >= 1")
    return args


def clear_vrca_cache(model):
    for name in ("_vrca_image_cache", "_vrca_image_cache_mask"):
        if hasattr(model, name):
            delattr(model, name)


def build_generate_kwargs(inputs, processor, args):
    return {
        **inputs,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "use_cache": True,
        "pad_token_id": processor.tokenizer.pad_token_id,
        "eos_token_id": processor.tokenizer.eos_token_id,
    }


@torch.no_grad()
def run_once(model, generate_kwargs, processor, use_vrca, vrca_stats):
    model.config.use_vrca = use_vrca
    clear_vrca_cache(model)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    calls_before = vrca_stats["vrca_calls"]
    memory_before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    output_ids = model.generate(**generate_kwargs)
    end.record()
    torch.cuda.synchronize()

    latency_ms = start.elapsed_time(end)
    peak_memory = torch.cuda.max_memory_allocated()
    memory_after = torch.cuda.memory_allocated()
    input_length = generate_kwargs["input_ids"].shape[1]
    generated_ids = output_ids[:, input_length:]
    generated_steps = generated_ids.shape[1]
    response = processor.tokenizer.batch_decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    )[0]

    return {
        "latency_ms": latency_ms,
        "generated_steps": generated_steps,
        "latency_per_step_ms": latency_ms / max(generated_steps, 1),
        "memory_before_generate_mib": memory_before / 1024**2,
        "peak_memory_mib": peak_memory / 1024**2,
        "incremental_peak_memory_mib": (peak_memory - memory_before) / 1024**2,
        "retained_memory_delta_mib": (memory_after - memory_before) / 1024**2,
        "vrca_calls": vrca_stats["vrca_calls"] - calls_before,
        "query_shape": vrca_stats["last_query_shape"] if use_vrca else None,
        "cache_shape": vrca_stats["last_cache_shape"] if use_vrca else None,
        "response": response,
        "pred_answer": extract_answer(response),
    }


def summarize_runs(runs):
    latency = [run["latency_ms"] for run in runs]
    per_step = [run["latency_per_step_ms"] for run in runs]
    incremental_memory = [run["incremental_peak_memory_mib"] for run in runs]
    peak_memory = [run["peak_memory_mib"] for run in runs]
    extra_gflops = [
        run["vrca_flops_estimate"]["approx_total_gflops"]
        for run in runs
        if run.get("vrca_flops_estimate") is not None
    ]
    gflops_per_call = [
        run["vrca_flops_estimate"]["approx_gflops_per_vrca_call"]
        for run in runs
        if run.get("vrca_flops_estimate") is not None
    ]
    return {
        "num_measurements": len(runs),
        "mean_latency_ms": statistics.mean(latency),
        "median_latency_ms": statistics.median(latency),
        "mean_latency_per_step_ms": statistics.mean(per_step),
        "mean_whole_peak_memory_mib": statistics.mean(peak_memory),
        "max_whole_peak_memory_mib": max(peak_memory),
        "mean_incremental_peak_memory_mib": statistics.mean(incremental_memory),
        "max_incremental_peak_memory_mib": max(incremental_memory),
        "mean_generated_steps": statistics.mean(
            run["generated_steps"] for run in runs
        ),
        "mean_vrca_calls": statistics.mean(run["vrca_calls"] for run in runs),
        "mean_extra_vrca_gflops_per_sample": (
            statistics.mean(extra_gflops) if extra_gflops else 0.0
        ),
        "mean_extra_vrca_gflops_per_call": (
            statistics.mean(gflops_per_call) if gflops_per_call else 0.0
        ),
    }


def estimate_vrca_flops(model, measured_run):
    query_shape = measured_run.get("query_shape")
    cache_shape = measured_run.get("cache_shape")
    calls = measured_run.get("vrca_calls", 0)
    if not query_shape or not cache_shape or calls == 0:
        return None

    # Approximate dense FLOPs, counting one multiply-add as two FLOPs.
    t = query_shape[1]
    p = cache_shape[1]
    d = query_shape[2]
    layers = len(model.vrca.layers)
    macs_per_call = layers * ((14 * t + 2 * p) * d * d + 2 * t * p * d)
    macs_per_call += d * d  # VRCA output projection.
    flops_per_call = 2 * macs_per_call
    return {
        "image_cache_tokens": p,
        "approx_gflops_per_vrca_call": flops_per_call / 1e9,
        "approx_total_gflops": flops_per_call * calls / 1e9,
        "note": "Dense-operation estimate; one multiply-add is counted as two FLOPs.",
    }


def print_mode_result(mode, summary):
    print(f"\n[{mode}]")
    print(f"Measurements: {summary['num_measurements']}")
    print(f"Mean generated steps: {summary['mean_generated_steps']:.2f}")
    print(f"Mean VRCA calls: {summary['mean_vrca_calls']:.2f}")
    print(f"Mean latency: {summary['mean_latency_ms']:.2f} ms/sample")
    print(f"Mean latency per step: {summary['mean_latency_per_step_ms']:.2f} ms")
    print(
        "Mean whole-process peak memory: "
        f"{summary['mean_whole_peak_memory_mib']:.2f} MiB"
    )
    print(
        "Mean generation incremental peak memory: "
        f"{summary['mean_incremental_peak_memory_mib']:.2f} MiB"
    )
    print(
        "Maximum generation incremental peak memory: "
        f"{summary['max_incremental_peak_memory_mib']:.2f} MiB"
    )
    print(
        "Mean extra VRCA compute: "
        f"{summary['mean_extra_vrca_gflops_per_sample']:.2f} GFLOPs/sample"
    )


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for this benchmark.")

    torch.cuda.set_device(0)
    loader_args = SimpleNamespace(
        image_min_pixels=args.image_min_pixels,
        image_max_pixels=args.image_max_pixels,
        strict_vrca=True,
        debug_vrca=True,
    )
    model, processor, vrca_stats = load_model_and_processor(
        args.model_path, loader_args, gpu_id=0
    )
    if vrca_stats is None:
        raise RuntimeError("VRCA debug hook was not attached.")

    dataset = load_dataset(args.data_path)
    end_offset = args.sample_offset + args.num_samples
    if args.sample_offset >= len(dataset) or end_offset > len(dataset):
        raise IndexError(
            f"Requested rows [{args.sample_offset}, {end_offset}), "
            f"but dataset has {len(dataset)} rows."
        )
    device = next(model.parameters()).device
    model.config.max_latent_steps = args.max_latent_steps

    print(
        f"\nSamples: [{args.sample_offset}, {end_offset}); "
        f"warmup: {args.warmup_runs} run(s) per mode on the first sample; "
        f"measurement: {args.repeats} run(s) per sample and mode"
    )
    runs = {"direct_feedback": [], "vrca": []}
    samples = []
    for sample_number, row_offset in enumerate(range(args.sample_offset, end_offset)):
        row = dataset.iloc[row_offset]
        sample_id = int(row["index"]) if "index" in row.index else row_offset
        gt_answer = str(row["answer"]).strip().upper()
        inputs = prepare_input(row, processor)
        inputs = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in inputs.items()
        }
        generate_kwargs = build_generate_kwargs(inputs, processor, args)
        sample_info = {
            "offset": row_offset,
            "index": sample_id,
            "question": str(row["question"]),
            "ground_truth": gt_answer,
        }
        samples.append(sample_info)
        print(
            f"\nSample {sample_number + 1}/{args.num_samples}: "
            f"offset={row_offset}, index={sample_id}, GT={gt_answer}"
        )

        if sample_number == 0:
            for use_vrca in (False, True):
                for _ in range(args.warmup_runs):
                    run_once(
                        model, generate_kwargs, processor, use_vrca=use_vrca,
                        vrca_stats=vrca_stats,
                    )

        for repeat in range(args.repeats):
            # Alternate order across samples/repeats to reduce order bias.
            modes = [("direct_feedback", False), ("vrca", True)]
            if (sample_number + repeat) % 2 == 1:
                modes.reverse()
            for mode, use_vrca in modes:
                result = run_once(
                    model, generate_kwargs, processor, use_vrca, vrca_stats
                )
                result["sample_offset"] = row_offset
                result["sample_index"] = sample_id
                result["ground_truth"] = gt_answer
                result["vrca_flops_estimate"] = estimate_vrca_flops(model, result)
                runs[mode].append(result)

    summaries = {mode: summarize_runs(mode_runs) for mode, mode_runs in runs.items()}
    direct = summaries["direct_feedback"]
    vrca = summaries["vrca"]
    overhead = {
        "latency_ms": vrca["mean_latency_ms"] - direct["mean_latency_ms"],
        "latency_percent": (
            (vrca["mean_latency_ms"] / direct["mean_latency_ms"] - 1) * 100
        ),
        "latency_per_step_percent": (
            (
                vrca["mean_latency_per_step_ms"]
                / direct["mean_latency_per_step_ms"]
                - 1
            )
            * 100
        ),
        "incremental_peak_memory_mib": (
            vrca["mean_incremental_peak_memory_mib"]
            - direct["mean_incremental_peak_memory_mib"]
        ),
        "whole_process_peak_memory_mib": (
            vrca["mean_whole_peak_memory_mib"]
            - direct["mean_whole_peak_memory_mib"]
        ),
    }

    vrca_params = sum(parameter.numel() for parameter in model.vrca.parameters())
    vrca_param_bytes = sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.vrca.parameters()
    )
    module_info = {
        "parameters": vrca_params,
        "parameters_millions": vrca_params / 1e6,
        "parameter_memory_mib": vrca_param_bytes / 1024**2,
    }
    # Both A/B modes keep model.vrca resident. This estimate adds the VRCA
    # parameter storage to the measured dynamic-memory difference to represent
    # separate baseline/VRCA deployments.
    memory_comparison = {
        "direct_feedback_estimated_whole_peak_mib": (
            direct["mean_whole_peak_memory_mib"]
            - module_info["parameter_memory_mib"]
        ),
        "vrca_measured_whole_peak_mib": vrca["mean_whole_peak_memory_mib"],
    }
    overhead["estimated_deployment_peak_memory_mib"] = (
        memory_comparison["vrca_measured_whole_peak_mib"]
        - memory_comparison["direct_feedback_estimated_whole_peak_mib"]
    )

    print_mode_result("Direct feedback", summaries["direct_feedback"])
    print_mode_result("VRCA", summaries["vrca"])
    print("\n[Overhead]")
    print(
        f"Latency: {overhead['latency_ms']:+.2f} ms/sample "
        f"({overhead['latency_percent']:+.2f}%)"
    )
    print(
        "Normalized latency: "
        f"{overhead['latency_per_step_percent']:+.2f}%"
    )
    print(
        "Generation incremental peak memory difference: "
        f"{overhead['incremental_peak_memory_mib']:+.2f} MiB"
    )
    print(
        "Estimated deployment peak memory overhead (parameters + dynamic): "
        f"{overhead['estimated_deployment_peak_memory_mib']:+.2f} MiB"
    )
    print(
        "Estimated direct-feedback deployment peak: "
        f"{memory_comparison['direct_feedback_estimated_whole_peak_mib']:.2f} MiB"
    )
    print(
        "Measured VRCA deployment peak: "
        f"{memory_comparison['vrca_measured_whole_peak_mib']:.2f} MiB"
    )
    print(
        f"VRCA parameters: {module_info['parameters_millions']:.2f} M "
        f"({module_info['parameter_memory_mib']:.2f} MiB)"
    )
    print(
        "Mean extra VRCA FLOPs: "
        f"{vrca['mean_extra_vrca_gflops_per_call']:.2f} GFLOPs/call, "
        f"{vrca['mean_extra_vrca_gflops_per_sample']:.2f} GFLOPs/sample"
    )

    output = {
        "samples": samples,
        "settings": {
            "model_path": args.model_path,
            "data_path": args.data_path,
            "max_new_tokens": args.max_new_tokens,
            "max_latent_steps": args.max_latent_steps,
            "warmup_runs": args.warmup_runs,
            "repeats": args.repeats,
            "sample_offset": args.sample_offset,
            "num_samples": args.num_samples,
            "device": torch.cuda.get_device_name(0),
            "dtype": str(next(model.parameters()).dtype),
        },
        "runs": runs,
        "summary": summaries,
        "overhead": overhead,
        "vrca_module": module_info,
        "deployment_memory_comparison": memory_comparison,
        "metric_definitions": {
            "peak_memory_mib": (
                "Whole CUDA allocated-memory peak during generate. It includes "
                "the model, inputs, KV cache, and temporary activations. In this "
                "paired A/B process, VRCA parameters remain resident in both modes."
            ),
            "incremental_peak_memory_mib": (
                "Peak CUDA allocated memory minus allocated memory immediately "
                "before generate; this isolates generation-time dynamic memory."
            ),
            "estimated_deployment_peak_memory_mib": (
                "VRCA BF16 parameter memory plus the mean dynamic peak-memory "
                "difference. This estimates overhead when the direct baseline "
                "is deployed without the VRCA module."
            ),
            "extra_vrca_gflops": (
                "Analytical FLOPs of VRCA only; direct feedback has zero extra "
                "VRCA FLOPs. This is not total end-to-end model FLOPs."
            ),
        },
    }
    output_path = os.path.abspath(args.output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=2)
    print(f"\nDetailed results saved to: {output_path}")


if __name__ == "__main__":
    main()