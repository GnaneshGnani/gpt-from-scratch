def estimate_mfu(tokens_per_second, parameters, world_size, gpu_peak_tflops):
    flops_per_token = 6.0 * float(parameters)
    flops_per_second = float(tokens_per_second) * flops_per_token
    peak_flops = float(world_size) * float(gpu_peak_tflops) * 1e12
    return {
        "estimated_flops_per_second": flops_per_second,
        "estimated_mfu": flops_per_second / max(1.0, peak_flops),
        "mfu_assumption": "Approximate transformer training FLOPs = 6 * parameters * tokens.",
    }
