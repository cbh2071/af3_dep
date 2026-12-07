"""Choose AF3 flags for the GPU selected inside this job's visible devices."""
import os
import shlex
import sys

import jax


def configure():
    env = os.environ
    devices = jax.local_devices(backend="gpu")
    index = int(env.get("AF3_GPU_DEVICE", "0"))
    if not 0 <= index < len(devices):
        raise ValueError(f"AF3_GPU_DEVICE={index}, but JAX sees {len(devices)} GPUs")
    device = devices[index]
    capability = float(device.compute_capability)
    if capability < 6:
        raise ValueError(f"AF3 v3.0.3 requires compute capability >= 6.0, got {capability}")
    attention = env.get("AF3_ATTENTION", "triton" if capability >= 8 else "xla")
    if attention not in {"triton", "cudnn", "xla"}:
        raise ValueError("AF3_ATTENTION must be triton, cudnn or xla")
    if capability < 8 and attention != "xla":
        raise ValueError(f"Set AF3_ATTENTION=xla for compute capability {capability}")

    flags = env.get("XLA_FLAGS", "")
    options = shlex.split(flags)
    if 7 <= capability < 8:
        key = "--xla_disable_hlo_passes"
        required = f"{key}=custom-kernel-fusion-rewriter"
        existing = [opt for opt in options if opt.split("=", 1)[0] == key]
        # Upstream also checks the literal flag in XLA_FLAGS before inference.
        if existing and (len(existing) != 1 or required not in flags or
                         existing[0].split(",")[0] != required):
            raise ValueError(f"Set {required} first in a single {key} list; append other passes with commas")
        if not existing:
            env["XLA_FLAGS"] = f"{flags} {required}".strip()
    elif capability >= 8 and not any(
        opt.split("=", 1)[0] == "--xla_gpu_enable_triton_gemm" for opt in options
    ):
        env["XLA_FLAGS"] = f"{flags} --xla_gpu_enable_triton_gemm=false".strip()

    unified = env.get("TF_FORCE_UNIFIED_MEMORY", "false").lower()
    if unified not in {"true", "false", "1", "0"}:
        raise ValueError("TF_FORCE_UNIFIED_MEMORY must be true, false, 1 or 0")
    spill = unified in {"true", "1"}
    env["TF_FORCE_UNIFIED_MEMORY"] = "true" if spill else "false"
    prealloc = env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false" if spill else "true")
    if "XLA_PYTHON_CLIENT_MEM_FRACTION" in env:
        if "XLA_CLIENT_MEM_FRACTION" in env:
            raise ValueError("Set only one of XLA_CLIENT_MEM_FRACTION and XLA_PYTHON_CLIENT_MEM_FRACTION")
        fraction = env["XLA_PYTHON_CLIENT_MEM_FRACTION"]
    else:
        fraction = env.setdefault("XLA_CLIENT_MEM_FRACTION", "3.2" if spill else "0.95")
    print(f"AF3 gpu_device={index} ({device.device_kind}, CC {capability:g}), "
          f"attention={attention}, unified_memory={spill}, preallocate={prealloc}, "
          f"mem_fraction={fraction}, XLA_FLAGS={env.get('XLA_FLAGS', '')}", flush=True)
    return [f"--gpu_device={index}", f"--flash_attention_implementation={attention}"]


if __name__ == "__main__":
    try:
        selected = configure()
    except (ValueError, RuntimeError) as exc:
        sys.exit(f"AF3 GPU configuration failed: {exc}")
    # Start AF3 with a fresh JAX runtime so XLA reads the selected environment.
    os.execv(sys.executable, [sys.executable, *sys.argv[1:], *selected])
