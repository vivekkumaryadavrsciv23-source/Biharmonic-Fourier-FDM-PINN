import sys
sys.path.insert(0, r"D:\# VIVEK\Presentation\research paper\Paper 1 version 2\revision_benchmarks")
from models_and_stencils import train_and_evaluate

for arch in ["vanilla", "fdm", "fourier", "fourier_fdm"]:
    s, _ = train_and_evaluate(arch=arch, bc="FFFF", load_name="sinusoidal", epochs=100, eval_every=100)
    ms = s["ms_per_epoch"]
    print(f"{arch:12s} | ms/ep={ms:7.2f} | est_15k={ms*15:.1f}s ({ms*15/60:.2f}m) | mem={s['peak_gpu_mb']:.1f}MB | dim={s['embed_dim']}")
