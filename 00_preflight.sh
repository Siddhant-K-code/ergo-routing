#!/usr/bin/env bash
# Check the CloudRift box before downloading 626 GB. Prints PASS/FAIL lines and writes results/preflight.json.
#   ./00_preflight.sh            # data dir defaults to $ERGO_CKPT's parent, else /data
set -uo pipefail
cd "$(dirname "$0")"
data_dir=${DATA_DIR:-$(dirname "${ERGO_CKPT:-/data/ergo}")}
need_disk_gb=${NEED_DISK_GB:-700}
fail=0
check() { if [ "$1" = ok ]; then echo "PASS  $2"; else echo "FAIL  $2"; fail=1; fi; }

echo "== host"
nproc; free -g | head -2; df -h "$data_dir" 2>/dev/null || echo "missing $data_dir"
(amd-smi static --asic --vram 2>/dev/null || rocm-smi --showproductname --showmeminfo vram 2>/dev/null) | head -60

avail_gb=$(df -BG --output=avail "$data_dir" 2>/dev/null | tail -1 | tr -dc 0-9)
[ "${avail_gb:-0}" -ge "$need_disk_gb" ] && r=ok || r=no
check $r "free disk on $data_dir: ${avail_gb:-0} GB (need $need_disk_gb)"
ram_gb=$(free -g | awk '/Mem:/ {print $2}')
[ "${ram_gb:-0}" -ge 64 ] && r=ok || r=no
check $r "system RAM: ${ram_gb:-0} GB (want 64+)"

echo "== torch"
python3 - <<'PY'
import json, sys, time
import torch
out = {"torch": torch.__version__, "hip": torch.version.hip, "devices": []}
ok = torch.cuda.is_available() and torch.version.hip is not None
print(("PASS" if ok else "FAIL") + f"  torch {torch.__version__} hip={torch.version.hip} available={torch.cuda.is_available()}")
if not ok:
    json.dump(out, open("results/preflight.json", "w"), indent=2); sys.exit(1)
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    out["devices"].append({"name": p.name, "arch": getattr(p, "gcnArchName", "?"), "bytes": p.total_memory})
    print(f"      gpu{i} {p.name} {getattr(p, 'gcnArchName', '?')} {p.total_memory / 2**30:.0f} GiB")
arch_ok = all(d["arch"].startswith("gfx950") for d in out["devices"])
print(("PASS" if arch_ok else "WARN") + "  all GPUs gfx950 (MI350X/MI355X)")
total = sum(d["bytes"] for d in out["devices"])
print(("PASS" if total >= 700e9 else "FAIL") + f"  total VRAM {total / 1e9:.0f} GB (MXFP4 weights are ~626 GB; need ~700 GB with KV cache)")

a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
for _ in range(5): a @ a  # warm-up: the first calls include hipBLASLt init (13 vs 1177 TFLOP/s on MI350X)
torch.cuda.synchronize(); t = time.time()
for _ in range(20): a @ a
torch.cuda.synchronize(); tf = 20 * 2 * 8192**3 / (time.time() - t) / 1e12
out["bf16_tflops"] = round(tf, 1)
print(f"PASS  bf16 matmul {tf:.0f} TFLOP/s on gpu0")
try:
    torch.mm(a[:64], a[:, :64], out_dtype=torch.float32)
    out["mm_out_dtype"] = True; print("PASS  torch.mm(out_dtype=float32) works (no fallback needed)")
except Exception as e:
    out["mm_out_dtype"] = False; print(f"INFO  torch.mm(out_dtype) unsupported ({type(e).__name__}); ergo_rocm.py falls back to fp32 F.linear")
try:
    import transformers, accelerate
    from transformers.models.ergo import modeling_ergo  # noqa: F401
    out["transformers"] = transformers.__version__; print(f"PASS  transformers {transformers.__version__} has Ergo")
except Exception as e:
    print(f"FAIL  transformers with Ergo not importable: {e} (pip install -r requirements.txt)"); sys.exit(1)
json.dump(out, open("results/preflight.json", "w"), indent=2)
PY
[ $? -eq 0 ] || fail=1
[ $fail -eq 0 ] && echo "preflight OK" || echo "preflight FAILED: fix the FAIL lines before downloading"
exit $fail
