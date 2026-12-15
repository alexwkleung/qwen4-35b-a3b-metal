# Exact-Q4_K-shaped weights (uint4 indices + one 16-entry fp16 LUT per output row and 32-input block), i.e. the
# Q4_K levels d*sc_j*q - dmin*m_j for q=0..15. Does the M2 ANE run it, and what does it wire? (qkv_gate shape)
import sys, os, time, subprocess, re
import numpy as np, coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
P = int(sys.argv[1]) if len(sys.argv) > 1 else 8; BS = int(sys.argv[2]) if len(sys.argv) > 2 else 32
work = os.environ.get('ANE_WORK', '/tmp/ane-w4')
M, K, N = 12288, 2048, 1024
def vm():
    out = subprocess.run(['vm_stat'], capture_output=True, text=True).stdout
    pg = int(re.search(r'page size of (\d+)', out).group(1)); g = lambda k: int(re.search(rf'{k}:\s+(\d+)', out).group(1)) * pg / 2**20
    return g('Pages wired down'), g('Pages free')
def build(seed):
    rng = np.random.default_rng(seed)
    q = rng.integers(0, 16, size=(M, K, 1, 1)).astype(types.np_uint4_dtype)
    scale = (rng.random((M, K // BS)) * 0.004 + 0.001); mn = rng.random((M, K // BS)) * 0.02
    lut = (scale[..., None] * np.arange(16) - mn[..., None]).astype(np.float16).reshape(M, K // BS, 1, 1, 16, 1)
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, K, 1, N), dtype=types.fp16)], opset_version=ct.target.macOS15)
    def prog(x):
        w = mb.constexpr_lut_to_dense(indices=q, lut=lut)
        return mb.conv(x=x, weight=w, name='y')
    return ct.convert(prog, minimum_deployment_target=ct.target.macOS15, compute_precision=ct.precision.FLOAT16,
                      compute_units=ct.ComputeUnit.CPU_AND_NE)
os.makedirs(work, exist_ok=True); paths = []
for p in range(P):
    path = f'{work}/lutblock{BS}-{p}.mlpackage'
    if not os.path.exists(path): build(p).save(path)
    paths.append(path)
wsize = subprocess.run(['du', '-sk', f'{paths[0]}/Data/com.apple.CoreML/weights'], capture_output=True, text=True).stdout.split()[0]
print(f'lutblock{BS}: weight file {int(wsize)/1024:.1f} MiB per program (fp16 48 MiB)', flush=True)
time.sleep(2); w0, f0 = vm(); x = {'x': np.random.default_rng(99).standard_normal((1, K, 1, N)).astype(np.float16)}; models = []
for i, path in enumerate(paths):
    t = time.time(); mdl = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_NE); tl = time.time() - t
    mdl.predict(x); models.append(mdl); w, f = vm()
    print(f'loaded {i+1}  wired {w-w0:+6.0f}  free {f-f0:+6.0f} MiB  load {tl*1e3:6.0f} ms', flush=True)
time.sleep(3); w, f = vm(); print(f'idle 3s   wired {w-w0:+6.0f}  free {f-f0:+6.0f} MiB', flush=True)
mdl = models[0]; [mdl.predict(x) for _ in range(3)]; reps = 0; t = time.time()
while time.time() - t < 5: mdl.predict(x); reps += 1
dt = (time.time() - t) / reps; print(f'predict {dt*1e3:.2f} ms/call incl. python I/O -> {2*M*K*N/dt/1e12:.2f} TFLOPS', flush=True)
from coremltools.models.compute_plan import MLComputePlan
plan = MLComputePlan.load_from_path(path=str(ct.utils.compile_model(paths[0])), compute_units=ct.ComputeUnit.CPU_AND_NE)
for op in plan.model_structure.program.functions['main'].block.operations:
    u = plan.get_compute_device_usage_for_mlprogram_operation(op)
    if u: print(f'  op {op.operator_name:32s} -> {type(u.preferred_compute_device).__name__}', flush=True)
