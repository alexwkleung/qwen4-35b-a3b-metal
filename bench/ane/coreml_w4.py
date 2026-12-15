# Does the M2 ANE keep 4-bit weights compressed in memory? Build P CoreML programs of Qwen4's attn_qkv_gate shape
# (conv1x1 = matmul, M=12288 out, K=2048 in, N=1024 tokens) as fp16 / int4 blockwise (32) / 4-bit palettized (LUT),
# load each with CPU_AND_NE, and record system wired + free memory after each load; then time predict().
# Usage: coreml_w4.py <fp16|int4|lut4> [P] [workdir]
import sys, os, time, subprocess, re, shutil
import numpy as np, coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
variant = sys.argv[1]; P = int(sys.argv[2]) if len(sys.argv) > 2 else 8
work = sys.argv[3] if len(sys.argv) > 3 else os.environ.get('ANE_WORK', '/tmp/ane-w4')
M, K, N = 12288, 2048, 1024
def vm():
    out = subprocess.run(['vm_stat'], capture_output=True, text=True).stdout
    pg = int(re.search(r'page size of (\d+)', out).group(1))
    g = lambda k: int(re.search(rf'{k}:\s+(\d+)', out).group(1)) * pg / 2**20
    return g('Pages wired down'), g('Pages free'), g('Pages occupied by compressor')
def build(seed):
    rng = np.random.default_rng(seed)
    W = (rng.standard_normal((M, K, 1, 1)) * 0.02).astype(np.float16)
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, K, 1, N), dtype=types.fp16)], opset_version=ct.target.macOS15)
    def prog(x):
        return mb.conv(x=x, weight=W, name='y')
    m = ct.convert(prog, minimum_deployment_target=ct.target.macOS15, compute_precision=ct.precision.FLOAT16,
                   compute_units=ct.ComputeUnit.CPU_AND_NE)
    if variant == 'int4':
        cfg = ct.optimize.coreml.OptimizationConfig(global_config=ct.optimize.coreml.OpLinearQuantizerConfig(
            mode='linear_symmetric', dtype='int4', granularity='per_block', block_size=32, weight_threshold=1024))
        m = ct.optimize.coreml.linear_quantize_weights(m, cfg)
    elif variant == 'lut4':
        cfg = ct.optimize.coreml.OptimizationConfig(global_config=ct.optimize.coreml.OpPalettizerConfig(
            mode='kmeans', nbits=4, granularity='per_grouped_channel', group_size=16, weight_threshold=1024))
        m = ct.optimize.coreml.palettize_weights(m, cfg)
    return m
os.makedirs(work, exist_ok=True)
paths = []
for p in range(P):
    path = f'{work}/{variant}-{p}.mlpackage'
    if not os.path.exists(path):
        build(p).save(path)
    paths.append(path)
wsize = subprocess.run(['du', '-sk', f'{paths[0]}/Data/com.apple.CoreML/weights'], capture_output=True, text=True).stdout.split()[0]
print(f'{variant}: weight file {int(wsize)/1024:.1f} MiB per program (fp16 would be {M*K*2/2**20:.0f} MiB)', flush=True)
time.sleep(2)
w0, f0, c0 = vm(); print(f'start     wired {w0:7.0f}  free {f0:7.0f}  compressor {c0:6.0f} MiB', flush=True)
x = {'x': np.random.default_rng(99).standard_normal((1, K, 1, N)).astype(np.float16)}
models = []
for i, path in enumerate(paths):
    t = time.time(); mdl = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_NE); tl = time.time() - t
    mdl.predict(x); models.append(mdl)
    w, f, c = vm(); print(f'loaded {i+1}  wired {w:7.0f} ({w-w0:+6.0f})  free {f:7.0f} ({f-f0:+6.0f})  compressor {c:6.0f}  load {tl*1e3:6.0f} ms', flush=True)
time.sleep(3); w, f, c = vm(); print(f'idle 3s   wired {w:7.0f} ({w-w0:+6.0f})  free {f:7.0f} ({f-f0:+6.0f})', flush=True)
mdl = models[0]
for _ in range(3): mdl.predict(x)
reps = 0; t = time.time()
while time.time() - t < 5: mdl.predict(x); reps += 1
dt = (time.time() - t) / reps
print(f'predict {dt*1e3:.2f} ms/call incl. python I/O -> {2*M*K*N/dt/1e12:.2f} TFLOPS', flush=True)
try:
    from coremltools.models.compute_plan import MLComputePlan
    plan = MLComputePlan.load_from_path(path=str(ct.utils.compile_model(paths[0])), compute_units=ct.ComputeUnit.CPU_AND_NE)
    fn = plan.model_structure.program.functions['main']
    for op in fn.block.operations:
        u = plan.get_compute_device_usage_for_mlprogram_operation(op)
        if u: print(f'  op {op.operator_name:32s} -> {type(u.preferred_compute_device).__name__}', flush=True)
except Exception as e:
    print('compute plan unavailable:', e)
