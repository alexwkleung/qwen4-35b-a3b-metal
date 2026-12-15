// ANE conv1x1 matmul at Qwen4 dense prefill shapes, via ggml-ane's ane_bridge (private _ANEInMemoryModel API).
// y[N,M] = x[N,K] @ W[M,K]^T, fp16. Times: eval only; and write+eval+read (IOSurface memcpy) ; and fp32<->fp16 CPU convert.
#import <Foundation/Foundation.h>
#include <mach/mach_time.h>
#include "ane_bridge.h"
#include <string>
#include <vector>
#include <cmath>
static std::string gen(int M, int K, int N) {
    char buf[8192];
    snprintf(buf, sizeof(buf),
        "program(1.3)\n"
        "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n"
        "{\n"
        "    func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x_raw) {\n"
        "        tensor<int32, [4]> perm_in = const()[name=string(\"pi\"), val=tensor<int32, [4]>([0,3,2,1])];\n"
        "        tensor<fp16, [1, %d, 1, %d]> x = transpose(perm=perm_in, x=x_raw)[name=string(\"xT\")];\n"
        "        string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
        "        tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1,1])];\n"
        "        tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0,0,0,0])];\n"
        "        tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1,1])];\n"
        "        int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
        "        tensor<fp16, [%d,%d,1,1]> W = const()[name=string(\"W\"), val=tensor<fp16, [%d,%d,1,1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(64)))];\n"
        "        tensor<fp16, [1,%d,1,%d]> y_raw = conv(dilations=dl,groups=gr,pad=pd,pad_type=pt,strides=st,weight=W,x=x)[name=string(\"y\")];\n"
        "        tensor<int32, [4]> perm_out = const()[name=string(\"po\"), val=tensor<int32, [4]>([0,3,2,1])];\n"
        "        tensor<fp16, [1, %d, 1, %d]> y = transpose(perm=perm_out, x=y_raw)[name=string(\"yT\")];\n"
        "    } -> (y);\n}\n",
        N, K, K, N, M, K, M, K, M, N, N, M);
    return buf;
}
static double now() { static mach_timebase_info_data_t tb; if (!tb.denom) mach_timebase_info(&tb); return (double)mach_absolute_time() * tb.numer / tb.denom * 1e-9; }
int main(int argc, char **argv) {
    if (ane_bridge_init()) return 1;
    int shapes[][2] = {{12288,2048},{2048,4096},{8192,2048},{260,8192},{8192,256},{512,2048},{2048,512}};
    const char *names[] = {"attn_qkv_gate","ssm_out/attn_output","attn_q","hc_*_down_inject","hc_*_up","shexp gate/up","shexp down"};
    int N = argc > 1 ? atoi(argv[1]) : 1024;
    double secs = argc > 2 ? atof(argv[2]) : 2.0;
    srand(1);
    int only = argc > 3 ? atoi(argv[3]) : -1;
    for (int s = 0; s < 7; s++) {
        if (only >= 0 && s != only) continue;
        int M = shapes[s][0], K = shapes[s][1];
        std::vector<_Float16> W((size_t)M*K), x((size_t)N*K), y((size_t)N*M);
        for (auto &w : W) w = (_Float16)((rand() / (float)RAND_MAX - 0.5f) * 0.05f);
        for (auto &v : x) v = (_Float16)((rand() / (float)RAND_MAX - 0.5f) * 2.0f);
        size_t wb = (size_t)M*K*2; std::vector<uint8_t> blob(128 + wb, 0);
        blob[0]=1; blob[4]=2; blob[64]=0xEF; blob[65]=0xBE; blob[66]=0xAD; blob[67]=0xDE; blob[68]=1;
        uint32_t ws=(uint32_t)wb, off=128; memcpy(&blob[72],&ws,4); memcpy(&blob[80],&off,4); memcpy(&blob[128], W.data(), wb);
        std::string mil = gen(M, K, N);
        size_t in_sz = (size_t)K*N*2, out_sz = (size_t)M*N*2;
        double t0 = now();
        ANEKernelHandle *k = ane_bridge_compile(mil.c_str(), mil.size(), blob.data(), blob.size(), 1, &in_sz, 1, &out_sz);
        double tc = now() - t0;
        if (!k) { printf("%-20s M=%5d K=%5d N=%d  COMPILE FAILED\n", names[s], M, K, N); continue; }
        ane_bridge_write_input(k, 0, x.data(), in_sz);
        for (int i = 0; i < 3; i++) ane_bridge_eval(k);
        ane_bridge_read_output(k, 0, y.data(), out_sz);
        // correctness on a sample of outputs vs fp32 CPU
        double maxrel = 0; for (int t = 0; t < 64; t++) { int n = rand()%N, m = rand()%M; double ref=0, mag=0;
            for (int kk = 0; kk < K; kk++) { double p = (double)x[(size_t)n*K+kk] * (double)W[(size_t)m*K+kk]; ref += p; mag += fabs(p); }
            double e = fabs((double)y[(size_t)n*M+m] - ref) / (mag > 0 ? mag : 1); if (e > maxrel) maxrel = e; }
        int reps = 0; t0 = now(); while (now() - t0 < secs) { ane_bridge_eval(k); reps++; }
        double te = (now() - t0) / reps;
        reps = 0; t0 = now(); while (now() - t0 < secs) { ane_bridge_write_input(k, 0, x.data(), in_sz); ane_bridge_eval(k); ane_bridge_read_output(k, 0, y.data(), out_sz); reps++; }
        double tio = (now() - t0) / reps;
        // ggml-ane's extra per-call CPU work: fp32->fp16 in, fp16->fp32 out
        std::vector<float> xf((size_t)N*K), yf((size_t)N*M); for (size_t i=0;i<xf.size();i++) xf[i]=(float)x[i];
        reps = 0; t0 = now(); while (now() - t0 < 0.5) { for (size_t i=0;i<xf.size();i++) x[i]=(_Float16)xf[i]; for (size_t i=0;i<yf.size();i++) yf[i]=(float)y[i]; reps++; }
        double tcv = (now() - t0) / reps;
        double fl = 2.0*M*K*N;
        printf("%-20s M=%5d K=%5d N=%d  compile %6.0f ms | eval %8.1f us %5.2f TF | +io %8.1f us %5.2f TF | +ggml-ane cvt %8.1f us %5.2f TF | relerr %.1e\n",
               names[s], M, K, N, tc*1e3, te*1e6, fl/te/1e12, tio*1e6, fl/tio/1e12, (tio+tcv)*1e6, fl/(tio+tcv)/1e12, maxrel);
        fflush(stdout);
        ane_bridge_free(k);
    }
    return 0;
}
