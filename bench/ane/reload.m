// Unload/reload cycle cost of one compiled 12288x2048 fp16 program, and wired memory loaded vs unloaded.
#import <Foundation/Foundation.h>
#import <objc/message.h>
#include "ane_bridge.h"
#include <string>
#include <vector>
#include <mach/mach.h>
#include <mach/mach_time.h>
std::string gen(int M,int K,int N);
struct ANEKernelHandle { id model; IOSurfaceRef *ioInputs; IOSurfaceRef *ioOutputs; id request; NSString *tmpDir; int nInputs, nOutputs; size_t *inputBytes; size_t *outputBytes; };
static double now() { static mach_timebase_info_data_t tb; if (!tb.denom) mach_timebase_info(&tb); return (double)mach_absolute_time()*tb.numer/tb.denom*1e-9; }
static double wired() { vm_statistics64_data_t v; mach_msg_type_number_t c = HOST_VM_INFO64_COUNT; host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&v, &c); return v.wire_count*16384.0/1048576; }
int main() {
    ane_bridge_init();
    int M = 12288, K = 2048, N = 1024; std::string mil = gen(M,K,N);
    size_t in_sz=(size_t)K*N*2, out_sz=(size_t)M*N*2, wb=(size_t)M*K*2; std::vector<uint8_t> blob(128+wb,0);
    blob[0]=1; blob[4]=2; blob[64]=0xEF; blob[65]=0xBE; blob[66]=0xAD; blob[67]=0xDE; blob[68]=1;
    uint32_t ws=(uint32_t)wb, off=128; memcpy(&blob[72],&ws,4); memcpy(&blob[80],&off,4);
    _Float16 *w=(_Float16*)&blob[128]; for (size_t i=0;i<(size_t)M*K;i++) w[i]=(_Float16)((i%977)*1e-4f);
    double w0 = wired();
    ANEKernelHandle *k = ane_bridge_compile(mil.c_str(), mil.size(), blob.data(), blob.size(), 1, &in_sz, 1, &out_sz);
    ane_bridge_eval(k); double w1 = wired();
    NSError *e = nil;
    for (int r = 0; r < 6; r++) {
        double t0 = now();
        ((BOOL(*)(id,SEL,unsigned int,NSError**))objc_msgSend)(k->model, @selector(unloadWithQoS:error:), 21, &e);
        double t1 = now(); double wu = wired();
        BOOL ok = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(k->model, @selector(loadWithQoS:options:error:), 21, @{}, &e);
        double t2 = now();
        bool ev = ane_bridge_eval(k); double t3 = now();
        printf("cycle %d: unload %6.2f ms  load %7.2f ms (%s)  first eval %6.2f ms (%s) | wired unloaded %+5.0f MiB, base->loaded %+5.0f MiB\n",
               r, (t1-t0)*1e3, (t2-t1)*1e3, ok?"ok":"FAIL", (t3-t2)*1e3, ev?"ok":"FAIL", wu-w0, w1-w0);
        fflush(stdout);
    }
    ane_bridge_free(k);
}
