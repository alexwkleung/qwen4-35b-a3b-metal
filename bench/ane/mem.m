// Load P programs with distinct 12288x2048 fp16 weights (48 MiB each) and report memory after each.
#import <Foundation/Foundation.h>
#include "ane_bridge.h"
#include <string>
#include <vector>
#include <mach/mach.h>
std::string gen(int M,int K,int N);
static void report(const char *tag) {
    vm_statistics64_data_t v; mach_msg_type_number_t c = HOST_VM_INFO64_COUNT; host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&v, &c);
    task_vm_info_data_t t; mach_msg_type_number_t tc = TASK_VM_INFO_COUNT; task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&t, &tc);
    double pg = 16384.0 / (1<<20);
    printf("%-10s wired %7.0f MiB  compressed %7.0f MiB  free %6.0f MiB  self phys_footprint %6.0f MiB\n", tag, v.wire_count*pg, v.compressor_page_count*pg, v.free_count*pg, t.phys_footprint/1048576.0);
    fflush(stdout);
}
int main(int argc, char **argv) {
    int P = argc > 1 ? atoi(argv[1]) : 8, M = 12288, K = 2048, N = 1024;
    ane_bridge_init(); report("start");
    std::string mil = gen(M, K, N);
    size_t in_sz = (size_t)K*N*2, out_sz = (size_t)M*N*2, wb = (size_t)M*K*2;
    std::vector<ANEKernelHandle*> ks;
    for (int p = 0; p < P; p++) {
        std::vector<uint8_t> blob(128 + wb, 0);
        blob[0]=1; blob[4]=2; blob[64]=0xEF; blob[65]=0xBE; blob[66]=0xAD; blob[67]=0xDE; blob[68]=1;
        uint32_t ws=(uint32_t)wb, off=128; memcpy(&blob[72],&ws,4); memcpy(&blob[80],&off,4);
        _Float16 *w = (_Float16*)&blob[128]; for (size_t i = 0; i < (size_t)M*K; i++) w[i] = (_Float16)(((i*2654435761u + p*97) % 1000) * 1e-4f);
        ANEKernelHandle *k = ane_bridge_compile(mil.c_str(), mil.size(), blob.data(), blob.size(), 1, &in_sz, 1, &out_sz);
        if (!k) { printf("compile %d failed\n", p); break; }
        ane_bridge_eval(k); ks.push_back(k);
        char tag[32]; snprintf(tag, sizeof tag, "loaded %d", p+1); report(tag);
    }
    sleep(3); report("idle 3s");
    for (auto k : ks) ane_bridge_eval(k); report("eval all");
    for (auto k : ks) ane_bridge_free(k); sleep(1); report("freed");
    return 0;
}
