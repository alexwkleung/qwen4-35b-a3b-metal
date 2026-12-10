// Cold random page reads from the mmapped n-gram table: ways to issue them. No model. Usage: pleread <table.gguf> [pages] [rounds]
// Every run draws fresh random pages (sorted, as llama_prefetch does). "issue" = the prefetch call(s), "touch" = 4 threads reading after it.
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <thread>
#include <atomic>
#include <random>
#include <algorithm>
#include <functional>
static double now() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW)/1e6; }
static const size_t PG = 16384;
static void par(int nt, size_t n, const std::function<void(size_t)> & f) {
    std::atomic<size_t> next{0}; std::vector<std::thread> t;
    auto w = [&] { for (size_t i; (i = next.fetch_add(16)) < n; ) for (size_t j = i; j < std::min(n, i + 16); j++) f(j); };
    for (int i = 1; i < nt; i++) t.emplace_back(w);
    w(); for (auto & x : t) x.join();
}
int main(int c, char ** v) {
    int fd = open(v[1], O_RDONLY); struct stat st; fstat(fd, &st);
    const size_t n = c > 2 ? atoi(v[2]) : 8000; const int rounds = c > 3 ? atoi(v[3]) : 3;
    char * p = (char *) mmap(0, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    madvise(p, st.st_size, MADV_RANDOM);
    std::mt19937_64 rng(time(0)); std::atomic<long> sink{0};
    struct { const char * name; int adv, touch; } M[] = {{"madvise x1 (now)", 1, 4}, {"madvise x4", 4, 4}, {"madvise x8", 8, 4}, {"madvise x16", 16, 4}, {"touch x8", 0, 8}, {"touch x16", 0, 16}, {"touch x32", 0, 32}, {"touch x64", 0, 64}};
    for (int r = 0; r < rounds; r++) for (auto & m : M) {
        std::vector<size_t> pg(n); for (auto & x : pg) x = rng() % (st.st_size/PG); std::sort(pg.begin(), pg.end());
        const double t0 = now();
        if (m.adv) par(m.adv, n, [&](size_t i) { madvise(p + pg[i]*PG, PG, MADV_WILLNEED); });
        const double t1 = now();
        par(m.touch, n, [&](size_t i) { sink += p[pg[i]*PG + 64]; });
        const double t2 = now();
        printf("%-18s issue %7.1f  touch %7.1f  total %7.1f ms\n", m.name, t1 - t0, t2 - t1, t2 - t0); fflush(stdout); usleep(300000);
    }
}
