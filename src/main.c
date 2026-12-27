/* Benchmark driver.
 *
 *   matmul bench [--sizes 512,1024,2048] [--reps 3] [--threads N] [--block N]
 *   matmul one <version> <size>      run one version once (for profilers)
 */
#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "matmul.h"

typedef void (*matmul_fn)(const float *, const float *, float *, int);

static const struct {
    const char *name;
    matmul_fn run;
} versions[] = {
    {"naive", matmul_naive},   {"reorder", matmul_reorder}, {"blocked", matmul_blocked},
    {"simd", matmul_simd},     {"asm", matmul_asm},         {"threads", matmul_threads},
};
enum { VERSION_COUNT = sizeof versions / sizeof versions[0] };

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static float *allocate(int n) {
    float *m = malloc((size_t)n * n * sizeof(float));
    if (!m) {
        fprintf(stderr, "out of memory for n = %d\n", n);
        exit(1);
    }
    return m;
}

static void fill(float *m, int n) {
    for (size_t i = 0; i < (size_t)n * n; i++)
        m[i] = (float)rand() / (float)RAND_MAX - 0.5f;
}

/* Largest difference from the reference, relative to the largest value in it. */
static double error_against(const float *got, const float *want, int n) {
    double worst = 0.0, scale = 1e-30;
    for (size_t i = 0; i < (size_t)n * n; i++) {
        double diff = fabs((double)got[i] - want[i]);
        if (diff > worst) worst = diff;
        if (fabs(want[i]) > scale) scale = fabs(want[i]);
    }
    return worst / scale;
}

static int run_one(const char *name, int n) {
    for (int v = 0; v < VERSION_COUNT; v++) {
        if (strcmp(versions[v].name, name) != 0) continue;
        float *a = allocate(n), *b = allocate(n), *c = allocate(n);
        fill(a, n);
        fill(b, n);
        double start = now();
        versions[v].run(a, b, c, n);
        printf("%s n=%d %.4f s (check %.3f)\n", name, n, now() - start, c[0]);
        free(a);
        free(b);
        free(c);
        return 0;
    }
    fprintf(stderr, "unknown version: %s\n", name);
    return 1;
}

int main(int argc, char **argv) {
    int sizes[16] = {512, 1024, 2048}, size_count = 3, reps = 3, failures = 0;

    if (argc == 4 && strcmp(argv[1], "one") == 0)
        return run_one(argv[2], atoi(argv[3]));

    if (argc < 2 || strcmp(argv[1], "bench") != 0) {
        fprintf(stderr, "usage: %s bench [options] | one <version> <size>\n", argv[0]);
        return 1;
    }
    for (int i = 2; i + 1 < argc; i += 2) {
        if (strcmp(argv[i], "--reps") == 0) reps = atoi(argv[i + 1]);
        else if (strcmp(argv[i], "--threads") == 0) set_thread_count(atoi(argv[i + 1]));
        else if (strcmp(argv[i], "--block") == 0) set_block_size(atoi(argv[i + 1]));
        else if (strcmp(argv[i], "--sizes") == 0) {
            size_count = 0;
            for (char *p = strtok(argv[i + 1], ","); p && size_count < 16; p = strtok(NULL, ","))
                sizes[size_count++] = atoi(p);
        }
    }

    printf("version,size,seconds,gflops,speedup,error\n");
    for (int s = 0; s < size_count; s++) {
        int n = sizes[s];
        float *a = allocate(n), *b = allocate(n), *c = allocate(n), *reference = allocate(n);
        double naive_time = 0.0;
        srand(42);
        fill(a, n);
        fill(b, n);
        for (int v = 0; v < VERSION_COUNT; v++) {
            double best = 1e30;
            float *out = v == 0 ? reference : c;
            for (int r = 0; r < reps; r++) {
                double start = now();
                versions[v].run(a, b, out, n);
                double taken = now() - start;
                if (taken < best) best = taken;
            }
            if (v == 0) naive_time = best;
            double error = v == 0 ? 0.0 : error_against(c, reference, n);
            if (error > 1e-4) failures++;
            printf("%s,%d,%.4f,%.2f,%.1f,%.1e\n", versions[v].name, n, best,
                   2.0 * n * n * n / best / 1e9, naive_time / best, error);
            fflush(stdout);
        }
        free(a);
        free(b);
        free(c);
        free(reference);
    }
    if (failures) fprintf(stderr, "%d results did not match the naive version\n", failures);
    return failures ? 1 : 0;
}
