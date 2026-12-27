#include <immintrin.h>
#include <pthread.h>
#include <string.h>

#include "matmul.h"

#define MAX_THREADS 64

static int block_size = 64;
static int thread_count = 4;

void set_block_size(int size) { block_size = size; }

void set_thread_count(int count) {
    thread_count = count < 1 ? 1 : count > MAX_THREADS ? MAX_THREADS : count;
}

static int smaller(int x, int y) { return x < y ? x : y; }

/* 1. Textbook order (i, j, k). The inner loop walks down a column of b, jumping
      n floats at a time, so almost every read misses the cache on large n. */
void matmul_naive(const float *a, const float *b, float *c, int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            float sum = 0.0f;
            for (int k = 0; k < n; k++)
                sum += a[i * n + k] * b[k * n + j];
            c[i * n + j] = sum;
        }
    }
}

/* 2. Same arithmetic in (i, k, j) order. The inner loop now reads b and c
      left to right, which is how they sit in memory. */
void matmul_reorder(const float *a, const float *b, float *c, int n) {
    memset(c, 0, (size_t)n * n * sizeof(float));
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < n; k++) {
            float x = a[i * n + k];
            for (int j = 0; j < n; j++)
                c[i * n + j] += x * b[k * n + j];
        }
    }
}

/* Plain C version of the innermost loop. */
static void axpy_scalar(float *row, const float *other, long long n, float scale) {
    for (long long j = 0; j < n; j++)
        row[j] += scale * other[j];
}

/* AVX2 + FMA: 8 floats per instruction, then a plain loop for the leftovers. */
static void axpy_simd(float *row, const float *other, long long n, float scale) {
    __m256 s = _mm256_set1_ps(scale);
    long long j = 0;
    for (; j + 8 <= n; j += 8) {
        __m256 r = _mm256_loadu_ps(row + j);
        r = _mm256_fmadd_ps(s, _mm256_loadu_ps(other + j), r);
        _mm256_storeu_ps(row + j, r);
    }
    for (; j < n; j++)
        row[j] += scale * other[j];
}

typedef void (*axpy_fn)(float *, const float *, long long, float);

/* Cache blocking for rows [first, last): finish one small tile of b before moving
   on, so the tile stays in the cache while it is being reused. */
static void blocked_rows(const float *a, const float *b, float *c, int n,
                         int first, int last, axpy_fn axpy) {
    memset(c + (size_t)first * n, 0, (size_t)(last - first) * n * sizeof(float));
    for (int kk = 0; kk < n; kk += block_size) {
        int k_end = smaller(kk + block_size, n);
        for (int jj = 0; jj < n; jj += block_size) {
            int width = smaller(jj + block_size, n) - jj;
            for (int i = first; i < last; i++)
                for (int k = kk; k < k_end; k++)
                    axpy(c + (size_t)i * n + jj, b + (size_t)k * n + jj, width, a[i * n + k]);
        }
    }
}

/* 3. Blocking only. */
void matmul_blocked(const float *a, const float *b, float *c, int n) {
    blocked_rows(a, b, c, n, 0, n, axpy_scalar);
}

/* 4. Blocking + SIMD intrinsics. */
void matmul_simd(const float *a, const float *b, float *c, int n) {
    blocked_rows(a, b, c, n, 0, n, axpy_simd);
}

/* 4b. Blocking + the hand-written x86 assembly loop. */
void matmul_asm(const float *a, const float *b, float *c, int n) {
    blocked_rows(a, b, c, n, 0, n, axpy_asm);
}

struct job {
    const float *a, *b;
    float *c;
    int n, first, last;
};

static void *worker(void *arg) {
    struct job *j = arg;
    blocked_rows(j->a, j->b, j->c, j->n, j->first, j->last, axpy_simd);
    return NULL;
}

/* 5. Blocking + SIMD, with the rows of c split between threads. No two threads
      write the same row, so no locks are needed. */
void matmul_threads(const float *a, const float *b, float *c, int n) {
    pthread_t threads[MAX_THREADS];
    struct job jobs[MAX_THREADS];
    int started[MAX_THREADS];

    for (int t = 0; t < thread_count; t++) {
        jobs[t] = (struct job){a, b, c, n,
                               (int)((long long)n * t / thread_count),
                               (int)((long long)n * (t + 1) / thread_count)};
        started[t] = pthread_create(&threads[t], NULL, worker, &jobs[t]) == 0;
        if (!started[t])
            worker(&jobs[t]); /* could not start a thread: do the work here */
    }
    for (int t = 0; t < thread_count; t++)
        if (started[t])
            pthread_join(threads[t], NULL);
}
