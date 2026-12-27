#ifndef MATMUL_H
#define MATMUL_H

/* All matrices are n x n floats stored row by row: element (i, j) is m[i * n + j].
   Every function computes c = a * b. */

void matmul_naive(const float *a, const float *b, float *c, int n);
void matmul_reorder(const float *a, const float *b, float *c, int n);
void matmul_blocked(const float *a, const float *b, float *c, int n);
void matmul_simd(const float *a, const float *b, float *c, int n);
void matmul_asm(const float *a, const float *b, float *c, int n);
void matmul_threads(const float *a, const float *b, float *c, int n);

void set_block_size(int size);
void set_thread_count(int count);

/* Written in x86-64 assembly (axpy_x86.S): row[j] += scale * other[j] for j < n. */
void axpy_asm(float *row, const float *other, long long n, float scale);

#endif
