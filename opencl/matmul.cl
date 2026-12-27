/* One work-item computes one element of c. a, b and c are n x n, row by row. */
__kernel void matmul(__global const float *a,
                     __global const float *b,
                     __global float *c,
                     const int n)
{
    int i = get_global_id(0);
    int j = get_global_id(1);
    float sum = 0.0f;

    for (int k = 0; k < n; k++)
        sum += a[i * n + k] * b[k * n + j];

    c[i * n + j] = sum;
}
