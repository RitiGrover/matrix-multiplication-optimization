/* Runs matmul.cl on the first GPU (or, failing that, any OpenCL device) and
 * checks the answer against the plain CPU version.
 *
 *   matmul_cl [size ...]        default sizes: 512 1024 2048
 */
#define CL_TARGET_OPENCL_VERSION 120
#define _POSIX_C_SOURCE 200809L

#include <CL/cl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "../src/matmul.h"

#define CHECK(call)                                                      \
    do {                                                                 \
        cl_int status_ = (call);                                         \
        if (status_ != CL_SUCCESS) {                                     \
            fprintf(stderr, "OpenCL error %d at line %d\n", status_, __LINE__); \
            exit(1);                                                     \
        }                                                                \
    } while (0)

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static cl_device_id pick_device(void) {
    cl_platform_id platforms[8];
    cl_uint count = 0;
    cl_device_type wanted[] = {CL_DEVICE_TYPE_GPU, CL_DEVICE_TYPE_ALL};
    CHECK(clGetPlatformIDs(8, platforms, &count));
    for (int w = 0; w < 2; w++)
        for (cl_uint p = 0; p < count && p < 8; p++) {
            cl_device_id device;
            if (clGetDeviceIDs(platforms[p], wanted[w], 1, &device, NULL) == CL_SUCCESS)
                return device;
        }
    fprintf(stderr, "no OpenCL device found\n");
    exit(1);
}

static char *read_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s (run from the project folder)\n", path);
        exit(1);
    }
    char *text = calloc(1 << 16, 1);
    size_t got = fread(text, 1, (1 << 16) - 1, f);
    text[got] = '\0';
    fclose(f);
    return text;
}

int main(int argc, char **argv) {
    int defaults[] = {512, 1024, 2048};
    int count = argc > 1 ? argc - 1 : 3, failures = 0;
    cl_int status;
    char name[256];

    cl_device_id device = pick_device();
    CHECK(clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof name, name, NULL));
    fprintf(stderr, "device: %s\n", name);

    cl_context context = clCreateContext(NULL, 1, &device, NULL, NULL, &status);
    CHECK(status);
    cl_command_queue queue = clCreateCommandQueue(context, device, 0, &status);
    CHECK(status);
    char *source = read_file("opencl/matmul.cl");
    cl_program program = clCreateProgramWithSource(context, 1, (const char **)&source, NULL, &status);
    CHECK(status);
    CHECK(clBuildProgram(program, 1, &device, "", NULL, NULL));
    cl_kernel kernel = clCreateKernel(program, "matmul", &status);
    CHECK(status);

    printf("version,size,seconds,gflops,error\n");
    for (int s = 0; s < count; s++) {
        int n = argc > 1 ? atoi(argv[s + 1]) : defaults[s];
        size_t bytes = (size_t)n * n * sizeof(float), global[2] = {(size_t)n, (size_t)n};
        float *a = malloc(bytes), *b = malloc(bytes), *c = malloc(bytes), *want = malloc(bytes);
        if (!a || !b || !c || !want) return 1;
        srand(42);
        for (size_t i = 0; i < (size_t)n * n; i++) {
            a[i] = (float)rand() / (float)RAND_MAX - 0.5f;
            b[i] = (float)rand() / (float)RAND_MAX - 0.5f;
        }
        matmul_reorder(a, b, want, n);

        cl_mem ma = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes, a, &status);
        CHECK(status);
        cl_mem mb = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes, b, &status);
        CHECK(status);
        cl_mem mc = clCreateBuffer(context, CL_MEM_WRITE_ONLY, bytes, NULL, &status);
        CHECK(status);
        CHECK(clSetKernelArg(kernel, 0, sizeof ma, &ma));
        CHECK(clSetKernelArg(kernel, 1, sizeof mb, &mb));
        CHECK(clSetKernelArg(kernel, 2, sizeof mc, &mc));
        CHECK(clSetKernelArg(kernel, 3, sizeof n, &n));

        /* Time includes reading the result back, which a real program also pays. */
        double best = 1e30;
        for (int r = 0; r < 3; r++) {
            double start = now();
            CHECK(clEnqueueNDRangeKernel(queue, kernel, 2, NULL, global, NULL, 0, NULL, NULL));
            CHECK(clEnqueueReadBuffer(queue, mc, CL_TRUE, 0, bytes, c, 0, NULL, NULL));
            double taken = now() - start;
            if (taken < best) best = taken;
        }

        double worst = 0.0, scale = 1e-30;
        for (size_t i = 0; i < (size_t)n * n; i++) {
            double diff = fabs((double)c[i] - want[i]);
            if (diff > worst) worst = diff;
            if (fabs(want[i]) > scale) scale = fabs(want[i]);
        }
        if (worst / scale > 1e-4) failures++;
        printf("opencl,%d,%.4f,%.2f,%.1e\n", n, best, 2.0 * n * n * n / best / 1e9, worst / scale);

        clReleaseMemObject(ma);
        clReleaseMemObject(mb);
        clReleaseMemObject(mc);
        free(a);
        free(b);
        free(c);
        free(want);
    }
    free(source);
    return failures ? 1 : 0;
}
