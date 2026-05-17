#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

static double tnow(void) { return omp_get_wtime(); }

/* Initialize matrices A and B (deterministically) */
void init_mats(int N, float *A, float *B) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            int idx = i*N + j;
            A[idx] = 1.0f;
            B[idx] = 2.0f;
        }
    }
}

/* TODO #1: Sequential matrix addition: C = A + B
 * Hints:
 * - Row-major indexing: element (i,j) is at i*N + j
 * - This is the sequential baseline (T1)
 */
void mat_add_seq(int N, const float *A, const float *B, float *C) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            C[i*N + j] = A[i*N + j] + B[i*N + j];
        }
    }
}

/* Sequential matrix multiplication: C = A * B
 * Notes:
 * - Row-major indexing: element (i,j) is at i*N + j
 * - This is the sequential baseline (T1)
 */
void mat_mul_seq(int N, const float *A, const float *B, float *C) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < N; k++) {
                sum += A[i*N + k] * B[k*N + j];
            }
            C[i*N + j] = sum;
        }
    }
}

/* TODO #2: OpenMP matrix addition
 * Hint:
 * - Use "#pragma omp parallel for" on the outer loop (rows)
 */
void mat_add_omp(int N, const float *A, const float *B, float *C) {
    #pragma omp parallel for
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            C[i*N + j] = A[i*N + j] + B[i*N + j];
        }
    }
}

/* TODO #3: OpenMP matrix multiplication (naive)
 * Hints:
 * - Use "#pragma omp parallel for" on the outer loop (rows)
 * - keep inner loops simple
 */
void mat_mul_omp(int N, const float *A, const float *B, float *C) {
    #pragma omp parallel for
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < N; k++) {
                sum += A[i*N + k] * B[k*N + j];
            }
            C[i*N + j] = sum;
        }
    }
}

/* TODO #4: Branchy add for coherence/divergence discussion
 * C_ij = (A_ij > 0) ? (A_ij + B_ij) : (A_ij - B_ij)
 * Hints:
 * - Use the previous condition to compute C_ij element
 */
void mat_add_branchy_omp(int N, const float *A, const float *B, float *C) {
    #pragma omp parallel for
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            float Aij = A[i*N + j];
            C[i*N + j] = (Aij > 0) ? (Aij + B[i*N + j]) : (Aij - B[i*N + j]);
        }
    }
}

int main(int argc, char **argv) {
    /* TODO #7: read N from argv (optional). Suggested: N = 512 default. */
    int N = 512;
    if (argc >= 2) N = atoi(argv[1]);
    long NN = (long)N * (long)N;
    /* TODO #8: allocate A, B, C (size N*N each) */
    float *A = (float *)malloc(NN * sizeof(float));
    float *B = (float *)malloc(NN * sizeof(float));
    float *C = (float *)malloc(NN * sizeof(float));
    /* TODO #9: call init_mats(N, A, B) */
    init_mats(N, A, B);
    /* TODO #10: warm-up once (run each kernel once, not timed) */
    mat_add_seq(N, A, B, C);
    mat_add_omp(N, A, B, C);
    mat_mul_seq(N, A, B, C);
    mat_mul_omp(N, A, B, C);
    int p = omp_get_max_threads();
    /* ---------- ADD timings ---------- */
    double t0 = tnow();
    /* TODO #11: mat_add_seq(N, A, B, C) */
    mat_add_seq(N, A, B, C);
    double T1_add = tnow() - t0;
    t0 = tnow();
    /* TODO #12: mat_add_omp(N, A, B, C) */
    mat_add_omp(N, A, B, C);
    double Tp_add = tnow() - t0;
    /* ---------- MUL timings ---------- */
    t0 = tnow();
    /* TODO #13: mat_mul_seq(N, A, B, C) */
    mat_mul_seq(N, A, B, C);
    double T1_mul = tnow() - t0;
    t0 = tnow();
    /* TODO #14: mat_mul_omp(N, A, B, C) */
    mat_mul_omp(N, A, B, C);

    double Tp_mul = tnow() - t0;
    /* ---------- Metrics ---------- */
    double S_add = T1_add / Tp_add;
    double E_add = S_add / (double)p;
    double S_mul = T1_mul / Tp_mul;
    double E_mul = S_mul / (double)p;
    /* ---------- Report ---------- */
    printf("N = %d\n", N);
    printf("OpenMP max threads = %d\n\n", p);
    printf("Timings (seconds):\n");
    printf(" add: T1 = %.6f, Tp = %.6f\n", T1_add, Tp_add);
    printf(" mul: T1 = %.6f, Tp = %.6f\n\n", T1_mul, Tp_mul);
    printf("Metrics (baseline = sequential):\n");
    printf(" add: S(p) = %.4f, E(p) = %.4f\n", S_add, E_add);
    printf(" mul: S(p) = %.4f, E(p) = %.4f\n", S_mul, E_mul);
    /* TODO #15: free A, B, C */
    free(A);
    free(B);
    free(C);
    return 0;
}




