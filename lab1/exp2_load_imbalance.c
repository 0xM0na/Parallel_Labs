#include <stdio.h>
#include <omp.h>
static double tnow(void) { return omp_get_wtime(); }

static void burn(long iters) {
volatile double x = 0.0;
for (long k = 0; k < iters; k++) x += k * 1e-12;
}
int main(void) {
const long N = 200000;
double t0, t1;
/* A) static scheduling */
t0 = tnow();
#pragma omp parallel for schedule(static)
for (long i = 0; i < N; i++) {
long cost = (i % 1000 == 0) ? 80000 : 800;
burn(cost);
}
t1 = tnow();
double TA = t1 - t0;
/* B) dynamic scheduling */
t0 = tnow();
#pragma omp parallel for schedule(dynamic,64)
for (long i = 0; i < N; i++) {
long cost = (i % 1000 == 0) ? 80000 : 800;
burn(cost);
}
t1 = tnow();
double TB = t1 - t0;
printf("static %.6f dynamic %.6f\n", TA, TB);
return 0;
}