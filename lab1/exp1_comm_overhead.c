#include <stdio.h>
#include <omp.h>
static double tnow(void) { return omp_get_wtime(); }

int main(void) {
const long N = 2000000000L;
double t0, t1;
/* A) critical combine */
t0 = tnow();
double sumA = 0.0;
#pragma omp parallel
{
double local = 0.0;
#pragma omp for
for (long i = 0; i < N; i++) local += 3.14;
#pragma omp critical
sumA += local;
}
t1 = tnow();
double TA = t1 - t0;
/* B) reduction combine */
t0 = tnow();
double sumB = 0.0;
#pragma omp parallel for reduction(+:sumB)
for (long i = 0; i < N; i++) sumB += 3.14;
t1 = tnow();
double TB = t1 - t0;
printf("critical %.6f reduction %.6f\n", TA, TB);
return 0;
}