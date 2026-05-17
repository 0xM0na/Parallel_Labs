#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <omp.h>
#define _POSIX_C_SOURCE 200112L
static double tnow(void) { return omp_get_wtime(); }
static void *xmalloc_aligned(size_t bytes) {
void *p = NULL;
/* Allocate memory of size bytes, that's 64-byte aligned. */
/* This helps data start on a cache-line boundary and can improve SIMD access. */
if (posix_memalign(&p, 64, bytes) != 0 || !p) {
fprintf(stderr, "alloc failed\n");
exit(1);
}
return p;
}

/* Initialize array deterministically */
static void init_float(float *a, long n) {
for (long i = 0; i < n; i++) a[i] = 1.0f;
}

/*TODOA1:Sumarrayelementswithaconfigurablestride.*/
static float stride_sum(const float*a,long n, int stride){
    float sum = 0.0f;
    for (long i = 0; i < n; i += stride) {
        sum += a[i];
    }
    return sum;
}

/*TODOB1:Pointerchasing(dependentloadchain).*/
static long pointer_chase(const int*next,long iters,int start){
    long idx = start;
    for (long i = 0; i < iters; i++) {
        idx = next[idx];
    }
    return idx;
}

/*TODOC1:OpenMPstreaming copy:b[i]=a[i]*/
static void stream_copy_omp(const float*a,float *b, long n){
#pragma omp parallel for
    for (long i = 0; i < n; i++) {
        b[i] = a[i];
    }
}

/*TODOC2:OpenMPstreaming add:c[i]=a[i]+b[i] */

static void stream_add_omp(const float *a, const float*b, float*c, long n){
#pragma omp parallel for
    for (long i = 0; i < n; i++) {
        c[i] = a[i] + b[i];
    }
}

int main(int argc, char **argv){
/*Suggesteddefaults*/
long n =(argc>= 2)?atol(argv[1]) :(1L <<26);/*~67millionfloats~256MB*/
int iters =(argc>=3)?atoi(argv[2]) :200000000;/*pointerchaseiterations*/
printf("n=%ldfloats(%.2fMB)\n",n,(n *sizeof(float))/(1024.0*1024.0));
printf("OpenMPmaxthreads=%d\n\n",omp_get_max_threads());
float*a=(float *)xmalloc_aligned(n*sizeof(float));
float*b=(float *)xmalloc_aligned(n*sizeof(float));
float*c=(float *)xmalloc_aligned(n*sizeof(float));
init_float(a,n);
init_float(b,n);
/*----------------Task A:stridescan----------------*/
printf("TaskA:stridescan(timeperaccessedelement)\n");
for(int stride= 1;stride <= 128;stride *=2){
double t0=tnow();
float s =stride_sum(a, n, stride);
double t=tnow()-t0;
long accesses =(n+stride-1)/stride;
double ns_per =1e9*t/(double)accesses;
printf(" stride=%3d accesses=%ld time=%.6fs %.2fns/access (sum=%g)\n",
stride,accesses,t, ns_per,s);
}
printf("\n");
/*----------------Task B:pointerchase----------------*/
printf("TaskB:pointerchasing(latencybound)\n");
int*next =(int*)xmalloc_aligned(n*sizeof(int));
/*TODOB2:Buildasimple(deterministic)permutationcycleinnext[0..n-1]
* Goal:
*-next[]shouldform acyclesopointerchasingkeepsmoving.
* Hints:
*-Chooseanintegerstepvalue"step"
*-Set:next[i]=(i+step)%n(Thisisthesimplestapproach)
*-Trytopickastep thatisrelativelyprimeton(soyouvisitallindices).
*/
int step = (int)(n/2 + 1);/*Choose step relatively prime to n*/
for(long i=0;i<n; i++){
next[i] = (int)((i + step) % n);
}
double t0=tnow();
long last =pointer_chase(next, (long)iters,0);
double t=tnow()-t0;
double ns_per=1e9 *t/(double)iters;
printf(" iters=%d time=%.6fs %.2fns/iter (last=%ld)\n\n",iters, t, ns_per,last);
/*---------------- Task C: bandwidth stream---------------- */
printf("Task C: streaming bandwidth\n");
/* warmup */
stream_copy_omp(a, c, n);
t0 = tnow();
stream_copy_omp(a, c, n);
t = tnow()- t0;
double gbs = (8.0 * (double)n) / (t * 1e9); /* read+write per element */
printf(" copy: time=%.6f s BW=%.2f GB/s\n", t, gbs);
t0 = tnow();
stream_add_omp(a, b, c, n);
t = tnow()- t0;
/* add: read a + read b + write c = 12 bytes/elem */
gbs = (12.0 * (double)n) / (t * 1e9);
printf(" add : time=%.6f s BW=%.2f GB/s\n\n", t, gbs);
free(a); free(b); free(c); free(next);
return 0;
}