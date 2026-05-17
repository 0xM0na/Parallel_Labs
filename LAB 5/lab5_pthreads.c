#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include <sys/time.h>
typedef struct {
int tid;
int nthreads;
const double *a;
long N;
double partial;
}thread_arg_t;
static double tnow(void) {
struct timeval tv;
gettimeofday(&tv, NULL);
return tv.tv_sec + 1e-6 * tv.tv_usec;
}
static void init_double(double *a, long N) {
for (long i = 0; i < N; i++) a[i] = 1.0;
}

static void *hello_worker(void*arg) {
thread_arg_t*t= (thread_arg_t*)arg;
printf("Hello from thread %d of %d\n",t->tid,t->nthreads);
return NULL;
}

static void *sum_worker(void*arg) {
thread_arg_t*t= (thread_arg_t*)arg;
long chunk =t->N /t->nthreads;
long start =t->tid *chunk;
long end =(t->tid==t->nthreads-1)?t->N:start+chunk;
double s=0.0;
for(long i=start; i<end; i++)s+=t->a[i];
t->partial =s;
return NULL;
}
double global_sum=0.0;
pthread_mutex_t lock;
static void *sum_worker_mutex(void *arg) {
thread_arg_t*t= (thread_arg_t*)arg;
long chunk =t->N /t->nthreads;
long start =t->tid *chunk;
long end =(t->tid==t->nthreads-1)?t->N:start+chunk;
double local=0.0;
/*compute local sum first*/
for(long i=start; i<end; i++)local+=t->a[i];
pthread_mutex_lock(&lock);
global_sum+=local;
pthread_mutex_unlock(&lock);
return NULL;
}

int main(int argc,char **argv){
int nthreads =(argc>=2)?atoi(argv[1]) :4;
long N =(argc>=3)?atol(argv[2]) :(1L<<24);
pthread_t*thr=malloc(nthreads *sizeof(pthread_t));
thread_arg_t*args =malloc(nthreads *sizeof(thread_arg_t));
double *a=malloc(N *sizeof(double));
init_double(a,N);

/* 1) Initialize thread arguments */
for (int t = 0; t < nthreads; t++) {
  args[t].tid = t;
  args[t].nthreads = nthreads;
  args[t].a = a;
  args[t].N = N;
  args[t].partial = 0.0;
}

/* 2) Create all worker threads using pthread_create(). */
double t0 = tnow();
for (int t = 0; t < nthreads; t++) {
  pthread_create(&thr[t], NULL, sum_worker, &args[t]);
}

/* 3) Wait for all threads using pthread_join(). */
for (int t = 0; t < nthreads; t++) {
  pthread_join(thr[t], NULL);
}
double t1 = tnow();

/* 4) Combine args[t].partial from all threads into one final sum. */
double total_sum = 0.0;
for (int t = 0; t < nthreads; t++) {
  total_sum += args[t].partial;
}

/* 5) Compare computed sum with expected result and measure runtime. */
double expected = (double)N;
printf("Number of threads: %d\n", nthreads);
printf("Array size: %ld\n", N);
printf("Computed sum: %.1f\n", total_sum);
printf("Expected sum: %.1f\n", expected);
printf("Match: %s\n", (total_sum == expected) ? "YES" : "NO");
printf("Runtime: %.6f seconds\n", t1 - t0);

free(a); free(args);free(thr);
return 0;
}
