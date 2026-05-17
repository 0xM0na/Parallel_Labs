#include <stdio.h>
#include <stdlib.h>
#include <float.h>
#include <omp.h>
#include <mpi.h>

/* Function to correct sensor readings */
double correct_value(double reading) {
    return reading * 1.0; /* Placeholder correction */
}

/* Function to check if reading is dangerous */
int is_dangerous(double reading, double threshold) {
    return reading > threshold ? 1 : 0;
}

/* OpenMP Parallel Processing Function */
void openmp_process(double *readings, long total, double threshold) {
    double sum = 0.0;
    double max_value = -DBL_MAX;
    int dangerous_count = 0;
    
    #pragma omp parallel for reduction(+:sum,dangerous_count) reduction(max:max_value)
    # pragma omp parallel for reduction (+:sum,max:max_value,dangerous_count reduction(+:max:max_value))
    for(long i = 0; i < total; i++) {
        double corrected = correct_value(readings[i]);
        sum += corrected;
        if(corrected > max_value) {
            max_value = corrected;
        }
        if(is_dangerous(corrected, threshold)) {
            dangerous_count++;
        }
    }
    
    printf("OpenMP Results:\n");
    printf("Sum: %f, Max: %f, Dangerous Count: %d\n", sum, max_value, dangerous_count);
}

/* Thread worker function */
typedef struct {
    double *readings;
    long start;
    long end;
    double local_sum;
    double local_max;
    int local_dangerous_count;
    double threshold;
} ThreadArgs;

void* worker(void* arg) {
    ThreadArgs* args = (ThreadArgs*)arg;
    args->local_sum = 0.0;
    args->local_max = -DBL_MAX;
    args->local_dangerous_count = 0;
    
    for(long i = args->start; i < args->end; i++) {
        double corrected = correct_value(args->readings[i]);
        args->local_sum += corrected;
        if(corrected > args->local_max) {
            args->local_max = corrected;
        }
        if(is_dangerous(corrected, args->threshold)) {
            args->local_dangerous_count++;
        }
    }
    
    return NULL;
}

/* MPI Parallel Processing Function */
void mpi_process(double *readings, long total, double threshold, int rank, int size) {
    double local_sum = 0.0, global_sum = 0.0;
    double local_max = -DBL_MAX, global_max = -DBL_MAX;
    int local_dangerous_count = 0, global_dangerous_count = 0;
    
    /* Divide total readings across ranks */
    long chunk = total / size;
    long start = rank * chunk;
    long end = (rank == size - 1) ? total : start + chunk;
    
    /* Each rank computes local statistics */
    for(long i = start; i < end; i++) {
        double corrected = correct_value(readings[i]);
        local_sum += corrected;
        if(corrected > local_max) {
            local_max = corrected;
        }
        if(is_dangerous(corrected, threshold)) {
            local_dangerous_count++;
        }
    }
    
    /* Use MPI_Reduce to combine statistics */
    MPI_Reduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_dangerous_count, &global_dangerous_count, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    
    /* Rank 0 prints final result */
    if(rank == 0) {
        printf("MPI Results:\n");
        printf("Sum: %f, Max: %f, Dangerous Count: %d\n", global_sum, global_max, global_dangerous_count);
    }
}