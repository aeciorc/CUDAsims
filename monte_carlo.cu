#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <stdio.h>
#include <math.h>

#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d code=%d(%s) \"%s\"\n", \
                    __FILE__, __LINE__, error, cudaGetErrorString(error), #call); \
            exit(1); \
        } \
    } while(0)

__global__ void initRNG(curandState *states, unsigned long seed, int nPaths) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nPaths) {
        curand_init(seed, idx, 0, &states[idx]);
    }
}

__global__ void singleAssetMonteCarlo(
    curandState *states,
    float *finalValues,
    float initialPrice,
    float mu,
    float sigma,
    float dt,
    int steps,
    int nPaths
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nPaths) return;
    
    curandState localState = states[idx];
    float price = initialPrice;
    
    float sqrtDt = sqrtf(dt);
    float drift = (mu - 0.5f * sigma * sigma) * dt;
    
    for (int i = 0; i < steps; i++) {
        float z = curand_normal(&localState);
        price *= expf(drift + sigma * sqrtDt * z);
    }
    
    finalValues[idx] = price;
    states[idx] = localState;
}

__global__ void portfolioMonteCarlo(
    curandState *states,
    float *portfolioValues,
    float *initialPrices,
    float *weights,
    float *mus,
    float *sigmas,
    float *correlationMatrix,
    float dt,
    int steps,
    int nAssets,
    int nPaths
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nPaths) return;
    
    curandState localState = states[idx];
    
    extern __shared__ float sharedMem[];
    float *prices = sharedMem + threadIdx.x * nAssets;
    float *z = prices + nAssets * blockDim.x;
    
    for (int i = 0; i < nAssets; i++) {
        prices[i] = initialPrices[i];
    }
    
    float sqrtDt = sqrtf(dt);
    
    for (int step = 0; step < steps; step++) {
        for (int i = 0; i < nAssets; i++) {
            z[threadIdx.x * nAssets + i] = curand_normal(&localState);
        }
        
        for (int i = 0; i < nAssets; i++) {
            float correlatedZ = 0.0f;
            if (correlationMatrix != NULL) {
                for (int j = 0; j <= i; j++) {
                    correlatedZ += correlationMatrix[i * nAssets + j] * 
                                   z[threadIdx.x * nAssets + j];
                }
            } else {
                correlatedZ = z[threadIdx.x * nAssets + i];
            }
            
            float drift = (mus[i] - 0.5f * sigmas[i] * sigmas[i]) * dt;
            prices[i] *= expf(drift + sigmas[i] * sqrtDt * correlatedZ);
        }
    }
    
    float portfolioValue = 0.0f;
    for (int i = 0; i < nAssets; i++) {
        portfolioValue += weights[i] * prices[i];
    }
    
    portfolioValues[idx] = portfolioValue;
    states[idx] = localState;
}

__global__ void computeStatistics(
    float *values,
    float *mean,
    float *variance,
    float threshold,
    int *belowThreshold,
    int nPaths
) {
    extern __shared__ float sharedData[];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    float localSum = 0.0f;
    float localSumSq = 0.0f;
    int localBelow = 0;
    
    if (idx < nPaths) {
        float val = values[idx];
        localSum = val;
        localSumSq = val * val;
        if (val < threshold) localBelow = 1;
    }
    
    sharedData[tid] = localSum;
    sharedData[tid + blockDim.x] = localSumSq;
    ((int*)&sharedData[2 * blockDim.x])[tid] = localBelow;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && idx + s < nPaths) {
            sharedData[tid] += sharedData[tid + s];
            sharedData[tid + blockDim.x] += sharedData[tid + blockDim.x + s];
            ((int*)&sharedData[2 * blockDim.x])[tid] += 
                ((int*)&sharedData[2 * blockDim.x])[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        atomicAdd(mean, sharedData[0]);
        atomicAdd(variance, sharedData[blockDim.x]);
        atomicAdd(belowThreshold, ((int*)&sharedData[2 * blockDim.x])[0]);
    }
}

class MonteCarloSimulator {
private:
    curandState *d_states;
    int nPaths;
    int blockSize;
    int gridSize;
    
public:
    MonteCarloSimulator(int numPaths) : nPaths(numPaths) {
        blockSize = 256;
        gridSize = (nPaths + blockSize - 1) / blockSize;
        
        CUDA_CHECK(cudaMalloc(&d_states, nPaths * sizeof(curandState)));
        
        initRNG<<<gridSize, blockSize>>>(d_states, time(NULL), nPaths);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    
    ~MonteCarloSimulator() {
        cudaFree(d_states);
    }
    
    void simulateSingleAsset(
        float initialPrice,
        float mu,
        float sigma,
        float timeHorizon,
        int steps,
        float *h_results
    ) {
        float *d_results;
        CUDA_CHECK(cudaMalloc(&d_results, nPaths * sizeof(float)));
        
        float dt = timeHorizon / steps;
        
        singleAssetMonteCarlo<<<gridSize, blockSize>>>(
            d_states, d_results, initialPrice, mu, sigma, dt, steps, nPaths
        );
        CUDA_CHECK(cudaDeviceSynchronize());
        
        CUDA_CHECK(cudaMemcpy(h_results, d_results, nPaths * sizeof(float), 
                             cudaMemcpyDeviceToHost));
        
        cudaFree(d_results);
    }
    
    void simulatePortfolio(
        float *initialPrices,
        float *weights,
        float *mus,
        float *sigmas,
        float *correlationMatrix,
        int nAssets,
        float timeHorizon,
        int steps,
        float *h_results
    ) {
        float *d_results, *d_initialPrices, *d_weights, *d_mus, *d_sigmas, *d_correlation;
        
        CUDA_CHECK(cudaMalloc(&d_results, nPaths * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_initialPrices, nAssets * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_weights, nAssets * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mus, nAssets * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sigmas, nAssets * sizeof(float)));
        
        CUDA_CHECK(cudaMemcpy(d_initialPrices, initialPrices, nAssets * sizeof(float), 
                             cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_weights, weights, nAssets * sizeof(float), 
                             cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mus, mus, nAssets * sizeof(float), 
                             cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sigmas, sigmas, nAssets * sizeof(float), 
                             cudaMemcpyHostToDevice));
        
        if (correlationMatrix != NULL) {
            CUDA_CHECK(cudaMalloc(&d_correlation, nAssets * nAssets * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_correlation, correlationMatrix, 
                                 nAssets * nAssets * sizeof(float), 
                                 cudaMemcpyHostToDevice));
        } else {
            d_correlation = NULL;
        }
        
        float dt = timeHorizon / steps;
        
        int sharedMemSize = blockSize * nAssets * sizeof(float) * 2;
        
        portfolioMonteCarlo<<<gridSize, blockSize, sharedMemSize>>>(
            d_states, d_results, d_initialPrices, d_weights, d_mus, d_sigmas, 
            d_correlation, dt, steps, nAssets, nPaths
        );
        CUDA_CHECK(cudaDeviceSynchronize());
        
        CUDA_CHECK(cudaMemcpy(h_results, d_results, nPaths * sizeof(float), 
                             cudaMemcpyDeviceToHost));
        
        cudaFree(d_results);
        cudaFree(d_initialPrices);
        cudaFree(d_weights);
        cudaFree(d_mus);
        cudaFree(d_sigmas);
        if (d_correlation) cudaFree(d_correlation);
    }
    
    void computeStats(float *values, float threshold, float &mean, float &variance, 
                     float &probBelowThreshold) {
        float *d_values, *d_mean, *d_variance;
        int *d_belowThreshold;
        
        CUDA_CHECK(cudaMalloc(&d_values, nPaths * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mean, sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_variance, sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_belowThreshold, sizeof(int)));
        
        CUDA_CHECK(cudaMemcpy(d_values, values, nPaths * sizeof(float), 
                             cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_mean, 0, sizeof(float)));
        CUDA_CHECK(cudaMemset(d_variance, 0, sizeof(float)));
        CUDA_CHECK(cudaMemset(d_belowThreshold, 0, sizeof(int)));
        
        int sharedMemSize = blockSize * 2 * sizeof(float) + blockSize * sizeof(int);
        
        computeStatistics<<<gridSize, blockSize, sharedMemSize>>>(
            d_values, d_mean, d_variance, threshold, d_belowThreshold, nPaths
        );
        CUDA_CHECK(cudaDeviceSynchronize());
        
        float h_mean, h_variance;
        int h_belowThreshold;
        
        CUDA_CHECK(cudaMemcpy(&h_mean, d_mean, sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_variance, d_variance, sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_belowThreshold, d_belowThreshold, sizeof(int), 
                             cudaMemcpyDeviceToHost));
        
        mean = h_mean / nPaths;
        variance = (h_variance / nPaths) - (mean * mean);
        probBelowThreshold = (float)h_belowThreshold / nPaths;
        
        cudaFree(d_values);
        cudaFree(d_mean);
        cudaFree(d_variance);
        cudaFree(d_belowThreshold);
    }
};

extern "C" {
    MonteCarloSimulator* createSimulator(int nPaths) {
        return new MonteCarloSimulator(nPaths);
    }
    
    void destroySimulator(MonteCarloSimulator* sim) {
        delete sim;
    }
    
    void runSingleAsset(MonteCarloSimulator* sim, float initialPrice, float mu, 
                       float sigma, float timeHorizon, int steps, float* results) {
        sim->simulateSingleAsset(initialPrice, mu, sigma, timeHorizon, steps, results);
    }
    
    void runPortfolio(MonteCarloSimulator* sim, float* initialPrices, float* weights,
                     float* mus, float* sigmas, float* correlationMatrix, int nAssets,
                     float timeHorizon, int steps, float* results) {
        sim->simulatePortfolio(initialPrices, weights, mus, sigmas, correlationMatrix,
                              nAssets, timeHorizon, steps, results);
    }
    
    void getStats(MonteCarloSimulator* sim, float* values, float threshold,
                 float* stats) {
        float mean, variance, probBelow;
        sim->computeStats(values, threshold, mean, variance, probBelow);
        stats[0] = mean;
        stats[1] = variance;
        stats[2] = probBelow;
    }
}