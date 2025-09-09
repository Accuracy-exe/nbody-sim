#include "nbody.h"
#include <cuda_runtime.h>
#include <cmath>

__global__ void compute_forces(Body* bodies, Body* newBodies, int n, float dt, float G) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float fx = 0, fy = 0, fz = 0;

    for (int j = 0; j < n; ++j) {
        if (i == j) continue;

        float dx = bodies[j].x - bodies[i].x;
        float dy = bodies[j].y - bodies[i].y;
        float dz = bodies[j].z - bodies[i].z;
        float distSqr = dx*dx + dy*dy + dz*dz + 1e-10f;
        float invDist = rsqrtf(distSqr);
        float invDist3 = invDist * invDist * invDist;

        float F = G * bodies[i].mass * bodies[j].mass * invDist3;

        fx += F * dx;
        fy += F * dy;
        fz += F * dz;
    }

    newBodies[i].vx = bodies[i].vx + fx / bodies[i].mass * dt;
    newBodies[i].vy = bodies[i].vy + fy / bodies[i].mass * dt;
    newBodies[i].vz = bodies[i].vz + fz / bodies[i].mass * dt;

    newBodies[i].x = bodies[i].x + newBodies[i].vx * dt;
    newBodies[i].y = bodies[i].y + newBodies[i].vy * dt;
    newBodies[i].z = bodies[i].z + newBodies[i].vz * dt;
    newBodies[i].mass = bodies[i].mass;
}

void nbody_gpu(Body* bodies, int n, int steps, float dt) {
    const float G = 6.67430e-11f;

    Body* d_bodies;
    Body* d_newBodies;
    size_t size = n * sizeof(Body);

    cudaMalloc(&d_bodies, size);
    cudaMalloc(&d_newBodies, size);

    cudaMemcpy(d_bodies, bodies, size, cudaMemcpyHostToDevice);

    int blockSize = 256;
    int numBlocks = (n + blockSize - 1) / blockSize;

    for (int step = 0; step < steps; ++step) {
        compute_forces<<<numBlocks, blockSize>>>(d_bodies, d_newBodies, n, dt, G);

        // Swap pointers
        Body* temp = d_bodies;
        d_bodies = d_newBodies;
        d_newBodies = temp;
    }

    cudaMemcpy(bodies, d_bodies, size, cudaMemcpyDeviceToHost);

    cudaFree(d_bodies);
    cudaFree(d_newBodies);
}
