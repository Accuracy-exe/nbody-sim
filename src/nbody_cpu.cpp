#include "nbody.h"
#include <cmath>

void nbody_cpu(Body* bodies, int n, int steps, float dt) {
    const float G = 6.67430e-11f;

    for (int step = 0; step < steps; ++step) {
        for (int i = 0; i < n; ++i) {
            float fx = 0, fy = 0, fz = 0;

            for (int j = 0; j < n; ++j) {
                if (i == j) continue;

                float dx = bodies[j].x - bodies[i].x;
                float dy = bodies[j].y - bodies[i].y;
                float dz = bodies[j].z - bodies[i].z;
                float distSqr = dx*dx + dy*dy + dz*dz + 1e-10f;
                float invDist = 1.0f / sqrtf(distSqr);
                float invDist3 = invDist * invDist * invDist;

                float F = G * bodies[i].mass * bodies[j].mass * invDist3;

                fx += F * dx;
                fy += F * dy;
                fz += F * dz;
            }

            bodies[i].vx += fx / bodies[i].mass * dt;
            bodies[i].vy += fy / bodies[i].mass * dt;
            bodies[i].vz += fz / bodies[i].mass * dt;
        }

        for (int i = 0; i < n; ++i) {
            bodies[i].x += bodies[i].vx * dt;
            bodies[i].y += bodies[i].vy * dt;
            bodies[i].z += bodies[i].vz * dt;
        }
    }
}
