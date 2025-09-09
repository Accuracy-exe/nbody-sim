#ifndef NBODY_H
#define NBODY_H

struct Body {
    float x, y, z;
    float vx, vy, vz;
    float mass;
};

void nbody_cpu(Body* bodies, int n, int steps, float dt);
void nbody_gpu(Body* bodies, int n, int steps, float dt);

#endif
