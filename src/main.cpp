#include "nbody.h"
#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <iostream>
#include <chrono>

const int N = 1000;
const int STEPS_PER_FRAME = 10;
const float DT = 0.01f;

struct Body {
    float x, y, z;
    float vx, vy, vz;
    float mass;
};

GLuint vbo;
struct cudaGraphicsResource* cuda_vbo_resource;

void initBodies(Body* bodies) {
    for (int i = 0; i < N; ++i) {
        bodies[i].x = (rand() / (float)RAND_MAX - 0.5f) * 1000.0f;
        bodies[i].y = (rand() / (float)RAND_MAX - 0.5f) * 1000.0f;
        bodies[i].z = (rand() / (float)RAND_MAX - 0.5f) * 1000.0f;
        bodies[i].vx = 0;
        bodies[i].vy = 0;
        bodies[i].vz = 0;
        bodies[i].mass = 1e21f;
    }
}

void initOpenGL() {
    glewExperimental = GL_TRUE;
    glewInit();

    glEnable(GL_PROGRAM_POINT_SIZE);

    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, N * 3 * sizeof(float), nullptr, GL_DYNAMIC_DRAW);

    cudaGraphicsGLRegisterBuffer(&cuda_vbo_resource, vbo, cudaGraphicsMapFlagsWriteDiscard);
}

GLuint loadShaders(const char* vertex_path, const char* fragment_path) {
    auto loadSource = [](const char* path) -> std::string {
        FILE* file = fopen(path, "r");
        if (!file) {
            std::cerr << "Failed to open shader file\n";
            exit(-1);
        }
        std::string source;
        char line[512];
        while (fgets(line, sizeof(line), file))
            source += line;
        fclose(file);
        return source;
    };

    std::string vertexCode = loadSource(vertex_path);
    std::string fragmentCode = loadSource(fragment_path);

    GLuint vs = glCreateShader(GL_VERTEX_SHADER);
    const char* vcode = vertexCode.c_str();
    glShaderSource(vs, 1, &vcode, NULL);
    glCompileShader(vs);

    GLuint fs = glCreateShader(GL_FRAGMENT_SHADER);
    const char* fcode = fragmentCode.c_str();
    glShaderSource(fs, 1, &fcode, NULL);
    glCompileShader(fs);

    GLuint program = glCreateProgram();
    glAttachShader(program, vs);
    glAttachShader(program, fs);
    glLinkProgram(program);

    glDeleteShader(vs);
    glDeleteShader(fs);

    return program;
}

int main() {
    // Initialize GLFW
    if (!glfwInit()) return -1;
    GLFWwindow* window = glfwCreateWindow(800, 600, "N-body Simulation", NULL, NULL);
    glfwMakeContextCurrent(window);

    initOpenGL();

    GLuint shaderProgram = loadShaders("shaders/vertex_shader.glsl", "shaders/fragment_shader.glsl");

    Body* bodies = new Body[N];
    initBodies(bodies);

    size_t size = N * sizeof(Body);

    Body* d_bodies;
    cudaMalloc(&d_bodies, size);
    cudaMemcpy(d_bodies, bodies, size, cudaMemcpyHostToDevice);

    while (!glfwWindowShouldClose(window)) {
        // Perform simulation steps
        for (int i = 0; i < STEPS_PER_FRAME; ++i) {
            nbody_gpu(d_bodies, N, 1, DT);
        }

        // Map VBO and copy particle positions from device memory
        float* dptr;
        cudaGraphicsMapResources(1, &cuda_vbo_resource, 0);
        size_t num_bytes;
        cudaGraphicsResourceGetMappedPointer((void**)&dptr, &num_bytes, cuda_vbo_resource);

        // Copy positions
        cudaMemcpy(dptr, d_bodies, N * 3 * sizeof(float), cudaMemcpyDeviceToDevice);

        cudaGraphicsUnmapResources(1, &cuda_vbo_resource, 0);

        // Render
        glClear(GL_COLOR_BUFFER_BIT);
        glUseProgram(shaderProgram);
        glEnableVertexAttribArray(0);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, 0);

        glDrawArrays(GL_POINTS, 0, N);

        glDisableVertexAttribArray(0);
        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    cudaGraphicsUnregisterResource(cuda_vbo_resource);
    cudaFree(d_bodies);
    delete[] bodies;

    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
