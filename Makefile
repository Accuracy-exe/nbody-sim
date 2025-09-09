CXX = g++
NVCC = nvcc
CXXFLAGS = -O2 -std=c++11
LDFLAGS = -lcudart -lGL -lGLEW -lglfw

all: nbody_sim_visual

nbody_sim_visual: src/main.cpp src/nbody_gpu.cu
	$(NVCC) src/main.cpp src/nbody_gpu.cu -o nbody_sim_visual $(CXXFLAGS) $(LDFLAGS)

clean:
	rm -f nbody_sim_visual
