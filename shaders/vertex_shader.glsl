#version 330 core
layout(location = 0) in vec3 position;

void main() {
    gl_Position = vec4(position * 0.01, 1.0);  // Scale positions for visualization
    gl_PointSize = 2.0;
}
