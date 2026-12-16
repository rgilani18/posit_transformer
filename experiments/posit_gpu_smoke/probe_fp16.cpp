#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    cl_uint platform_count = 0;
    cl_int status = clGetPlatformIDs(0, nullptr, &platform_count);
    if (status != CL_SUCCESS || platform_count == 0) {
        std::printf("No OpenCL platform (status=%d)\n", status);
        return 1;
    }

    std::vector<cl_platform_id> platforms(platform_count);
    status = clGetPlatformIDs(platform_count, platforms.data(), nullptr);
    if (status != CL_SUCCESS) {
        std::printf("clGetPlatformIDs failed (status=%d)\n", status);
        return 1;
    }

    for (cl_platform_id platform : platforms) {
        cl_uint device_count = 0;
        status = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, nullptr, &device_count);
        if (status != CL_SUCCESS || device_count == 0) {
            continue;
        }

        std::vector<cl_device_id> devices(device_count);
        status = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, device_count,
                                devices.data(), nullptr);
        if (status != CL_SUCCESS) {
            std::printf("clGetDeviceIDs failed (status=%d)\n", status);
            return 1;
        }

        for (cl_device_id device : devices) {
            char name[256] = {};
            clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(name), name, nullptr);

            size_t extension_size = 0;
            clGetDeviceInfo(device, CL_DEVICE_EXTENSIONS, 0, nullptr, &extension_size);
            std::vector<char> extensions(extension_size, '\0');
            clGetDeviceInfo(device, CL_DEVICE_EXTENSIONS, extension_size,
                            extensions.data(), nullptr);

            const bool has_fp16 =
                std::strstr(extensions.data(), "cl_khr_fp16") != nullptr;
            std::printf("device=%s\ncl_khr_fp16=%s\n",
                        name, has_fp16 ? "yes" : "no");
        }
    }

    return 0;
}
