#include <cstdio>
#include <cstdlib>
#include <cuda.h>

__global__ void mandel_kernel(int *d_img, size_t pitch, float lower_x, float lower_y, float step_x, float step_y, int width, int height, int max_iter)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float c_re = lower_x + x * step_x;
    float c_im = lower_y + y * step_y;

    float z_re = c_re;
    float z_im = c_im;
    int i;

    for (i = 0; i < max_iter; ++i)
    {
        if (z_re * z_re + z_im * z_im > 4.f)
            break;

        float new_re = (z_re * z_re) - (z_im * z_im);
        float new_im = 2.f * z_re * z_im;
        
        z_re = c_re + new_re;
        z_im = c_im + new_im;
    }

    char *row_ptr = (char*)d_img + y * pitch;
    int *pixel_ptr = (int*)row_ptr;
    
    pixel_ptr[x] = i;
}

void host_fe(float upper_x, float upper_y, float lower_x, float lower_y, int *img, int res_x, int res_y, int max_iterations)
{
    int num_pixels = res_x * res_y;
    size_t size = num_pixels * sizeof(int);

    int *h_img;
    cudaHostAlloc((void**)&h_img, size, cudaHostAllocDefault);

    int *d_img;
    size_t pitch;  
    cudaMallocPitch((void**)&d_img, &pitch, res_x * sizeof(int), res_y);
    dim3 blockSize(16, 16);
    dim3 gridSize((res_x + blockSize.x - 1) / blockSize.x, 
                  (res_y + blockSize.y - 1) / blockSize.y);

    float step_x = (upper_x - lower_x) / (float)res_x;
    float step_y = (upper_y - lower_y) / (float)res_y;
    
    mandel_kernel<<<gridSize, blockSize>>>(d_img, pitch, lower_x, lower_y, step_x, step_y, res_x, res_y, max_iterations);

    cudaMemcpy2D(h_img,
                res_x * sizeof(int),
                d_img,
                pitch,
                res_x * sizeof(int),
                res_y,
                cudaMemcpyDeviceToHost);

    memcpy(img, h_img, size);

    cudaFree(d_img);
    cudaFreeHost(h_img);
}
