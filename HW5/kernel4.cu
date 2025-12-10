#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

__launch_bounds__(256, 4)
__global__ void mandel_kernel_optimized(int * __restrict__ d_img, int width, int height, int max_iter, 
                                        float lower_x, float lower_y, float step_x, float step_y)
{
    for (int y = blockIdx.x; y < height; y += gridDim.x) {
        
        float c_im = lower_y + y * step_y;
        int row_offset = y * width; 

        for (int x = threadIdx.x; x < width; x += blockDim.x) {
            
            float c_re = lower_x + x * step_x;
            float z_re = c_re;
            float z_im = c_im;
            
            int i = 0;
            
            #pragma unroll 16
            for (; i < max_iter; ++i) {
                float z_re_sq = z_re * z_re;
                float z_im_sq = z_im * z_im;
                
                if (z_re_sq + z_im_sq > 4.f) break;
                
                float new_im = 2.f * z_re * z_im + c_im;
                z_re = z_re_sq - z_im_sq + c_re;
                z_im = new_im;
            }
            d_img[row_offset + x] = i;
        }
    }
}

void host_fe(float upper_x, float upper_y, float lower_x, float lower_y,
             int *img, int res_x, int res_y, int max_iterations)
{
    int num_pixels = res_x * res_y;
    size_t size_bytes = num_pixels * sizeof(int);

    static int *d_img_cached = nullptr;
    static size_t d_capacity_bytes = 0;

    if (size_bytes > d_capacity_bytes) {
        cudaMallocAsync(&d_img_cached, size_bytes, 0);
        d_capacity_bytes = size_bytes;
    }

    int *d_img = d_img_cached;

    dim3 blockSize(256, 1);
    dim3 gridSize(1024, 1);

    float step_x = (upper_x - lower_x) / (float)res_x;
    float step_y = (upper_y - lower_y) / (float)res_y;

    mandel_kernel_optimized<<<gridSize, blockSize, 0, 0>>>(
        d_img, res_x, res_y, max_iterations,
        lower_x, lower_y, step_x, step_y
    );

    cudaMemcpyAsync(img, d_img, size_bytes, cudaMemcpyDeviceToHost, 0);
    cudaStreamSynchronize(0);

}