__kernel void convolution(const int filter_width,
                          __constant const float *restrict filter,
                          __global const float *restrict input_image,
                          __global float *restrict outputImage) {
    int pixelX = get_global_id(0);
    int pixelY = get_global_id(1);
    int image_width = get_global_size(0);
    int image_height = get_global_size(1);
    int half_filter_width = filter_width >> 1;

    float sum = 0;
    
    for (int i = -half_filter_width; i <= half_filter_width; i++) {
        int clampedY = clamp(pixelY + i, 0, image_height - 1);
        
        for (int j = -half_filter_width; j <= half_filter_width; j++) {
            int clampedX = clamp(pixelX + j, 0, image_width - 1);
            
            float imageValue = input_image[clampedY * image_width + clampedX] ;
            float filterValue = filter[(i + half_filter_width) * filter_width + j + half_filter_width];
            sum = mad(imageValue, filterValue, sum);
        }
    }
    outputImage[pixelY * image_width + pixelX] = sum;
}