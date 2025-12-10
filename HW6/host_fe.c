#include "host_fe.h"
#include "helper.h"
#include <stdio.h>
#include <stdlib.h>
#define GROUP_SIZE 8

void host_fe(int filter_width,
             float *filter,
             int image_height,
             int image_width,
             float *input_image,
             float *output_image,
             cl_device_id *device,
             cl_context *context,
             cl_program *program)
{
    cl_int status;
    int filter_size = filter_width * filter_width * sizeof(float);
    int image_size = image_height * image_width * sizeof(float);
    cl_mem d_input_img = clCreateBuffer(
        *context,              
        CL_MEM_READ_ONLY,       
        image_size,             
        NULL, 
        &status
    );
    cl_mem d_filter = clCreateBuffer(*context, CL_MEM_READ_ONLY, filter_size, NULL, &status);
    cl_mem d_output_img = clCreateBuffer(*context, CL_MEM_WRITE_ONLY, image_size, NULL, &status);
    cl_command_queue command_queue = clCreateCommandQueue(*context, *device, 0, NULL);
    status = clEnqueueWriteBuffer(
        command_queue,          
        d_input_img,           
        CL_TRUE,               
        0,                    
        image_size,            
        input_image,          
        0, NULL, NULL         
    );

    status = clEnqueueWriteBuffer(command_queue, d_filter, CL_TRUE, 0, filter_size, filter, 0, NULL, NULL);
    cl_kernel kernel = clCreateKernel(*program, "convolution", NULL);
    clSetKernelArg(kernel, 0, sizeof(int), &filter_width);
    clSetKernelArg(kernel, 1, sizeof(cl_mem), &d_filter);
    clSetKernelArg(kernel, 2, sizeof(cl_mem), &d_input_img);
    clSetKernelArg(kernel, 3, sizeof(cl_mem), &d_output_img);

    size_t global_work[] = {image_width, image_height};
    size_t work_group[] = {GROUP_SIZE, GROUP_SIZE};
    clEnqueueNDRangeKernel(command_queue, kernel, 2, NULL, global_work, work_group, 0, NULL, NULL);

    clEnqueueReadBuffer(command_queue, d_output_img, CL_TRUE, 0, image_size, output_image, 0, NULL, NULL);
    clReleaseKernel(kernel);
    clReleaseMemObject(d_filter);
    clReleaseMemObject(d_input_img);
    clReleaseMemObject(d_output_img);
    clReleaseCommandQueue(command_queue);
}
