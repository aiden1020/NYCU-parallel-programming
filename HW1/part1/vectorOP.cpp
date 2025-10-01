#include "PPintrin.h"

// implementation of absSerial(), but it is vectorized using PP intrinsics
void absVector(float *values, float *output, int N)
{
  __pp_vec_float x;
  __pp_vec_float result;
  __pp_vec_float zero = _pp_vset_float(0.f);
  __pp_mask maskAll, maskIsNegative, maskIsNotNegative;

  //  Note: Take a careful look at this loop indexing.  This example
  //  code is not guaranteed to work when (N % VECTOR_WIDTH) != 0.
  //  Why is that the case?
  for (int i = 0; i < N; i += VECTOR_WIDTH)
  {

    // All ones
    maskAll = _pp_init_ones();

    // All zeros
    maskIsNegative = _pp_init_ones(0);

    // Load vector of values from contiguous memory addresses
    _pp_vload_float(x, values + i, maskAll); // x = values[i];

    // Set mask according to predicate
    _pp_vlt_float(maskIsNegative, x, zero, maskAll); // if (x < 0) {

    // Execute instruction using mask ("if" clause)
    _pp_vsub_float(result, zero, x, maskIsNegative); //   output[i] = -x;

    // Inverse maskIsNegative to generate "else" mask
    maskIsNotNegative = _pp_mask_not(maskIsNegative); // } else {

    // Execute instruction ("else" clause)
    _pp_vload_float(result, values + i, maskIsNotNegative); //   output[i] = x; }

    // Write results back to memory
    _pp_vstore_float(output + i, result, maskAll);
  }
}

void clampedExpVector(float *values, int *exponents, float *output, int N)
{
  //
  // PP STUDENTS TODO: Implement your vectorized version of
  // clampedExpSerial() here.
  //
  // Your solution should work for any value of
  // N and VECTOR_WIDTH, not just when VECTOR_WIDTH divides N
  //
  __pp_vec_float x;
  __pp_vec_int y;
  __pp_vec_float result;
  __pp_vec_int zero = _pp_vset_int(0);
  __pp_vec_int one = _pp_vset_int(1);
  __pp_vec_float max = _pp_vset_float(9.999999f);

  __pp_mask maskIsNegative, maskIsNotNegative;

  for (int i = 0; i < N; i += VECTOR_WIDTH)
  {
    int remaining_elements = N - i;
    int width = (remaining_elements < VECTOR_WIDTH) ? remaining_elements : VECTOR_WIDTH;
   

    // All ones
    __pp_mask mask = _pp_init_ones(width);

    // All zeros
    maskIsNegative = _pp_init_ones(0);

    // Load vector of values from contiguous memory addresses
    _pp_vload_float(x, values + i, mask);  // x = values[i];
    _pp_vload_int(y, exponents + i, mask); // y = exponents[i];

    _pp_veq_int(maskIsNegative, y, zero, mask); // if (y == 0) {

    _pp_vset_float(result, 1.f, maskIsNegative); // output[i] = 1.f;

    // Inverse maskIsNegative to generate "else" mask
    maskIsNotNegative = _pp_mask_not(maskIsNegative); // } else {

    __pp_vec_float tmp_result;
    __pp_vec_int count;
    _pp_vmove_float(tmp_result, x, maskIsNotNegative);
    _pp_vsub_int(count, y, one, maskIsNotNegative);
    __pp_mask active_mask = maskIsNotNegative;
    _pp_vgt_int(active_mask, count, zero, maskIsNotNegative); // active_mask = (count > 0)

    while (_pp_cntbits(active_mask) > 0)
    {
      _pp_vmult_float(tmp_result, tmp_result, x, active_mask);
      _pp_vsub_int(count, count, one, active_mask);
      _pp_vgt_int(active_mask, count, zero, active_mask);
    }

    _pp_vmove_float(result, tmp_result, maskIsNotNegative);

    __pp_mask clampMask;
    _pp_vgt_float(clampMask, result, max, mask);

    _pp_vset_float(result, 9.999999f, clampMask);

    _pp_vstore_float(output + i, result, mask);
  }
}



// returns the sum of all elements in values
// You can assume N is a multiple of VECTOR_WIDTH
// You can assume VECTOR_WIDTH is a power of 2
float arraySumVector(float *values, int N)
{

  //
  // PP STUDENTS TODO: Implement your vectorized version of arraySumSerial here
  //
  __pp_vec_float sum = _pp_vset_float(0.f);
  __pp_mask mask;
  for (int i = 0; i < N; i += VECTOR_WIDTH)
  {
    __pp_mask mask = _pp_init_ones(N);
    __pp_vec_float x;
    _pp_vload_float(x, values + i, mask);
    _pp_vadd_float(sum, sum, x, mask);
  }
  for (int width = VECTOR_WIDTH / 2; width > 0; width /= 2)
  {
    __pp_vec_float temp;
    _pp_interleave_float(temp, sum);
    _pp_hadd_float(sum, temp);
  }
  return sum.value[0];
}
