#include <iostream>
#include <fstream>
#include <string>
#include <omp.h>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iomanip>

const double MIN_TIMING_SECONDS = 0.05;

bool read_matrix(const std::string &file_name, float *&matrix, uint32_t &rows, uint32_t &cols)
{
    std::ifstream file(file_name);
    if (!file)
    {
        std::cerr << "Failed to open " << file_name << std::endl;
        return false;
    }

    if (!(file >> rows >> cols))
    {
        std::cerr << "Failed to read matrix dimensions from " << file_name << std::endl;
        return false;
    }

    matrix = new float[rows * cols];
    for (uint32_t i = 0; i < rows * cols; i++)
    {
        if (!(file >> matrix[i]))
        {
            std::cerr << "Failed to read matrix value " << i << " from " << file_name << std::endl;
            delete[] matrix;
            matrix = nullptr;
            return false;
        }
    }

    return true;
}

bool write_matrix(const std::string &file_name, const float *matrix, uint32_t rows, uint32_t cols)
{
    std::ofstream file(file_name);
    if (!file)
    {
        std::cerr << "Failed to open " << file_name << " for writing" << std::endl;
        return false;
    }

    file << rows << " " << cols << "\n";
    file << std::fixed << std::setprecision(2);
    for (uint32_t i = 0; i < rows; i++)
    {
        for (uint32_t j = 0; j < cols; j++)
        {
            if (j > 0)
            {
                file << " ";
            }
            file << matrix[i * cols + j];
        }
        file << "\n";
    }

    return true;
}

void naive_matmul(float *C, float *A, float *B, uint32_t m, uint32_t n, uint32_t p)
{
    std::fill(C, C + m * p, 0.0f);

    for (uint32_t i = 0; i < m; i++)
    {
        for (uint32_t j = 0; j < p; j++)
        {
            for (uint32_t k = 0; k < n; k++)
            {
                C[i * p + j] += A[i * n + k] * B[k * p + j];
            }
        }
    }
}

void blocked_matmul(float *C, float *A, float *B, uint32_t m, uint32_t n, uint32_t p, uint32_t block_size)
{
    std::fill(C, C + m * p, 0.0f);

    for (uint32_t ii = 0; ii < m; ii += block_size)
    {
        for (uint32_t kk = 0; kk < n; kk += block_size)
        {
            for (uint32_t jj = 0; jj < p; jj += block_size)
            {
                const uint32_t i_end = std::min(ii + block_size, m);
                const uint32_t k_end = std::min(kk + block_size, n);
                const uint32_t j_end = std::min(jj + block_size, p);

                for (uint32_t i = ii; i < i_end; i++)
                {
                    for (uint32_t k = kk; k < k_end; k++)
                    {
                        const float a = A[i * n + k];
                        for (uint32_t j = jj; j < j_end; j++)
                        {
                            C[i * p + j] += a * B[k * p + j];
                        }
                    }
                }
            }
        }
    }
}

void parallel_matmul(float *C, float *A, float *B, uint32_t m, uint32_t n, uint32_t p)
{
    std::fill(C, C + m * p, 0.0f);

#pragma omp parallel for schedule(static)
    for (int i = 0; i < static_cast<int>(m); i++)
    {
        for (uint32_t j = 0; j < p; j++)
        {
            for (uint32_t k = 0; k < n; k++)
            {
                C[i * p + j] += A[i * n + k] * B[k * p + j];
            }
        }
    }
}

bool validate_result(const std::string &result_file, const std::string &reference_file)
{
    float *result = nullptr;
    float *reference = nullptr;
    uint32_t result_rows = 0;
    uint32_t result_cols = 0;
    uint32_t reference_rows = 0;
    uint32_t reference_cols = 0;

    if (!read_matrix(result_file, result, result_rows, result_cols) ||
        !read_matrix(reference_file, reference, reference_rows, reference_cols))
    {
        delete[] result;
        delete[] reference;
        return false;
    }

    if (result_rows != reference_rows || result_cols != reference_cols)
    {
        std::cerr << "Dimension mismatch: result is " << result_rows << "x" << result_cols
                  << ", reference is " << reference_rows << "x" << reference_cols << std::endl;
        delete[] result;
        delete[] reference;
        return false;
    }

    const float epsilon = 5e-2f;
    const uint32_t count = result_rows * result_cols;
    for (uint32_t i = 0; i < count; i++)
    {
        const float diff = std::fabs(result[i] - reference[i]);
        if (diff > epsilon)
        {
            std::cerr << "Value mismatch at index " << i << ": result=" << result[i]
                      << ", reference=" << reference[i] << ", diff=" << diff << std::endl;
            delete[] result;
            delete[] reference;
            return false;
        }
    }

    delete[] result;
    delete[] reference;
    return true;
}

int main(int argc, char *argv[])
{
    if (argc != 2)
    {
        std::cerr << "Usage: " << argv[0] << " <case_number>" << std::endl;
        return 1;
    }

    int case_number = std::atoi(argv[1]);
    if (case_number < 0 || case_number > 9)
    {
        std::cerr << "Case number must be between 0 and 9" << std::endl;
        return 1;
    }

    // Construct file paths
    std::string folder = "data/" + std::to_string(case_number) + "/";
    std::string input0_file = folder + "input0.raw";
    std::string input1_file = folder + "input1.raw";
    std::string result_file = folder + "result.raw";
    std::string reference_file = folder + "output.raw";

    float *A = nullptr;
    float *B = nullptr;
    uint32_t m = 0;
    uint32_t n = 0;
    uint32_t b_rows = 0;
    uint32_t p = 0;

    if (!read_matrix(input0_file, A, m, n))
    {
        return 1;
    }

    if (!read_matrix(input1_file, B, b_rows, p))
    {
        delete[] A;
        return 1;
    }

    if (n != b_rows)
    {
        std::cerr << "Incompatible matrix dimensions: A is " << m << "x" << n
                  << ", B is " << b_rows << "x" << p << std::endl;
        delete[] A;
        delete[] B;
        return 1;
    }

    // Allocate memory for result matrices
    float *C_naive = new float[m * p];
    float *C_blocked = new float[m * p];
    float *C_parallel = new float[m * p];

    double start_time = omp_get_wtime();
    double elapsed_time = 0.0;
    int timing_repetitions = 0;
    do
    {
        naive_matmul(C_naive, A, B, m, n, p);
        timing_repetitions++;
        elapsed_time = omp_get_wtime() - start_time;
    } while (elapsed_time < MIN_TIMING_SECONDS);
    double naive_time = elapsed_time / timing_repetitions;

    if (!write_matrix(result_file, C_naive, m, p))
    {
        delete[] A;
        delete[] B;
        delete[] C_naive;
        delete[] C_blocked;
        delete[] C_parallel;
        return 1;
    }

    // Validate naive result
    bool naive_correct = validate_result(result_file, reference_file);
    if (!naive_correct)
    {
        std::cerr << "Naive result validation failed for case " << case_number << std::endl;
    }

    start_time = omp_get_wtime();
    elapsed_time = 0.0;
    timing_repetitions = 0;
    do
    {
        blocked_matmul(C_blocked, A, B, m, n, p, 32);
        timing_repetitions++;
        elapsed_time = omp_get_wtime() - start_time;
    } while (elapsed_time < MIN_TIMING_SECONDS);
    double blocked_time = elapsed_time / timing_repetitions;

    if (!write_matrix(result_file, C_blocked, m, p))
    {
        delete[] A;
        delete[] B;
        delete[] C_naive;
        delete[] C_blocked;
        delete[] C_parallel;
        return 1;
    }

    // Validate blocked result
    bool blocked_correct = validate_result(result_file, reference_file);
    if (!blocked_correct)
    {
        std::cerr << "Blocked result validation failed for case " << case_number << std::endl;
    }

    start_time = omp_get_wtime();
    elapsed_time = 0.0;
    timing_repetitions = 0;
    do
    {
        parallel_matmul(C_parallel, A, B, m, n, p);
        timing_repetitions++;
        elapsed_time = omp_get_wtime() - start_time;
    } while (elapsed_time < MIN_TIMING_SECONDS);
    double parallel_time = elapsed_time / timing_repetitions;

    if (!write_matrix(result_file, C_parallel, m, p))
    {
        delete[] A;
        delete[] B;
        delete[] C_naive;
        delete[] C_blocked;
        delete[] C_parallel;
        return 1;
    }

    // Validate parallel result
    bool parallel_correct = validate_result(result_file, reference_file);
    if (!parallel_correct)
    {
        std::cerr << "Parallel result validation failed for case " << case_number << std::endl;
    }

    // Print performance results
    std::cout << std::fixed << std::setprecision(9);
    std::cout << "Case " << case_number << " (" << m << "x" << n << "x" << p << "):\n";
    std::cout << "Naive time: " << naive_time << " seconds\n";
    std::cout << "Blocked time: " << blocked_time << " seconds\n";
    std::cout << "Parallel time: " << parallel_time << " seconds\n";
    std::cout << "Blocked speedup: " << (naive_time / blocked_time) << "x\n";
    std::cout << "Parallel speedup: " << (naive_time / parallel_time) << "x\n";

    // Clean up
    delete[] A;
    delete[] B;
    delete[] C_naive;
    delete[] C_blocked;
    delete[] C_parallel;

    return 0;
}
