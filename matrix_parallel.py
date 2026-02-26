import numpy as np
import time
from multiprocessing import Pool, cpu_count

# ===============================
# Sequential Matrix Multiplication
# ===============================
def sequential_matrix_multiply(A, B):
    result = np.zeros((A.shape[0], B.shape[1]))
    for i in range(A.shape[0]):
        for j in range(B.shape[1]):
            for k in range(B.shape[0]):
                result[i][j] += A[i][k] * B[k][j]
    return result


# ===============================
# Parallel Worker
# ===============================
def multiply_row(args):
    A_row, B = args
    return np.dot(A_row, B)


# ===============================
# Parallel Matrix Multiplication
# ===============================
def parallel_matrix_multiply(A, B):
    with Pool(cpu_count()) as pool:
        result = pool.map(multiply_row, [(A[i], B) for i in range(A.shape[0])])
    return np.array(result)


# ===============================
# MAIN PROGRAM
# ===============================
if __name__ == "__main__":

    print("===== PARALLEL MATRIX COMPUTING TEST =====\n")

    size = 200   # bisa diubah ke 300 / 500 untuk test lebih berat

    print(f"Matrix Size: {size} x {size}")
    print(f"CPU Cores Used: {cpu_count()}\n")

    A = np.random.rand(size, size)
    B = np.random.rand(size, size)

    # Sequential Run
    start = time.time()
    seq_result = sequential_matrix_multiply(A, B)
    end = time.time()
    seq_time = end - start

    print("Sequential Time:", seq_time)

    # Parallel Run
    start = time.time()
    par_result = parallel_matrix_multiply(A, B)
    end = time.time()
    par_time = end - start

    print("Parallel Time:", par_time)

    # Speedup
    speedup = seq_time / par_time
    print("\nSpeedup:", speedup)

    print("\n===== DONE =====")