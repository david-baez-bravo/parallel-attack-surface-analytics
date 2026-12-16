CC      = gcc
MPICC   = mpicc
NVCC    = nvcc
CFLAGS  = -O3 -march=native -std=gnu11 -Wall
NVFLAGS = -O3 -arch=sm_86 -std=c++17

BIN = bin
CPU = $(BIN)/bfs_seq $(BIN)/bfs_omp $(BIN)/bfs_mpi $(BIN)/pr_seq $(BIN)/pr_omp $(BIN)/pr_mpi
GPU = $(BIN)/bfs_cuda $(BIN)/pr_cuda

all: tools/snap_to_csr $(CPU) $(GPU)
cpu: tools/snap_to_csr $(CPU)

tools/snap_to_csr: tools/snap_to_csr.c src/graph.h
	$(CC) $(CFLAGS) -o $@ $<
$(BIN)/%_seq: src/%_seq.c src/graph.h | $(BIN)
	$(CC) $(CFLAGS) -o $@ $<
$(BIN)/%_omp: src/%_omp.c src/graph.h | $(BIN)
	$(CC) $(CFLAGS) -fopenmp -o $@ $<
$(BIN)/%_mpi: src/%_mpi.c src/graph.h | $(BIN)
	$(MPICC) $(CFLAGS) -fopenmp -o $@ $<
$(BIN)/%_cuda: src/%_cuda.cu src/graph.h | $(BIN)
	$(NVCC) $(NVFLAGS) -o $@ $<
$(BIN):
	mkdir -p $(BIN)
clean:
	rm -rf $(BIN) tools/snap_to_csr
.PHONY: all cpu clean
