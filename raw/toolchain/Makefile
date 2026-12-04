# The runner: a plain CUDA driver-API launcher for the spliced cubin (loads the TLAS/BLAS files at fixed VAs, launches, dumps records).
CUDA ?= /usr/local/cuda
ttu_runner_link: ttu_runner_link.cpp
	g++ -O2 ttu_runner_link.cpp -o ttu_runner_link -I$(CUDA)/include -L$(CUDA)/lib64 -lcuda
clean:
	rm -f ttu_runner_link
.PHONY: clean
