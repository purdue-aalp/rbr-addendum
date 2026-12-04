# Self-contained build of the OptiX RT-unit slot probe. Needs CUDA (12.x/13.x) and the OptiX SDK headers (9.0 used here).
#   make OPTIX=/path/to/NVIDIA-OptiX-SDK-9.0.0-linux64-x86_64 [SM_ARCH=sm_120]
OPTIX   ?= $(HOME)/Optix/NVIDIA-OptiX-SDK-9.0.0-linux64-x86_64
CUDA    ?= /usr/local/cuda
NVCC    ?= $(CUDA)/bin/nvcc
SM_ARCH ?= sm_120
all: optix_slots slots_device.optixir
optix_slots: optix_slots.cu slots_params.h
	$(NVCC) -O2 -std=c++17 -arch=$(SM_ARCH) -I$(OPTIX)/include -o $@ optix_slots.cu -lcuda
slots_device.optixir: slots_device.cu slots_params.h
	$(NVCC) -optix-ir -arch=$(SM_ARCH) -O3 -std=c++17 -I$(OPTIX)/include -o $@ slots_device.cu
slots_device_g.optixir: slots_device.cu slots_params.h   # only for DEBUG=1 (the SDK sample's Debug build setting)
	$(NVCC) -optix-ir -arch=$(SM_ARCH) -G -std=c++17 -I$(OPTIX)/include -o $@ slots_device.cu
clean:
	rm -f optix_slots slots_device.optixir slots_device_g.optixir
.PHONY: all clean
