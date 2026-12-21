NVCC := nvcc
ARCH := sm_86

# Tile parameters (compile-time). Override: make clean && make BM=64 BN=64 BK=16 tM=4 tN=4
BM ?= 256
BN ?= 64
BK ?= 16
tM ?= 8
tN ?= 4
DEFINES := -DBM=$(BM) -DBN=$(BN) -DBK=$(BK) -DtM=$(tM) -DtN=$(tN)

NVCCFLAGS := -O2 -lineinfo -arch=$(ARCH) -std=c++17 -Iinclude $(DEFINES) -Xptxas -v

TARGET  := gemm
SRC_DIR := src
BUILD   := build
SRCS    := $(wildcard $(SRC_DIR)/*.cu $(SRC_DIR)/*.cpp)
OBJS    := $(patsubst $(SRC_DIR)/%,$(BUILD)/%.o,$(SRCS))
HEADERS := $(wildcard include/*.cuh)

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(OBJS)
	$(NVCC) $(NVCCFLAGS) $^ -o $@

# every file goes through nvcc as CUDA (-x cu): the headers contain device code
$(BUILD)/%.o: $(SRC_DIR)/% $(HEADERS)
	@mkdir -p $(BUILD)
	$(NVCC) $(NVCCFLAGS) -x cu -c $< -o $@

# usage: make run M=500 N=600 K=700
run: $(TARGET)
	./$(TARGET) $(or $(M),500) $(or $(N),600) $(or $(K),700)

clean:
	rm -rf $(TARGET) $(BUILD)
