NVCC := nvcc
ARCH := sm_86

# block size (single block, N <= SEGSIZE). Override: make clean && make SEGSIZE=512
SEGSIZE ?= 256

NVCCFLAGS := -O2 -lineinfo -arch=$(ARCH) -std=c++17 -Iinclude -DSEGSIZE=$(SEGSIZE) -Xptxas -v

TARGET  := scan
SRC_DIR := src
BUILD   := build
SRCS    := $(wildcard $(SRC_DIR)/*.cu $(SRC_DIR)/*.cpp)
OBJS    := $(patsubst $(SRC_DIR)/%,$(BUILD)/%.o,$(SRCS))
HEADERS := $(wildcard include/*.cuh)

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(OBJS)
	$(NVCC) $(NVCCFLAGS) $^ -o $@

# every file goes through nvcc as CUDA (-x cu)
$(BUILD)/%.o: $(SRC_DIR)/% $(HEADERS)
	@mkdir -p $(BUILD)
	$(NVCC) $(NVCCFLAGS) -x cu -c $< -o $@

# usage: make run N=200
run: $(TARGET)
	./$(TARGET) $(or $(N),$(SEGSIZE))

clean:
	rm -rf $(TARGET) $(BUILD)
