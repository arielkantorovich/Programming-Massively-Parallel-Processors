NVCC      := nvcc
ARCH      := sm_86
NVCCFLAGS := -O2 -lineinfo -arch=$(ARCH) -std=c++17 -Iinclude -Xptxas -v

TARGET   := reduce
SRC_DIR  := src
BUILD    := build
SRCS     := $(wildcard $(SRC_DIR)/*.cu $(SRC_DIR)/*.cpp)
OBJS     := $(patsubst $(SRC_DIR)/%,$(BUILD)/%.o,$(SRCS))
HEADERS  := $(wildcard include/*.cuh)

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(OBJS)
	$(NVCC) $(NVCCFLAGS) $^ -o $@

# every file goes through nvcc as CUDA (-x cu): the headers contain device code (threadIdx, shuffles)
$(BUILD)/%.o: $(SRC_DIR)/% $(HEADERS)
	@mkdir -p $(BUILD)
	$(NVCC) $(NVCCFLAGS) -x cu -c $< -o $@

# usage: make run N=16777216 ALGO=all THREADS=256 ITERS=50
run: $(TARGET)
	./$(TARGET) $(or $(N),16777216) $(or $(ALGO),all) $(or $(THREADS),256) $(or $(ITERS),50)

clean:
	rm -rf $(TARGET) $(BUILD)
