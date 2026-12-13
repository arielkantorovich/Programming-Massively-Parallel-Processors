NVCC      := nvcc
ARCH      := sm_86
# kernel parameters, override with: make clean && make NUM_BINS=256 COARSE_FACTOR=8
NUM_BINS      ?= 256
COARSE_FACTOR ?= 4
AGGREGATED_COARSE_FACTOR ?= 64
DEFINES    := -DNUM_BINS=$(NUM_BINS) -DCOARSE_FACTOR=$(COARSE_FACTOR) -DAGGREGATED_COARSE_FACTOR=$(AGGREGATED_COARSE_FACTOR)
NVCCFLAGS := -O2 -lineinfo -arch=$(ARCH) -std=c++17 -Iinclude $(DEFINES) -Xptxas -v
OPENCV_PREFIX ?= /usr/local
OPENCV_CFLAGS := -I$(OPENCV_PREFIX)/include/opencv4
OPENCV_LIBS   := -L$(OPENCV_PREFIX)/lib -Xlinker -rpath=$(OPENCV_PREFIX)/lib \
                 -lopencv_core -lopencv_imgcodecs -lopencv_imgproc

TARGET   := histo
SRC_DIR  := src
BUILD    := build
SRCS     := $(wildcard $(SRC_DIR)/*.cu $(SRC_DIR)/*.cpp)
OBJS     := $(patsubst $(SRC_DIR)/%,$(BUILD)/%.o,$(SRCS))
HEADERS  := $(wildcard include/*.cuh)

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(OBJS)
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(OPENCV_LIBS)

# every file is compiled with nvcc: the headers contain __global__ and <cuda/atomic>
$(BUILD)/%.o: $(SRC_DIR)/% $(HEADERS)
	@mkdir -p $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(OPENCV_CFLAGS) -c $< -o $@

# usage: make run IMG=path/to/image.jpg ALGO=0   (0 = Naive, 1 = Privatized)
run: $(TARGET)
	./$(TARGET) $(IMG) $(or $(ALGO),0)

clean:
	rm -rf $(TARGET) $(BUILD)
