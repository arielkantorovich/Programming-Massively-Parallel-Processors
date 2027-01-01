NVCC := nvcc
ARCH := sm_86
OPENCV_PREFIX ?= /usr/local

NVCCFLAGS := -O2 -lineinfo -arch=$(ARCH) -std=c++17 -Iinclude -I$(OPENCV_PREFIX)/include/opencv4
LIBS      := -L$(OPENCV_PREFIX)/lib -Xlinker -rpath=$(OPENCV_PREFIX)/lib \
             -lopencv_core -lopencv_imgcodecs -lopencv_imgproc

TARGET  := resize
SRCS    := $(wildcard src/*.cu src/*.cpp)
OBJS    := $(patsubst src/%,build/%.o,$(SRCS))
HEADERS := $(wildcard include/*.cuh)

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(OBJS)
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(LIBS)

build/%.o: src/% $(HEADERS)
	@mkdir -p build
	$(NVCC) $(NVCCFLAGS) -x cu -c $< -o $@

# usage: make run IMG=aux/lenna.jpg W=640 H=480
run: $(TARGET)
	./$(TARGET) $(or $(IMG),aux/lenna.jpg) $(or $(W),640) $(or $(H),480)

clean:
	rm -rf $(TARGET) build
