# Image resize with CUDA

Nearest neighbor resize on the GPU, compared with OpenCV.

## Compile

Inside the Docker container (needs CUDA and OpenCV in `/usr/local`):

```
make
```

If OpenCV is somewhere else: `make OPENCV_PREFIX=/usr`

## Run

```
./resize <image> <width> <height>
```

Example:

```
./resize aux/lenna.jpg 640 480
```

```
225 x 225 -> 640 x 480: 0 of 921600 values differ (0.00%)
```

The two results are saved as `result_cuda.png` and `result_opencv.png`.

For some sizes a small number of values differ, because of rounding when a position falls on the border between two source pixels.
