#import <Metal/Metal.h>
#include <stdbool.h>

bool mlx_bridge_has_metal_device(void) {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    return dev != nil;
  }
}
