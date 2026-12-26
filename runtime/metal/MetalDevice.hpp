#pragma once

#import <Metal/Metal.h>

namespace splash::metal {

// Asking WindowServer to choose a default can leave a dead-name port per
// process. With one GPU there is no choice to make.
inline NS_RETURNS_RETAINED id<MTLDevice> systemDevice() {
    auto devices = MTLCopyAllDevices();
    return devices.count == 1 ? devices.firstObject : MTLCreateSystemDefaultDevice();
}

} // namespace splash::metal
