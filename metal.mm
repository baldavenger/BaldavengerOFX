#import <Metal/Metal.h>
extern const char *kernelSource;
int main() {
 @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) { NSLog(@"Metal unavailable"); return 2; }
    NSError *err = nil;
    MTLCompileOptions *opts = [MTLCompileOptions new]; opts.mathMode = MTLMathModeFast; id<MTLLibrary> lib = [device newLibraryWithSource:@(kernelSource) options:opts error:&err];
    if (!lib || !lib.functionNames.count) { NSLog(@"%@",err); return 1; }
    for (NSString *name in lib.functionNames) {
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        if (!fn) { NSLog(@"%@ %@",name,err); return 1; }
        if (![device newComputePipelineStateWithFunction:fn error:&err]) {
            NSLog(@"%@ %@",name,err); return 1;
        }
    }
    printf("%s %lu OK\n",device.name.UTF8String,(unsigned long)lib.functionNames.count);
 }
}
