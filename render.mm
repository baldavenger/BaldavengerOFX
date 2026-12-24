#import <Metal/Metal.h>
#include <cmath>
#ifdef FILM
void RunMetalKernel(void*,float*,float*,int,int,float*,float*,float*,float*,float*,float*,float*,int);
#else
void RunMetalKernel(void*,const float*,float*,int,int,int,int*,int,float*);
#endif
int main() {
 @autoreleasepool {
    auto device = MTLCreateSystemDefaultDevice();
    auto q = [device newCommandQueue];
    if (!q) return 2;
    constexpr int w=257,h=64,n=w*h*4;
    auto src=[device newBufferWithLength:n*sizeof(float) options:MTLResourceStorageModeShared];
    auto dst=[device newBufferWithLength:n*sizeof(float) options:MTLResourceStorageModeShared];
    auto a=(float*)src.contents, b=(float*)dst.contents;
    for(int i=0;i<n;i++) a[i]=i%4==3?1.f:.1f+.6f*(i%257)/257;
    for(int k=0;k<2;k++){
        for(int i=0;i<n;i++) b[i]=NAN;
#ifdef FILM
        float zero[3]={},one[]={1,1,1},pivot[]={.2,.8,.5},exp[]={5.f*k,5.f*k,5.f*k};
        RunMetalKernel((void*)q,(float*)src,(float*)dst,w,h,exp,one,one,zero,zero,zero,pivot,0);
#else
        int flags[4]={};
        float scales[]={0,6500,0,0,0,1,1,1,0,0,0,0,1,.05f*k,.05f*k,.05f*k,1,1,1,0,1};
        RunMetalKernel((void*)q,(float*)src,(float*)dst,w,h,0,flags,0,scales);
#endif
        auto fence=[q commandBuffer];
        [fence commit]; [fence waitUntilCompleted];
        for(int i=0;i<n;i++) if(i%4!=3 && !(fabs(b[i]-a[i]-.05f*k)<.0001f)){
            printf("Mismatch at %d: %f -> %f\n",i,a[i],b[i]); return 1;
        }
    }
    puts("RGB OK");
 }
}
