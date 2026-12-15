#import <AVFoundation/AVFoundation.h>
#import <Metal/Metal.h>
#import <VideoToolbox/VideoToolbox.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <unistd.h>
using namespace std;

using Texture = id<MTLTexture>;
using Kernel = id<MTLComputePipelineState>;

static void require(bool test, NSString *message, NSError *error=nil) {
    if (test) return;
    fprintf(stderr, "%s%s%s\n", message.UTF8String, error ? ": " : "",
            error ? error.localizedDescription.UTF8String : "");
    exit(1);
}

static NSDictionary *attributes() {
    return @{(id)kCVPixelBufferPixelFormatTypeKey:@(kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange),
             (id)kCVPixelBufferMetalCompatibilityKey:@YES,
             (id)kCVPixelBufferIOSurfacePropertiesKey:@{}};
}

struct Surfaces {
    CVMetalTextureRef planes[2]={};
    Texture y,uv;
    void open(CVMetalTextureCacheRef cache, CVPixelBufferRef buffer) {
        require(buffer && CVPixelBufferGetPixelFormatType(buffer)==kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
                @"Cannot decode 10-bit video-range YUV 4:2:0");
        for (int i=0;i<2;++i) {
            auto fmt=i ? MTLPixelFormatRG16Unorm : MTLPixelFormatR16Unorm;
            auto status=CVMetalTextureCacheCreateTextureFromImage(NULL,cache,buffer,NULL,fmt,
                CVPixelBufferGetWidthOfPlane(buffer,i),CVPixelBufferGetHeightOfPlane(buffer,i),i,&planes[i]);
            require(status==0,@"Failed to map a video surface to Metal");
        }
        y=CVMetalTextureGetTexture(planes[0]);
        uv=CVMetalTextureGetTexture(planes[1]);
    }
    ~Surfaces(){ for(auto t:planes) if(t) CFRelease(t); }
};

struct Frame {
    Texture src,uv,pyramid[5],left,right;
    CMTime time;
};

struct Writer {
    AVAssetWriter *writer;
    AVAssetWriterInput *input;
    AVAssetWriterInputPixelBufferAdaptor *adaptor;
    NSString *temp,*output;

    void start(NSString *path,int w,int h,CMTimeScale timescale) {
        output=path;
        temp=[path stringByAppendingFormat:@".%@.mp4",NSUUID.UUID.UUIDString];
        NSError *err=nil;
        writer=[AVAssetWriter assetWriterWithURL:[NSURL fileURLWithPath:temp] fileType:AVFileTypeMPEG4 error:&err];
        require(writer,@"Cannot open output",err);
        NSDictionary *properties=@{
            AVVideoColorPrimariesKey:AVVideoColorPrimaries_ITU_R_709_2,
            AVVideoTransferFunctionKey:AVVideoTransferFunction_ITU_R_709_2,
            AVVideoYCbCrMatrixKey:AVVideoYCbCrMatrix_ITU_R_709_2
        };
        NSDictionary *compression=@{
            AVVideoAverageBitRateKey:@(clamp(w*h*10,2000000,100000000)),
            AVVideoAllowFrameReorderingKey:@NO,
            AVVideoMaxKeyFrameIntervalKey:@90,
            AVVideoProfileLevelKey:(id)kVTProfileLevel_HEVC_Main10_AutoLevel
        };
        NSDictionary *settings=@{
            AVVideoWidthKey:@(w), AVVideoHeightKey:@(h), AVVideoCodecKey:AVVideoCodecTypeHEVC,
            AVVideoColorPropertiesKey:properties, AVVideoCompressionPropertiesKey:compression
        };
        input=[AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo outputSettings:settings];
        writer.movieTimeScale=timescale;
        input.mediaTimeScale=timescale;
        NSMutableDictionary *attrs=attributes().mutableCopy;
        attrs[(id)kCVPixelBufferWidthKey]=@(w);
        attrs[(id)kCVPixelBufferHeightKey]=@(h);
        adaptor=[AVAssetWriterInputPixelBufferAdaptor assetWriterInputPixelBufferAdaptorWithAssetWriterInput:input
                                                    sourcePixelBufferAttributes:attrs];
        [writer addInput:input];
        if(![writer startWriting]) require(false,@"Cannot start HEVC Main10 writer",writer.error);
        [writer startSessionAtSourceTime:kCMTimeZero];
    }
    CVPixelBufferRef prepare() {
        for(int i=0;!input.readyForMoreMediaData;++i) {
            require(i<30000 && writer.status==AVAssetWriterStatusWriting,@"Encoder stalled",writer.error);
            usleep(1000);
        }
        CVPixelBufferRef pb=nullptr;
        require(CVPixelBufferPoolCreatePixelBuffer(NULL,adaptor.pixelBufferPool,&pb)==0,@"No output buffer");
        return pb;
    }
    void emit(CVPixelBufferRef pb,CMTime pts) {
        if(![adaptor appendPixelBuffer:pb withPresentationTime:pts]) require(false,@"Encoding failed",writer.error);
        CVPixelBufferRelease(pb);
    }
    void finish(CMTime end) {
        [input markAsFinished];
        [writer endSessionAtSourceTime:end];
        auto done=dispatch_semaphore_create(0);
        [writer finishWritingWithCompletionHandler:^{dispatch_semaphore_signal(done);}];
        dispatch_semaphore_wait(done,DISPATCH_TIME_FOREVER);
        require(writer.status==AVAssetWriterStatusCompleted,@"Cannot finalize video",writer.error);
        NSError *err=nil;
        if(![NSFileManager.defaultManager moveItemAtPath:temp toPath:output error:&err])
            require(false,@"Cannot move completed file",err);
    }
};

int main(int argc,char **argv) { @autoreleasepool {
    if(argc<3 || argc>4) {
        fprintf(stderr,"Usage: denoise INPUT OUTPUT.mp4 [strength=1, range 0.1..2]. Output is video only.\n");
        return 2;
    }
    const char *arg=argc==4 ? argv[3] : "1";
    char *end=nullptr;
    float amount=strtof(arg,&end);
    require(!*end && amount>=0.1f && amount<=2.f,@"Invalid strength (0.1...2)");
    const float tuning[4]={1.05f*amount,1.15f*amount,1.16f,2.f};
    NSString *path=[NSString stringWithUTF8String:argv[1]],*output=[NSString stringWithUTF8String:argv[2]];
    require([output.pathExtension.lowercaseString isEqualToString:@"mp4"],@"Use an .mp4 output file");
    require(![NSFileManager.defaultManager fileExistsAtPath:output],@"Output already exists");
    auto device=MTLCreateSystemDefaultDevice();
    require(device,@"No Metal device");
    NSError *err=nil;
    NSString *folder=NSBundle.mainBundle.executablePath.stringByDeletingLastPathComponent;
    NSString *shader=[folder stringByAppendingPathComponent:@"denoise.metal"];
    auto source=[NSString stringWithContentsOfFile:shader encoding:NSUTF8StringEncoding error:&err];
    require(source,@"Place denoise.metal next to the executable",err);
    auto lib=[device newLibraryWithSource:source options:nil error:&err];
    require(lib,@"Shader compilation failed",err);
    auto build=[&](NSString *name) {
        NSError *error=nil;
        auto fn=[lib newFunctionWithName:name];
        require(fn,@"Missing Metal kernel");
        auto kernel=[device newComputePipelineStateWithFunction:fn error:&error];
        require(kernel,@"Cannot build kernel",error);
        return kernel;
    };
    Kernel tensor=build(@"tensor"),contour=build(@"contour"),reduce=build(@"reduceY"),
           match=build(@"match"),check=build(@"checkFlow"),integrate=build(@"integrate"),
           quiet=build(@"quiet"),finishQuiet=build(@"finishQuiet"),pack=build(@"packVideo");
    auto queue=[device newCommandQueue];
    CVMetalTextureCacheRef cache;
    require(CVMetalTextureCacheCreate(NULL,NULL,device,NULL,&cache)==0,@"No Metal texture cache");
    auto alloc=[&](MTLPixelFormat fmt,int w,int h) {
        auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:NO];
        desc.storageMode=MTLStorageModePrivate;
        desc.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
        auto t=[device newTextureWithDescriptor:desc];
        require(t,@"Metal texture allocation failed");
        return t;
    };

    auto asset=[AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:path] options:@{AVURLAssetPreferPreciseDurationAndTimingKey:@YES}];
    __block AVAssetTrack *video=nil;
    auto ready=dispatch_semaphore_create(0);
    [asset loadTracksWithMediaType:AVMediaTypeVideo completionHandler:^(NSArray<AVAssetTrack*> *tracks,NSError *error){
        video=tracks.firstObject;
        dispatch_semaphore_signal(ready);
    }];
    dispatch_semaphore_wait(ready,DISPATCH_TIME_FOREVER);
    require(video,@"Cannot read a video track");
    auto reader=[AVAssetReader assetReaderWithAsset:asset error:&err];
    require(reader,@"Cannot open input",err);
    auto track=[AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:video outputSettings:attributes()];
    track.alwaysCopiesSampleData=NO;
    [reader addOutput:track];
    if(![reader startReading]) require(false,@"Cannot start reader",reader.error);
    CMSampleBufferRef first=[track copyNextSampleBuffer];
    require(first,@"No decodable frames",reader.error);
    auto firstImage=CMSampleBufferGetImageBuffer(first);
    require(firstImage,@"Invalid pixel buffer");
    auto transfer=CVBufferCopyAttachment(firstImage,kCVImageBufferTransferFunctionKey,nullptr);
    if(transfer) {
        require(!CFEqual(transfer,kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ)
             && !CFEqual(transfer,kCVImageBufferTransferFunction_ITU_R_2100_HLG),@"HDR is not supported");
        CFRelease(transfer);
    }
    int W=(int)CVPixelBufferGetWidth(firstImage),H=(int)CVPixelBufferGetHeight(firstImage);
    require(W>=128 && H>=128 && W<=4096 && H<=4096 && !(W%2 || H%2),@"Width and height must be even, 128...4096");
    CMTime origin=CMSampleBufferGetPresentationTimeStamp(first);
    require(CMTIME_IS_NUMERIC(origin),@"Missing timestamps");
    fprintf(stderr,"%s | %d x %d | strength %.2f | no audio\n",device.name.UTF8String,W,H,amount);
    Writer writer;
    writer.start(output,W,H,600000);
    int w=(W+2)/3,h=(H+2)/3;
    const float toPixels[2]={float(W)/w,float(H)/h};
    Frame ring[7];
    for(auto &f:ring) {
        f.src=alloc(MTLPixelFormatR16Unorm,W,H);
        f.uv=alloc(MTLPixelFormatRG16Unorm,W/2,H/2);
        for(int i=0;i<5;i++) f.pyramid[i]=alloc(MTLPixelFormatR16Float,w>>i,h>>i);
        f.left=alloc(MTLPixelFormatRGBA16Float,w/2,h/2);
        f.right=alloc(MTLPixelFormatRGBA16Float,w/2,h/2);
    }
    Texture motion[2][5];
    for(auto &dir:motion) for(int i=0;i<5;i++)
        dir[i]=alloc(MTLPixelFormatRG16Float,max(w>>4,w>>(i+1)),max(h>>4,h>>(i+1)));
    auto raw=alloc(MTLPixelFormatR16Unorm,W,H),orientation=alloc(MTLPixelFormatRGBA16Float,w,h);
    auto resolved=alloc(MTLPixelFormatRG16Float,W,H),cc=alloc(MTLPixelFormatRG16Float,W/2,H/2);
    auto correction=alloc(MTLPixelFormatRGBA16Float,W/2,H/2),clean=alloc(MTLPixelFormatRG16Float,W,H);

    // Delay output by three frames, then drain at EOF without duplicating timestamps.
    int count=0;
    CMTime last=kCMTimeInvalid,duration=kCMTimeInvalid;
    bool eof=false;
    for(int r=0;;++r) { @autoreleasepool {
        auto cb=[queue commandBuffer];
        auto encode=[&](Kernel k,initializer_list<Texture> textures,int width,int height,
                        const void *bytes=nullptr,size_t len=0) {
            auto e=[cb computeCommandEncoder];
            [e setComputePipelineState:k];
            int j=0;
            for(auto t:textures) [e setTexture:t atIndex:j++];
            if(bytes) [e setBytes:bytes length:len atIndex:0];
            [e dispatchThreads:MTLSizeMake(width,height,1) threadsPerThreadgroup:MTLSizeMake(16,8,1)];
            [e endEncoding];
        };
        auto frame=[&](int n)->Frame& { return ring[clamp(n,0,count-1)%7]; };
        Surfaces in,out;
        CMSampleBufferRef sample=r==0 ? first : eof ? nullptr : [track copyNextSampleBuffer];
        if(sample) {
            count++;
            in.open(cache,CMSampleBufferGetImageBuffer(sample));
            require(in.y.width==W && in.y.height==H,@"Resolution changed mid-stream");
            auto &f=frame(r);
            f.time=CMTimeSubtract(CMSampleBufferGetPresentationTimeStamp(sample),origin);
            require(CMTIME_IS_NUMERIC(f.time) && (!r || CMTimeCompare(f.time,last)>0),@"Non-monotonic sample timestamp");
            duration=CMSampleBufferGetDuration(sample);
            if(!CMTIME_IS_NUMERIC(duration) || CMTimeCompare(duration,kCMTimeZero)<=0)
                duration=CMTimeSubtract(f.time,last);
            last=f.time;
            auto blit=[cb blitCommandEncoder];
            [blit copyFromTexture:in.y toTexture:raw];
            [blit copyFromTexture:in.uv toTexture:f.uv];
            [blit endEncoding];
            encode(tensor,{raw,orientation},w,h);
            encode(contour,{raw,orientation,f.src},W,H);
            for(int i=0;i<5;i++) encode(reduce,{i?f.pyramid[i-1]:f.src,f.pyramid[i]},w>>i,h>>i);
            if(r>0) {
                auto &prev=frame(r-1);
                for(int dir=0;dir<2;dir++) for(int i=4;i>=0;--i) {
                    int stage=4-i;
                    Texture a=prev.pyramid[i],b=f.pyramid[i],o=motion[dir][i];
                    encode(match,{dir?b:a,dir?a:b,i==4?a:motion[dir][i+1],o},o.width,o.height,&stage,sizeof(stage));
                }
                encode(check,{prev.pyramid[0],f.pyramid[0],motion[0][0],motion[1][0],prev.right},w/2,h/2,toPixels,sizeof(toPixels));
                encode(check,{f.pyramid[0],prev.pyramid[0],motion[1][0],motion[0][0],f.left},w/2,h/2,toPixels,sizeof(toPixels));
            }
        } else {
            require(reader.status==AVAssetReaderStatusCompleted,@"Video decoding failed",reader.error);
            require(count>=2,@"Input must have at least two frames");
            eof=true;
        }
        int k=r-3;
        CVPixelBufferRef buffer=nullptr;
        if(k>=0) {
            buffer=writer.prepare();
            out.open(cache,buffer);
            auto e=[cb computeCommandEncoder];
            [e setComputePipelineState:integrate];
            for(int j=0;j<7;j++) {
                auto &f=frame(k+j-3);
                [e setTexture:f.src atIndex:j];
                [e setTexture:f.uv atIndex:j+7];
            }
            for(int j=0;j<6;j++) {
                int t=clamp(k+j-3,0,count-2);
                [e setTexture:(j<3 ? frame(t+1).left : frame(t).right) atIndex:14+j];
            }
            [e setTexture:resolved atIndex:20];
            [e setTexture:cc atIndex:21];
            float limits[4]={float(k),float(count-1-k),amount,0.f};
            [e setBytes:limits length:sizeof(limits) atIndex:0];
            [e dispatchThreads:MTLSizeMake(W/2,H/2,1) threadsPerThreadgroup:MTLSizeMake(16,8,1)];
            [e endEncoding];
            encode(quiet,{resolved,cc,correction},W/2,H/2,tuning,sizeof(tuning));
            encode(finishQuiet,{resolved,correction,clean},W,H);
            encode(pack,{clean,correction,out.y,out.uv},W/2,H/2);
        }
        [cb commit];
        [cb waitUntilCompleted];
        require(cb.status==MTLCommandBufferStatusCompleted,@"GPU processing failed",cb.error);
        if(sample) CFRelease(sample);
        if(k>=0) {
            writer.emit(buffer,frame(k).time);
            if((k+1)%120==0) fprintf(stderr,"%d frames written\n",k+1);
        }
        if(eof && k==count-1) break;
    }}
    writer.finish(CMTimeAdd(last,duration));
    CFRelease(cache);
    fprintf(stderr,"Completed %d frames\n",count);
    return 0;
}}
