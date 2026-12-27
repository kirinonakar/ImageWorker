#include "ksr_engine.cuh"
#include <io.h>
#include <fcntl.h>
#include <filesystem>
#include <cmath>

// Both inputs represent the same timestamps. Let the causal VAE warm up for
// one group, then taper between predictions without blending adjacent frames.
static void blend_overlap(uint8_t* current, const uint8_t* previous,
                          size_t frame_bytes, int overlap) {
    constexpr int warmup = 4;
    memcpy(current, previous, frame_bytes * (warmup + 1));
    for (int t = warmup + 1; t < overlap - 1; ++t) {
        double phase = double(t - warmup) / (overlap - 1 - warmup);
        int weight = int(std::lround(128 * (1 - std::cos(3.141592653589793 * phase))));
        auto dst = current + frame_bytes*t;
        auto src = previous + frame_bytes*t;
        for (size_t i = 0; i < frame_bytes; ++i)
            dst[i] = uint8_t((src[i]*(256-weight) + dst[i]*weight + 128) >> 8);
    }
}

int wmain(int argc, wchar_t** argv) try {
    if (argc != 6) return 2;
    _setmode(_fileno(stdin), _O_BINARY);
    // Engine status messages go to stderr. Only RGB24 goes to the encoder.
    _setmode(_fileno(stdout), _O_BINARY);
    FILE* output = _fdopen(_dup(_fileno(stdout)), "wb");
    if (!output || _dup2(_fileno(stderr), _fileno(stdout))) return 3;
    int w = _wtoi(argv[4]), h = _wtoi(argv[5]);
    if (w < 1 || h < 1 || w > 4096 || h > 4096) return 4;
    int W = std::max(256, (w+15)/16*16), H = std::max(256, (h+15)/16*16);
    if (W*4 > H*5) W = std::max(W,384);
    if (H*5 > W*6) H = std::max(H,384);
    if (W*H > 1920*1088) throw std::runtime_error("VSR input exceeds 2.09 MP");
    ksr::KsrConfig cfg;
    cfg.dit_path = std::filesystem::path(argv[1]).u8string();
    cfg.vae_path = std::filesystem::path(argv[2]).u8string();
    cfg.upscaler_path = std::filesystem::path(argv[3]).u8string();
    fputs("phase loading\n", stderr);
    fflush(stderr);
    ksr::KsrFullEngine engine(cfg, W*H > 1440*1072);
    // Reading, inferring and decoding the first window can take a while.
    // Do not count any output frames until they have actually been written.
    fputs("phase first_window\n", stderr);
    fflush(stderr);
    const size_t bytes = size_t(W)*H*3;
    // A 65-frame window fits the engine's 17 latent frames. Keep the step
    // divisible by four so overlapping frames get identical global noise.
    constexpr int window = 65, overlap = 17, step = window - overlap;
    static_assert(step % 4 == 0 && step >= overlap);
    std::vector<uint8_t> input(bytes*window), result(bytes*window*4), tail;
    int done=0, keep=0;
    for (;;) {
        int count=keep;
        for (;count<window;++count) {
            auto frame=input.data()+bytes*count;
            size_t first = fread(frame,1,3*w,stdin);
            if (first != 3*w) {
                if (!first && feof(stdin)) break;
                throw std::runtime_error("Could not read video frame");
            }
            for (int y=0;y<H;++y) {
                auto row=frame+3*W*y;
                if (y>=h) { memcpy(row,row-3*W,3*W); continue; }

                if (y && fread(row,1,3*w,stdin)!=3*w)
                    throw std::runtime_error("Incomplete video frame");
                for(int x=w;x<W;++x) memcpy(row+3*x,row+3*(w-1),3);
            }
        }
        if (count==keep) break;
        // Peek before holding back a tail: an exact-window EOF must emit it.
        bool last = count < window;
        if (!last) {
            int next = fgetc(stdin);
            last = next == EOF;
            if (ferror(stdin) || (!last && ungetc(next, stdin) == EOF))
                throw std::runtime_error("Could not read next video window");
        }
        engine.upscale_window(input.data(),count,H,W,result.data(),nullptr,done/4);
        if (keep) blend_overlap(result.data(), tail.data(), bytes*4, keep);
        const int emit = last ? count : step;
        for(int t=0;t<emit;++t) {
            auto frame=result.data()+bytes*4*t;
            for(int y=0;y<2*h;++y)
                if(fwrite(frame+6*W*y,1,6*w,output)!=6*w) return 5;
            fprintf(stderr,"frame %d\n",++done);
        }
        if(last) break;
        keep = overlap;
        tail.assign(result.begin()+bytes*4*step, result.end());
        memmove(input.data(),input.data()+bytes*step,bytes*keep);
    }
    return (!done || fclose(output)) ? 6 : 0;
} catch(const std::exception& e) {
    fprintf(stderr,"Kandinsky VSR: %s\n",e.what());
    return 1;
}
