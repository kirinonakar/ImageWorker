// Included in SafetensorsFile. Convert the official Q8_0 release in memory.
// Keep the mapped file and converted buffers alive until the CUDA upload ends.
std::vector<std::vector<uint8_t>> storage_;

template<class T> T* buffer(const std::string& key, const char* dtype,
                            std::vector<int64_t> shape) {
    StTensor t{dtype, shape};
    t.nbytes = t.numel() * sizeof(T);
    t.data = storage_.emplace_back(t.nbytes).data();
    tensors_.emplace(key, t);
    return reinterpret_cast<T*>(storage_.back().data());
}

// The engine rotates activations by H4 (tensor power 4). Apply the same
// orthogonal transform to each 256-column group before per-row quantization.
static void rotate(float* x, int n) {
    for (int stride = 1; stride <= 64; stride *= 4)
        for (int i = 0; i < n; i += 4 * stride)
            for (int j = i; j < i + stride; ++j) {
                float a=x[j], b=x[j+stride], c=x[j+2*stride], d=x[j+3*stride];
                float m=((a+b)+(c+d))*0.5f;
                x[j]=m-d; x[j+stride]=m-c; x[j+2*stride]=m-b; x[j+3*stride]=m-a;
            }
}

void load_gguf() {
    size_t pos = 4;
    auto check = [](bool ok) {
        if (!ok) throw std::runtime_error("Expected Kandinsky 6.0 VSR 2.0 Q8_0 GGUF");
    };
    auto read = [&](size_t n) {
        check(n <= file_size_ - pos);
        auto p = base_ + pos;
        pos += n;
        return p;
    };
    auto u32 = [&]() { uint32_t x; memcpy(&x, read(4), 4); return x; };
    auto u64 = [&]() { uint64_t x; memcpy(&x, read(8), 8); return x; };
    auto str = [&]() { auto n=u64(); return std::string((const char*)read(n), n); };
    check(u32()==3 && u64()==459 && u64()==3);
    for (int i=0; i<3; ++i) {
        auto key=str();
        check(u32()==8);
        auto value=str();
        if (key=="general.architecture") check(value=="kandinsky-vsr");
    }
    struct Entry { std::string key; int cols,rows; uint32_t type; size_t offset; };
    std::vector<Entry> entries;
    for (int i=0; i<459; ++i) {
        auto key=str();
        auto rank=u32();
        check(rank==1 || rank==2);
        auto cols=u64(), rows=rank==2 ? u64() : 1;
        auto type=u32();
        check(cols && cols<=10752 && rows && rows<=10752);
        check(type==0 || (type==8 && cols%256==0));
        entries.push_back({key,int(cols),int(rows),type,u64()});
    }
    size_t start=(pos+31)&~size_t(31);
    for (const auto& e: entries) {
        auto& k=e.key;
        int n=e.cols, r=e.rows;
        size_t pitch=e.type==8 ? n/32*34 : n*4;
        check(start<=file_size_ && e.offset<=file_size_-start && pitch*r<=file_size_-start-e.offset);
        const uint8_t* src=base_+start+e.offset;
        std::vector<int64_t> shape{n};
        if (r>1) shape.insert(shape.begin(),r);
        bool linear=k.find(".to_")!=std::string::npos || k.find(".feed_forward.")!=std::string::npos;
        bool quant=linear && e.type==8;
        bool fp32=k=="pooled_bias" || k.find("time_embeddings.")==0 ||
                  k.find("modulation.")!=std::string::npos || k.find("_norm.")!=std::string::npos;
        auto q=quant ? buffer<int8_t>(k,"I8",shape) : nullptr;
        auto scales=quant ? buffer<float>(k+"_scale","F32",{r}) : nullptr;
        auto f=fp32 ? buffer<float>(k,"F32",shape) : nullptr;
        auto b=(!fp32 && !quant) ? buffer<uint16_t>(k,"BF16",shape) : nullptr;
        #pragma omp parallel for if(r>128) num_threads(8)
        for (int row=0; row<r; ++row) {
            float x[10752];
            const auto p=src+row*pitch;
            if (e.type==0) memcpy(x,p,pitch);
            else for (int j=0; j<n; j+=32) {
                auto block=p+(j/32)*34;
                float d=_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(block[0]+256*block[1])));
                for (int a=0;a<32;++a) x[j+a]=d*int8_t(block[2+a]);
            }
            if (q) {
                rotate(x,n);
                float peak=1e-12f;
                for(int j=0;j<n;++j) peak=std::max(peak,std::abs(x[j]));
                scales[row]=peak/127;
                for(int j=0;j<n;++j) q[row*n+j]=int8_t(std::nearbyint(x[j]*(127/peak)));
            } else if (f) memcpy(f+row*n,x,n*4);
            else for(int j=0;j<n;++j) {
                uint32_t bits;
                memcpy(&bits,x+j,4);
                b[row*n+j]=uint16_t((bits+0x7fff+((bits>>16)&1))>>16);
            }
        }
    }
}
