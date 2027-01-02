// Native GIMM-VFI-F arbitrary-time inference with embedded or external FlowFormer weights.
// Architecture reference: https://github.com/kijai/ComfyUI-GIMM-VFI
// Rust verifies the selected checkpoint digests before calling this worker.
#include "gimm_tensor.cuh"
#include "scene_cut.h"
#include <cuda_fp16.h>
#include <cstdlib>
#include <fcntl.h>
#include <io.h>
#include <map>
#include <nlohmann/json.hpp>

namespace gimm {
std::map<S, T> params;
enum class Source { Combined, GimmOnly, Sintel };
void load(const unsigned char *data, size_t bytes, Source source) {
    bool sintel = source == Source::Sintel;
    uint64_t n;
    require(bytes == (sintel ? 64932100 : 122632368), "Unexpected GIMM or Sintel checkpoint size");
    memcpy(&n, data, 8);
    require(n > 0 && n < 1000000);
    auto dict = nlohmann::json::parse(data + 8, data + 8 + n);
    for (auto &[name, item] : dict.items()) {
        if (name == "__metadata__" || item.at("dtype") != "F32")
            continue;
        // The embedded estimator differs from Sintel. Never mix the two sets.
        if (source == Source::GimmOnly && name.rfind("flow_estimator.", 0) == 0)
            continue;
        auto offsets = item.at("data_offsets").get<std::vector<size_t>>();
        T tensor(item.at("shape").get<Shape>());
        auto a = offsets.at(0), b = offsets.at(1);
        require(a < b && b <= bytes - 8 - n && b - a == tensor.numel() * sizeof(float),
                "Invalid GIMM tensor");
        GPU(cudaMemcpy(tensor.data(), data + 8 + n + a, b - a, cudaMemcpyHostToDevice));
        params.emplace(sintel ? "flow_estimator." + name : name, tensor);
    }
}
T weight(S p) {
    auto it = params.find(p);
    require(it != params.end(), "Missing parameter " + p);
    return it->second;
}
T conv(T x, S p, I stride = 1, I padding = -1, I groups = 1) {
    auto w = weight(p + ".weight");
    auto bias = params.find(p + ".bias");
    I ph = padding < 0 ? w.size(2) / 2 : padding, pw = padding < 0 ? w.size(3) / 2 : padding;
    return convolution(x, w, bias == params.end() ? T() : bias->second, stride, ph, pw, groups);
}
T fc(T x, S p) {
    auto w = weight(p + ".weight"), bias = weight(p + ".bias");
    auto shape = x.shape;
    int width = w.size(0);
    shape.back() = width;
    auto y = mm(x.reshape({-1, x.size(-1)}), w, true).reshape(shape);
    auto dst = y.data(), offsets = bias.data();
    each(y.numel(), DEVICE { dst[i] += offsets[i % width]; });
    return y;
}
__global__ void norm_rows(float *out, const float *in, const float *scale, const float *bias,
                          int rows, int n, float eps) {
    int row = blockIdx.x * 8 + threadIdx.y, lane = threadIdx.x;
    if (row >= rows)
        return;
    float sum = 0, var = 0;
    for (int c = lane; c < n; c += 32)
        sum += in[row * n + c];
    for (int stride = 16; stride; stride >>= 1)
        sum += __shfl_xor_sync(0xffffffff, sum, stride);
    sum /= n;
    for (int c = lane; c < n; c += 32) {
        float v = in[row * n + c] - sum;
        var += v * v;
    }
    for (int stride = 16; stride; stride >>= 1)
        var += __shfl_xor_sync(0xffffffff, var, stride);
    float inv = rsqrtf(var / n + eps);
    for (int c = lane; c < n; c += 32)
        out[row * n + c] = (in[row * n + c] - sum) * inv * scale[c] + bias[c];
}
T ln(T x, S p, float eps = 1e-5f) {
    auto scale = weight(p + ".weight"), bias = weight(p + ".bias");
    int n = x.size(-1);
    T y(x.shape);
    auto a = x.data(), b = y.data(), s = scale.data(), r = bias.data();
    int rows = x.numel() / n;
    norm_rows<<<(rows + 7) / 8, dim3(32, 8), 0, stream>>>(b, a, s, r, rows, n, eps);
    return y;
}
T seq(T x) {
    return x.flatten(2).transpose(1, 2);
}
T spatial(T x, I h, I w) {
    return x.transpose(1, 2).reshape({x.size(0), -1, h, w});
}
T coords(I h, I w) {
    T xy({1, h * w, 2});
    auto p = xy.data();
    each(
        h * w, DEVICE {
            p[2 * i] = i % w;
            p[2 * i + 1] = i / w;
        });
    return xy;
}
T position(T xy, I dim) {
    T z({xy.size(0), xy.size(1), dim});
    auto a = xy.data(), b = z.data();
    each(
        z.numel(), DEVICE {
            int band = i % dim / (dim / 4);
            float angle = a[i / dim * 2 + band / 2] * 3.14f * (i % (dim / 4)) / 200;
            b[i] = band % 2 ? cosf(angle) : sinf(angle);
        });
    return z;
}
T attention(T q, T k, T v, I heads = 8) {
    auto split = [&](T x) { return x.reshape({x.size(0), x.size(1), heads, -1}).transpose(1, 2); };
    auto qs = split(q), ks = split(k), vs = split(v);
    // Learned queries are shared over the cost-map batch.
    if (qs.size(0) != ks.size(0))
        qs = qs.expand({ks.size(0), -1, -1, -1});
    auto scores = mm(qs, ks, true, 1.f / sqrtf(float(qs.size(3))));
    return mm(scores.softmax(3), vs).transpose(1, 2).flatten(2);
}
T pad4(T x, int left, int right, int top, int bottom, int mode = 0) {
    int n = x.size(0), c = x.size(1), h = x.size(2), w = x.size(3), oh = h + top + bottom,
        ow = w + left + right;
    if (oh == h && ow == w)
        return x;
    T z({n, c, oh, ow});
    auto a = x.data(), b = z.data();
    each(
        z.numel(), DEVICE {
            int u = i % ow - left, v = i / ow % oh - top;
            bool outside = u < 0 || v < 0 || u >= w || v >= h;
            if (mode == 1) {
                u = min(w - 1, max(0, u));
                v = min(h - 1, max(0, v));
            }
            if (mode == 2) {
                u = abs(u);
                v = abs(v);
                if (u >= w)
                    u = 2 * w - 2 - u;
                if (v >= h)
                    v = 2 * h - 2 - v;
            }
            b[i] = outside && !mode ? 0 : a[(i / (oh * ow) * h + v) * w + u];
        });
    return z;
}
T windows(T x, I h, I w) {
    I a = (h + 6) / 7, b = (w + 6) / 7;
    x = seq(pad4(spatial(x, h, w), 0, b * 7 - w, 0, a * 7 - h));
    return x.reshape({-1, a, 7, b, 7, x.size(-1)}).transpose(2, 3).reshape({-1, 49, x.size(-1)});
}
// Both the image encoder and the vertical cost encoder alternate local
// windows and spatially reduced global attention.
T block(T x, S p, I h, I w, bool local, T ctx = {}) {
    bool vertical = ctx.defined();
    auto eps = vertical ? 1e-5 : 1e-6;
    auto a = p + ".attn.";
    auto z = ln(x, p + ".norm1", eps);
    auto heads = vertical ? 8 : x.size(2) / 32;
    T q, k, v;
    if (vertical)
        ctx = fc(seq(ctx), a + "context_proj").expand({x.size(0), -1, -1});
    if (local) {
        auto u = windows(z, h, w);
        if (vertical) {
            auto r = windows(cat({z, ctx}, 2), h, w) + position(coords(7, 7), 192);
            q = fc(r, a + "q");
            k = fc(r, a + "k");
            v = fc(u, a + "v");
        } else {
            auto parts = fc(u, a + "qkv").chunk(3, 2);
            q = parts[0];
            k = parts[1];
            v = parts[2];
        }
    } else if (vertical) {
        auto r = cat({z, ctx}, 2);
        q = fc(r + position(coords(h, w), 192), a + "q");
        auto reduce = [&](T t, S key) { return ln(seq(conv(spatial(t, h, w), a + key, 4, 0)), a + "norm"); };
        k = fc(reduce(r, "sr_key") + position(coords(h / 4, w / 4) * 4, 128), a + "k");
        v = fc(reduce(z, "sr_value"), a + "v");
    } else {
        q = fc(z, a + "q");
        auto kv =
            fc(ln(seq(conv(spatial(z, h, w), a + "sr", 32 / heads, 0)), a + "norm"), a + "kv").chunk(2, 2);
        k = kv[0];
        v = kv[1];
    }
    auto y = attention(q, k, v, heads);
    if (local) {
        I m = (h + 6) / 7, n = (w + 6) / 7;
        y = y.reshape({-1, m, n, 7, 7, x.size(2)})
                .transpose(2, 3)
                .reshape({-1, m * 7, n * 7, x.size(2)})
                .slice(1, 0, h)
                .slice(2, 0, w)
                .flatten(1, 2);
    }
    x = x + fc(y, a + "proj");
    return x + fc(gelu(fc(ln(x, p + ".norm2", eps), p + ".mlp.fc1")), p + ".mlp.fc2");
}
std::vector<T> twins(T img, S prefix) {
    std::vector<T> levels;
    for (int i = 0; i < 2; i++) {
        auto idx = std::to_string(i), p = prefix + ".svt.patch_embeds." + idx;
        img = conv(img, p + ".proj", i ? 2 : 4, 0);
        I h = img.size(2), w = img.size(3);
        auto x = ln(seq(img), p + ".norm");
        auto base = prefix + ".svt.blocks." + idx;
        x = block(x, base + ".0", h, w, true);
        x = x + seq(conv(spatial(x, h, w), prefix + ".svt.pos_block." + idx + ".proj.0", 1, 1, x.size(2)));
        img = spatial(block(x, base + ".1", h, w, false), h, w);
        levels.push_back(img);
    }
    return levels;
}
T ffn(T x, S p) {
    return x + fc(gelu(fc(ln(x, p + ".norm2"), p + ".ffn.0")), p + ".ffn.3");
}
T latent(T query, S p, T target = {}) {
    auto z = ln(query, p + ".norm1");
    if (!target.defined())
        target = z;
    auto y = attention(fc(z, p + ".q"), fc(target, p + ".k"), fc(target, p + ".v"));
    return ffn(query + fc(y, p + ".proj"), p);
}
// Compress each correlation map into eight tokens. Alternate attention
// across the tokens and across the source image's spatial positions.
T memory(T cost, T context) {
    S base = "flow_estimator.memory_encoder.cost_perceiver_encoder.", p = base + "patch_embed.";
    I h = cost.size(2), w = cost.size(3);
    auto x = pad4(cost, 0, (8 - w % 8) % 8, 0, (8 - h % 8) % 8);
    for (int i : {0, 2, 4}) {
        x = conv(x, p + "proj." + std::to_string(i), 2, 2);
        if (i < 4)
            x = relu(x);
    }
    I a = x.size(2), b = x.size(3);
    auto pe = position(coords(a, b) * 8 + 4, 64).expand({h * w, -1, -1});
    x = cat({x, spatial(pe, a, b)}, 1);
    x = conv(relu(conv(x, p + "ffn_with_coord.0")), p + "ffn_with_coord.2");
    x = latent(weight(base + "latent_tokens"), base + "input_layer", ln(seq(x), p + "norm"));
    auto initial = x;
    for (int i = 0; i < 3; i++) {
        auto id = std::to_string(i);
        x = latent(x, base + "encoder_layers." + id).transpose(0, 1);
        auto layer = base + "vertical_encoder_layers." + id;
        x = block(x, layer + ".local_block", h, w, true, context);
        x = block(x, layer + ".global_block", h, w, false, context).transpose(0, 1);
    }
    return x + initial;
}

__device__ float fetch(const float *a, int x, int y, int w, int h, bool border) {
    if (border) {
        x = min(w - 1, max(x, 0));
        y = min(h - 1, max(y, 0));
    }
    return x < 0 || y < 0 || x >= w || y >= h ? 0 : a[y * w + x];
}
__device__ float bilinear(const float *a, float x, float y, int w, int h, bool border = true) {
    int u = __float2int_rd(x), v = __float2int_rd(y);
    float fx = x - u, fy = y - v;
    return (1 - fy) * ((1 - fx) * fetch(a, u, v, w, h, border) + fx * fetch(a, u + 1, v, w, h, border)) +
           fy * ((1 - fx) * fetch(a, u, v + 1, w, h, border) + fx * fetch(a, u + 1, v + 1, w, h, border));
}
T resize2(T x, float s) {
    if (s == 1)
        return x;
    int h = x.size(2), w = x.size(3), oh = int(h * s), ow = int(w * s);
    T z({x.size(0), x.size(1), oh, ow});
    auto a = x.data(), b = z.data();
    each(
        z.numel(), DEVICE {
            b[i] = bilinear(a + i / (oh * ow) * h * w, (i % ow + .5f) / s - .5f,
                            (i / ow % oh + .5f) / s - .5f, w, h);
        });
    return z;
}
T warp(T image, T flow) {
    int h = image.size(2), w = image.size(3), c = image.size(1), n = h * w;
    require(flow.shape == Shape{image.size(0), 2, h, w}, "GIMM warp dimensions");
    T z(image.shape);
    auto a = image.data(), f = flow.data(), b = z.data();
    each(
        z.numel(), DEVICE {
            int j = i / (c * n) * 2 * n + i % n;
            b[i] = bilinear(a + i / n * n, i % w + f[j], i / w % h + f[j + n], w, h);
        });
    return z;
}
T lookup(T cost, T points, I h, I w) {
    int cw = cost.size(3), ch = cost.size(2);
    T z({1, 81, h, w});
    auto a = cost.data(), p = points.data(), b = z.data();
    each(
        z.numel(), DEVICE {
            int j = i % (h * w), k = i / (h * w);
            b[i] = bilinear(a + j * cw * ch, p[2 * j] + k / 9 - 4, p[2 * j + 1] + k % 9 - 4, cw, ch, false);
        });
    return z;
}
T neighborhoods(T x) {
    int h = x.size(2), w = x.size(3), n = h * w;
    T z({1, 2, 9, 1, 1, h, w});
    auto a = x.data(), b = z.data();
    each(
        z.numel(), DEVICE {
            int k = i / n % 9;
            b[i] = fetch(a + i / (9 * n) * n, i % w + k % 3 - 1, i / w % h + k / 3 - 1, w, h, false);
        });
    return z;
}
T motion(T flow, T corr, S p, bool amt = false) {
    auto act = [amt](T v) { return amt ? leaky_relu(v, .1) : relu(v); };
    auto c = act(conv(act(conv(corr, p + "convc1")), p + "convc2"));
    auto f = act(conv(act(conv(flow, p + "convf1")), p + "convf2"));
    return cat({act(conv(cat({c, f}, 1), p + "conv")), flow}, 1);
}
// One worker runs at a fixed resolution. The graph reads stable buffers
// while the source pair and flow direction change between invocations.
struct Refinement {
    T cost, inp, affinity, key, value, origin, points, net;
    cudaGraphExec_t exec = nullptr;
    bool attempted = false;
    Refinement() = default;
    Refinement(const Refinement &) = delete;
    Refinement &operator=(const Refinement &) = delete;

    // Warm up library kernels before capture. A driver that cannot capture
    // an operation can still run all 32 iterations on the same stream.
    template <class F> void run(F iteration) {
        int start = 0;
        if (!attempted) {
            attempted = true;
            iteration();
            start = 1;
            cudaGraph_t graph = nullptr;
            auto status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
            if (status == cudaSuccess) {
                try {
                    iteration();
                } catch (const std::exception &e) {
                    fprintf(stderr, "GIMM capture: %s\n", e.what());
                    cudaStreamEndCapture(stream, &graph);
                    if (graph)
                        cudaGraphDestroy(graph);
                    graph = nullptr;
                    status = cudaErrorStreamCaptureInvalidated;
                }
                if (status == cudaSuccess)
                    status = cudaStreamEndCapture(stream, &graph);
                if (status == cudaSuccess)
                    status = cudaGraphInstantiate(&exec, graph, 0);
                if (graph)
                    cudaGraphDestroy(graph);
            }
            if (status != cudaSuccess) {
                fprintf(stderr, "GIMM using eager refinement: %s\n", cudaGetErrorString(status));
                cudaGetLastError();
            }
        }
        for (int i = start; i < 32; i++) {
            if (exec) {
                GPU(cudaGraphLaunch(exec, stream));
            } else {
                iteration();
            }
        }
    }
    ~Refinement() {
        if (exec)
            cudaGraphExecDestroy(exec);
    }
    static void copy(T &dst, const T &src) {
        if (!dst.defined())
            dst = T(src.shape);
        require(dst.shape == src.shape);
        GPU(cudaMemcpyAsync(dst.data(), src.data(), src.numel() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }
};
// FlowFormer recurrent refinement. Only the last pass needs a full-resolution mask.
T optical_flow(T costs, T context, Refinement &r) {
    I h = context.size(2), w = context.size(3);
    auto &cost = r.cost, &inp = r.inp, &net = r.net, &points = r.points;
    Refinement::copy(cost, costs.reshape({h * w, 1, h, w}));
    auto mem = memory(cost, context);
    S d = "flow_estimator.memory_decoder.", p = d + "decoder_layer.cross_attend", u = d + "update_block.";
    auto kv = conv(context, d + "proj").chunk(2, 1);
    Refinement::copy(net, tanh(kv[0]));
    Refinement::copy(inp, relu(kv[1]));
    auto qk = seq(conv(inp, d + "att.to_qk")).chunk(2, 2);
    Refinement::copy(r.affinity, mm(qk[0] / sqrt(128.), qk[1], true).softmax(2));
    Refinement::copy(r.key, fc(mem, p + ".k"));
    Refinement::copy(r.value, fc(mem, p + ".v"));
    if (!r.origin.defined())
        r.origin = coords(h, w);
    Refinement::copy(points, r.origin);
    r.run([&] {
        const auto &key = r.key, &value = r.value, &origin = r.origin, &affinity = r.affinity;
        auto local = lookup(cost, points, h, w);
        auto token = conv(gelu(conv(local, d + "flow_token_encoder.0")), d + "flow_token_encoder.2");
        auto x = seq(token).reshape({h * w, 1, 64});
        auto q = fc(ln(x, p + ".norm1") + position(points.reshape({h * w, 1, 2}), 64), p + ".q");
        x = ffn(x + fc(cat({attention(q, key, value), x}, 2), p + ".proj"), p);
        auto correlation = cat({spatial(x.reshape({1, h * w, 64}), h, w), local}, 1);
        auto m = motion(spatial(points - origin, h, w), correlation, u + "encoder.");
        auto global = m + weight(u + "aggregator.gamma") *
                              spatial(mm(affinity, seq(conv(m, u + "aggregator.to_v"))), h, w);
        auto inputs = cat({inp, m, global}, 1);
        for (S axis : {"1", "2"}) {
            auto hx = cat({net, inputs}, 1);
            auto z = conv(hx, u + "gru.convz" + axis), reset = conv(hx, u + "gru.convr" + axis);
            // The candidate uses the same input channels, with only the hidden state gated.
            auto joined = hx.data(), gate = reset.data();
            each(net.numel(), DEVICE { joined[i] *= 1.f / (1.f + expf(-gate[i])); });
            auto candidate = conv(hx, u + "gru.convq" + axis);
            auto state = net.data(), update = z.data(), value = candidate.data();
            each(net.numel(), DEVICE {
                float amount = 1.f / (1.f + expf(-update[i]));
                state[i] = (1.f - amount) * state[i] + amount * tanhf(value[i]);
            });
        }
        auto delta = seq(conv(relu(conv(net, u + "flow_head.conv1")), u + "flow_head.conv2"));
        auto xy = points.data(), offset = delta.data();
        each(points.numel(), DEVICE { xy[i] += offset[i]; });
    });
    auto mask = conv(relu(conv(net, u + "mask.0")), u + "mask.2") * .25;
    mask = mask.reshape({1, 1, 9, 8, 8, h, w}).softmax(2);
    auto patches = neighborhoods(spatial(points - r.origin, h, w) * 8);
    return (mask * patches.reshape({1, 2, 9, 1, 1, h, w}))
        .sum(2)
        .permute({0, 1, 4, 2, 5, 3})
        .reshape({1, 2, h * 8, w * 8});
}

T encode(T x, S p, int blocks) {
    x = leaky_relu(conv(conv(x, p + "0"), p + "1"), .1);
    for (int i = 3; i < 3 + blocks; i++) {
        S r = p + std::to_string(i) + ".layers.";
        x = x + conv(leaky_relu(conv(x, r + "0"), .1), r + "2");
    }
    return conv(pad4(leaky_relu(x, .1), 1, 1, 1, 1, 2), p + std::to_string(blocks + 4), 1, 0);
}

// Scatter each pixel to four neighbours, carrying the normalization weight.
T splat(T features, T flow, T metric, float time) {
    int h = flow.size(2), w = flow.size(3), n = h * w, c = features.size(1);
    T accum({2, c + 1, h, w}), out(features.shape);
    auto a = features.data(), f = flow.data(), m = metric.data(), b = accum.data(), z = out.data();
    GPU(cudaMemsetAsync(b, 0, accum.numel() * sizeof(float), stream));
    each(
        accum.numel(), DEVICE {
            int batch = i / ((c + 1) * n), channel = i / n % (c + 1), j = i % n, k = batch * 2 * n + j;
            float distance = batch == 0 ? time : 1.f - time;
            float x = j % w + f[k] * distance, y = j / w + f[k + n] * distance;
            int u = __float2int_rd(x), v = __float2int_rd(y);
            float val = m[batch * n + j] * (channel == c ? 1 : a[(batch * c + channel) * n + j]);
            for (int r = v; r <= v + 1; r++)
                for (int s = u; s <= u + 1; s++)
                    if (r >= 0 && r < h && s >= 0 && s < w)
                        atomicAdd(b + i / n * n + r * w + s, val * (1 - fabsf(x - s)) * (1 - fabsf(y - r)));
        });
    each(
        out.numel(), DEVICE {
            int batch = i / (n * c);
            float norm = b[(batch * (c + 1) + c) * n + i % n];
            z[i] = b[i + batch * n] / (norm == 0 ? 1 : norm);
        });
    return out;
}
// Confidence combines local flow variance with forward/backward consistency.
// The implicit network consumes splatted features and (time, y, x).
struct Motion {
    T flow, scale, metric, feat;
};
Motion prepare_motion(T flow) {
    int h = flow.size(2), w = flow.size(3);
    auto first = flow.slice(0, 0, 1), second = flow.slice(0, 1);
    T scale({1});
    auto f = flow.data(), p = scale.data();
    GPU(cudaMemsetAsync(p, 0, sizeof(float), stream));
    each(flow.numel(), DEVICE { atomicMax((int *)p, __float_as_int(fmaxf(1e-9f, fabsf(f[i])))); });
    auto tmp = pad4(cat({flow.square(), flow}, 1), 1, 1, 1, 1, 2);
    auto averages = convolution(tmp.reshape({-1, 1, h + 2, w + 2}), weight("g_filter").reshape({1, 1, 3, 3}),
                                {}, 1, 0, 0, 1)
                        .reshape({2, 4, h, w})
                        .chunk(2, 1);
    auto dev = (averages[0] - averages[1].square()).clamp_min(1e-9).sqrt().mean(1, true);
    auto error = (flow + warp(cat({second, first}, 0), flow)).abs().mean(1, true);
    auto metric = (1 + error * weight("alpha_fe")).reciprocal() + (1 + dev * weight("alpha_v")).reciprocal();
    auto norm = cat({first, -second}, 0) / scale;
    auto feat = encode((norm + 1) * .5, "cnn_encoder.", 3);
    return {flow, scale, metric, feat};
}
T interpolated_flow(const Motion &motion, float time) {
    const auto &[flow, scale, metric, feat] = motion;
    int h = flow.size(2), w = flow.size(3);
    auto warped = splat(feat, flow, metric, time).reshape({1, 32, h, w});
    auto z = warped + encode(cat({feat.reshape({1, 32, h, w}), warped}, 1), "res_conv.", 1);
    auto grid = coords(h, w);
    auto x = (grid.slice(2, 0, 1) + .5) * (2. / w) - 1, y = (grid.slice(2, 1) + .5) * (2. / h) - 1;
    auto hidden = cat({seq(z), x * 0 + time, y, x}, 2);
    for (int i = 0; i < 5; i++) {
        auto wb = weight("hyponet.params_dict.linear_wb" + std::to_string(i));
        auto mat = wb.slice(0, 0, -1);
        mat = mat / mat.square().sum(0, true).sqrt().clamp_min(1e-12);
        hidden = mm(hidden, mat) + wb.slice(0, -1);
        if (i < 4)
            hidden = hidden.sin();
    }
    return spatial(hidden, h, w) * 2 * scale;
}
T activated(T x, S p) {
    auto z = conv(x, p + ".0");
    auto slopes = weight(p + ".1.weight").reshape({1, -1, 1, 1});
    return binary(z, slopes, [] __device__(float v, float s) { return v >= 0 ? v : v * s; });
}
// Full-resolution AMT residual blocks stay in NHWC between convolutions.
// Inputs and filters are padded to 8 channels for Tensor Cores. cuDNN
// accumulates in FP32; bias, skip and PReLU also use FP32 arithmetic.
struct Packed {
    int h, w, c;
    std::shared_ptr<half> storage;
    Packed(int h, int w, int c) : h(h), w(w), c(c), storage(device<half>(size_t(h) * w * c)) {}
    half *data() const { return storage.get(); }
};

std::map<S, std::shared_ptr<half>> packed_weights;
Packed packed_conv(const Packed &x, const S &name, const S &activation, const Packed *skip = nullptr) {
    auto w = weight(name + ".weight");
    int c = x.c, out = w.size(0), in = w.size(1);
    require(w.size(2) == 3 && w.size(3) == 3 && c == ((in + 7) & ~7), "Invalid AMT layer");
    auto &filter = packed_weights[name];
    if (!filter) {
        filter = device<half>(out * c * 9);
        auto src = w.data();
        auto dst = filter.get();
        each(out * c * 9, DEVICE {
            int ch = i % c, k = i / c;
            dst[i] = __float2half(ch < in ? src[(k / 9 * in + ch) * 9 + k % 9] : 0.f);
        });
    }
    Packed y(x.h, x.w, out);
    convolve(x.data(), filter.get(), y.data(), 1, c, x.h, x.w, out, 3, 3, 1, 1, 1, 1, true);
    auto bias = weight(name + ".bias").data();
    auto slope = activation.empty() ? nullptr : weight(activation + ".weight").data();
    auto residual = skip ? skip->data() : nullptr;
    auto dst = y.data();
    each(x.h * x.w * out, DEVICE {
        float v = __half2float(dst[i]) + bias[i % out];
        if (residual)
            v += __half2float(residual[i]);
        dst[i] = __float2half(slope && v < 0 ? v * slope[i % out] : v);
    });
    return y;
}
T decode_packed(T input, S p) {
    int h = input.size(2), w = input.size(3), n = h * w, in = input.size(1), c = (in + 7) & ~7;
    Packed x(h, w, c);
    auto a = input.data();
    auto b = x.data();
    each(n * c, DEVICE { b[i] = __float2half(i % c < in ? a[i % c * n + i / c] : 0.f); });
    auto activate = [](const Packed &v, const S &name) { return packed_conv(v, name + ".0", name + ".1"); };
    x = activate(x, p + "0");
    for (int block = 1; block <= 3; block++) {
        S base = p + std::to_string(block) + ".";
        auto z = x;
        for (int j : {1, 3}) {
            z = activate(z, base + "conv" + std::to_string(j));
            int channels = z.c;
            Packed side(h, w, 64);
            auto full = z.data(), tail = side.data();
            each(n * 64, DEVICE { tail[i] = full[(i / 64 + 1) * channels - 64 + i % 64]; });
            side = activate(side, base + "conv" + std::to_string(j + 1));
            tail = side.data();
            each(n * 64, DEVICE { full[(i / 64 + 1) * channels - 64 + i % 64] = tail[i]; });
        }
        x = packed_conv(z, base + "conv5", base + "prelu", &x);
    }
    x = packed_conv(x, p + "4", "");
    T result({1, x.c, h, w});
    auto dst = result.data();
    auto src = x.data();
    int channels = x.c;
    each(n * channels, DEVICE { dst[i] = __half2float(src[i % n * channels + i / n]); });
    return result;
}

T decode(T x, S p) {
    x = activated(x, p + "0");
    for (int i = 1; i <= 3; i++) {
        S base = p + std::to_string(i) + ".";
        auto z = x;
        for (int j : {1, 3}) {
            z = activated(z, base + "conv" + std::to_string(j));
            z = cat({z.slice(1, 0, -64), activated(z.slice(1, -64), base + "conv" + std::to_string(j + 1))},
                    1);
        }
        x = binary(x + conv(z, base + "conv5"), weight(base + "prelu.weight").reshape({1, -1, 1, 1}),
                   [] __device__(float v, float s) { return v >= 0 ? v : v * s; });
    }
    return conv(x, p + "4");
}
T up_features(T x, S p, int steps) {
    for (int i = 0; i < steps; i++) {
        int h = x.size(2), w = x.size(3);
        x = x.reshape({2, -1, 2, 2, h, w}).permute({0, 1, 4, 2, 5, 3}).reshape({2, -1, 2 * h, 2 * w});
    }
    for (int i = steps; i < steps + 5; i++)
        x = activated(x, p + std::to_string(i));
    x = conv(x, p + std::to_string(steps + 5));
    auto bn = [&](S key) { return weight(p + std::to_string(steps + 6) + "." + key).reshape({1, -1, 1, 1}); };
    return relu((x - bn("running_mean")) / (bn("running_var") + 1e-5).sqrt() * bn("weight") + bn("bias"));
}
T pyramid(T cost, T flow, float distance) {
    int h = flow.size(2), w = flow.size(3);
    auto points = coords(h, w) + seq(flow) / distance;
    auto maps = cost.reshape({h * w, 1, h, w}) / 16;
    std::vector<T> levels;
    for (int i = 0; i < 4; i++) {
        levels.push_back(lookup(maps, points, h, w));
        if (i < 3) {
            int width = maps.size(3) / 2;
            T pooled({h * w, 1, maps.size(2) / 2, width});
            auto src = maps.data(), dst = pooled.data();
            each(pooled.numel(), DEVICE {
                int p = (i / width * width * 2 + i % width) * 2;
                int q = p + width * 2;
                dst[i] = ((src[p] + src[p+1]) + (src[q] + src[q+1])) * .25f;
            });
            maps = pooled;
            points = points * .5;
        }
    }
    return cat(levels, 1);
}
void refine(T &features, T &flow, T corr, bool low) {
    S p = low ? "amt_update4_low." : "amt_update4_high.";
    auto in = motion(low ? resize2(flow, .5) * .5 : flow, corr, p, true);
    auto head = [&](T z, S layer) {
        return conv(leaky_relu(conv(z, p + layer + ".0"), .1), p + layer + ".2");
    };
    auto hidden = head(cat({in, low ? resize2(features, .5) : features}, 1), "gru");
    features = features + resize2(head(hidden, "feat_head"), low ? 2 : 1);
    flow = flow + resize2(head(hidden, "flow_head"), low ? 2 : 1) * (low ? 2 : 1);
}
T channels(T x) {
    return x.reshape({1, -1, x.size(2), x.size(3)});
}
// AMT decodes the initial field at quarter resolution, refines both
// directions and combines three full-resolution warp candidates.
T synthesize(T full, T image, const std::vector<T> &ctx, T cost, T middle, int scale, float time) {
    S init = "amt_init_decoder.", last = "amt_final_decoder.";
    int h = image.size(2), w = image.size(3);
    auto flow = resize2(cat({middle * (-time), middle * (1.f - time)}, 0), .25) * .25;
    auto features = ctx[1];
    auto small = resize2(image, .25);
    auto x = decode(
        cat({channels(warp(features, flow)), channels(flow), channels(small), channels(warp(small, flow))},
            1),
        init + "convblock.");
    flow = channels(flow) + x.slice(1, 0, 4);
    auto mask = x.slice(1, 4, 5), net = x.slice(1, 5);
    auto lr = (resize2(flow, .5) * .5).chunk(2, 1);
    auto corr = cat({pyramid(cost, lr[1], 1.f - time), pyramid(cost.transpose(1, 2), lr[0], time)}, 1);
    refine(net, flow, corr, true);
    refine(net, flow, resize2(corr, 2), false);
    flow = resize2(flow, 4).reshape({2, 2, h, w}) * 4;
    mask = resize2(mask, 4);
    features = ctx[0];
    auto decode_full = std::getenv("IW_GIMM_FP32") ? decode : decode_packed;
    x = decode_full(cat({resize2(net, 4), channels(warp(features, flow)), channels(flow), mask, channels(image),
                    channels(warp(image, flow))},
                   1),
               last + "convblock.");
    int H = h * scale, W = w * scale;
    auto blend = resize2(sigmoid(x.slice(1, 12, 15) + mask), scale).reshape({3, 1, H, W});
    auto residual = resize2(x.slice(1, 15), scale).reshape({3, 3, H, W});
    auto fields = resize2((x.slice(1, 0, 12).reshape({2, 3, 2, h, w}) + flow.reshape({2, 1, 2, h, w}))
                              .reshape({6, 2, h, w}),
                          scale) *
                  scale;
    auto warped =
        warp(full.reshape({2, 1, 3, H, W}).expand({2, 3, 3, H, W}).reshape({6, 3, H, W}), fields).chunk(2, 0);
    auto candidates = blend * warped[0] + (1 - blend) * warped[1] + residual;
    auto delta = conv(activated(channels(candidates), "amt_comb_block"), "amt_comb_block.2");
    return (candidates.mean(0, true) + delta + 1) * .5;
}
// phase is the time of the next output sample relative to the current
// input interval. Integer ticks avoid drift at fractional source rates.
struct Clock {
    uint64_t interval, step, phase = 0;
};
// Each source image is the right side of one interval and the left side
// of the next. The two Twins encoders operate independently on each image.
struct Frame {
    T full, image, features;
    std::vector<T> context;
    void encode(int scale) {
        if (image.defined())
            return;
        image = resize2(full, 1.f / scale);
        context = twins(image, "flow_estimator.context_encoder");
        features = seq(conv(twins(image, "flow_estimator.memory_encoder.feat_encoder")[1],
                            "flow_estimator.memory_encoder.channel_convertor"));
    }
};
template <class Emit>
void interpolate(Frame &left, Frame &right, int scale, Clock &clock, Refinement &refinement, Emit emit) {
    left.encode(scale);
    right.encode(scale);
    auto image = cat({left.image, right.image}, 0);
    auto full = scale == 1 ? image : cat({left.full, right.full}, 0);
    auto cost = mm(left.features, right.features, true);
    auto forward = optical_flow(cost, left.context[1], refinement);
    auto backward = optical_flow(cost.transpose(1, 2), right.context[1], refinement);
    auto motion = prepare_motion(cat({forward, backward}, 0));
    std::vector<T> ctx(2);
    ctx[1] = up_features(cat({left.context[1], right.context[1]}, 0), "amt_init_decoder.upsample.", 1);
    ctx[0] = up_features(cat({left.context[0], right.context[0]}, 0), "amt_final_decoder.upsample.", 2);
    // Reuse both FlowFormer passes for every sample inside this interval.
    for (; clock.phase < clock.interval; clock.phase += clock.step) {
        float time = float(double(clock.phase) / clock.interval);
        time = std::min(time, 0.99999994f);
        auto field = interpolated_flow(motion, time);
        emit(synthesize(full, image, ctx, cost, field, scale, time));
    }
}
using Byte = unsigned char;
void filter(int width, int height, Clock clock) {
    require(width > 0 && height > 0 && width <= 8192 && height <= 8192, "Invalid GIMM dimensions");
    int scale = 1;
    // Limit all-pairs attention and the full-resolution AMT decoder workspace.
    size_t free_bytes, total_bytes;
    GPU(cudaMemGetInfo(&free_bytes, &total_bytes));
    // A 64x64 tile maps to 8x8 tokens, divisible by all correlation pyramid levels.
    int budget = free_bytes >= (20ull << 30) ? 144 : free_bytes >= (10ull << 30) ? 96 : 48;
    auto tiles = [](int size, int factor) { return std::max(2, (size + 64 * factor - 1) / (64 * factor)); };
    while (tiles(width, scale) * tiles(height, scale) > budget)
        scale *= 2;
    int w = tiles(width, scale) * 64 * scale;
    int h = tiles(height, scale) * 64 * scale;
    int left = (w - width) / 2, top = (h - height) / 2;
    std::vector<Byte> raw(width * height * 3), middle(raw.size()), last(raw.size());
    auto rgb = device<Byte>(raw.size());
    auto pixels = rgb.get();
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
    auto write = [](const std::vector<Byte> &frame) {
        require(fwrite(frame.data(), 1, frame.size(), stdout) == frame.size(), "Video encoder closed");
    };
    Refinement refinement;
    Frame previous;
    int frames = 0;
    for (;;) {
        auto n = fread(raw.data(), 1, raw.size(), stdin);
        if (!n && feof(stdin))
            break;
        require(n == raw.size(), "Incomplete GIMM frame");
        // Static holds need no optical flow. Keep the cached source features
        // and advance the same rational clock as a moving interval.
        if (frames && last == raw) {
            while (clock.phase <= clock.interval) {
                write(raw);
                clock.phase += clock.step;
            }
            clock.phase -= clock.interval;
            fprintf(stderr, "frame %d\n", ++frames);
            continue;
        }
        GPU(cudaMemcpy(pixels, raw.data(), n, cudaMemcpyHostToDevice));
        Frame current{T({1, 3, h, w})};
        auto dst = current.full.data();
        each(
            current.full.numel(), DEVICE {
                int x = min(width - 1, max(0, i % w - left)), y = min(height - 1, max(0, i / w % h - top));
                dst[i] = pixels[3 * (y * width + x) + i / (w * h)] * (2.f / 255) - 1;
            });
        auto emit = [&](T mid) {
            auto src = mid.data();
            each(
                width * height * 3, DEVICE {
                    pixels[i] = __float2uint_rn(
                        255 *
                        __saturatef(src[i % 3 * h * w + (i / 3 / width + top) * w + i / 3 % width + left]));
                });
            GPU(cudaMemcpy(middle.data(), pixels, n, cudaMemcpyDeviceToHost));
            write(middle);
        };
        if (frames) {
            if (clock.phase < clock.interval) {
                if (iw::scene_cut(last.data(), raw.data(), width, height)) {
                    // Hold until the new source timestamp, even at fractional rates.
                    while (clock.phase < clock.interval) {
                        write(last);
                        clock.phase += clock.step;
                    }
                } else {
                    interpolate(previous, current, scale, clock, refinement, emit);
                }
            }
            clock.phase -= clock.interval;
        }
        if (clock.phase == 0) {
            write(raw);
            clock.phase += clock.step;
        }
        previous = std::move(current);
        last.swap(raw);
        fprintf(stderr, "frame %d\n", ++frames);
    }
    require(frames >= 2, "GIMM requires at least two frames");
    // The last input frame covers one more interval. Round the total
    // frame count to the nearest output frame without extrapolating motion.
    while (2 * clock.phase + clock.step <= 2 * clock.interval) {
        write(last);
        clock.phase += clock.step;
    }
    require(fflush(stdout) == 0, "Video encoder closed");
}
} // namespace gimm
extern "C" __declspec(dllexport) int gimm_timed_filter(const unsigned char *data, size_t bytes,
                                                   const unsigned char *sintel, size_t sintel_bytes,
                                                   int w, int h, uint64_t interval, uint64_t step) {
    using namespace gimm;
    int status = 0;
    blas = nullptr;
    dnn = nullptr;
    try {
        cudaMemPool_t pool;
        GPU(cudaDeviceGetDefaultMemPool(&pool, 0));
        uint64_t threshold = UINT64_MAX;
        GPU(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold));
        DNN(cudnnCreate(&dnn));
        require(cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS, "cuBLAS initialization failed");
        require((sintel != nullptr) == (sintel_bytes != 0), "Invalid FlowFormer input");
        DNN(cudnnSetStream(dnn, stream));
        require(cublasSetStream(blas, stream) == CUBLAS_STATUS_SUCCESS, "cuBLAS stream failed");
        load(data, bytes, sintel ? Source::GimmOnly : Source::Combined);
        if (sintel)
            load(sintel, sintel_bytes, Source::Sintel);
        require(interval && step && interval <= UINT64_MAX / 8 && step <= UINT64_MAX / 8,
                "Invalid GIMM timing");
        filter(w, h, {interval, step});
    } catch (const std::exception &e) {
        fprintf(stderr, "GIMM: %s\n", e.what());
        status = 1;
    }
    packed_weights.clear();
    params.clear();
    if (blas)
        cublasDestroy(blas);
    if (dnn)
        cudnnDestroy(dnn);
    return status;
}
