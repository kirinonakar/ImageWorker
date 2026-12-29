// Reuse the pinned native tensor-only parser, including its EMA preference.
// No Python runtime, extraction to disk or execution of pickle code.
#include "pickle_io.h"
#include "zip.h"
#include <algorithm>
#include <cstdarg>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#define NOMINMAX
#include <windows.h>
#include <bcrypt.h>
#pragma comment(lib, "bcrypt.lib")
using namespace std;

// The epoch_244 archive has a stale CRC for data.pkl only. Accept exactly
// this metadata, still requiring normal ZIP checks on every weight.
static bool epoch244_metadata(const vector<uint8_t> &data) {
    if (data.size() != 146885)
        return false;
    const uint8_t expected[] = {0x80, 0xae, 0x16, 0x63, 0x3d, 0xc1, 0xb7, 0xce, 0xad, 0x2b, 0xea,
                                0x0e, 0x9d, 0x95, 0x1b, 0x53, 0x47, 0x3e, 0xb3, 0x87, 0x75, 0x91,
                                0xac, 0x1b, 0x8b, 0x95, 0xb8, 0xb5, 0xec, 0x33, 0x20, 0xb4};
    uint8_t digest[32];
    return BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, const_cast<PUCHAR>(data.data()),
                      ULONG(data.size()), digest, sizeof(digest)) == 0 &&
           memcmp(digest, expected, sizeof(digest)) == 0;
}

// Only used by the native pickle reader's opcode diagnostic.
string sd_format(const char *fmt, ...) {
    char buf[128]{};
    va_list args;
    va_start(args, fmt);
    vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    return buf;
}

// A catalog probe opens the ZIP directory and data.pkl only. Inference reads
// just the selected state dict, even when the archive contains both EMA and raw weights.
static nlohmann::json read_weights(zip_t *z, vector<uint8_t> *data, bool transformer,
                                   bool background = false) {
    if (!z || zip_entries_total(z) > (transformer ? 8192 : 4096))
        throw runtime_error("unsupported PyTorch archive");
    string prefix;
    bool found = false;
    for (int i = 0; i < zip_entries_total(z); i++) {
        if (zip_entry_openbyindex(z, i) < 0)
            throw runtime_error("invalid zip entry");
        string name = zip_entry_name(z);
        zip_entry_close(z);
        if (name == "data.pkl" || (name.size() >= 9 && name.substr(name.size() - 9) == "/data.pkl")) {
            if (found)
                throw runtime_error("ambiguous checkpoint");
            prefix = name.substr(0, name.size() - 8);
            found = true;
        }
    }
    if (!found)
        throw runtime_error("missing data.pkl");
    auto entry = [&](const string &name, size_t limit) {
        if (zip_entry_open(z, (prefix + name).c_str()) < 0)
            throw runtime_error("missing " + name);
        size_t size = zip_entry_size(z);
        if (!size || size > limit)
            throw runtime_error("unsupported entry size");
        vector<uint8_t> bytes(size);
        if (zip_entry_noallocread(z, bytes.data(), size) != size &&
            !(background && name == "data.pkl" && epoch244_metadata(bytes)))
            throw runtime_error("invalid " + name);
        zip_entry_close(z);
        return bytes;
    };
    if (zip_entry_open(z, (prefix + "byteorder").c_str()) == 0) {
        zip_entry_close(z);
        auto order = entry("byteorder", 6);
        if (string(order.begin(), order.end()) != "little")
            throw runtime_error("unsupported byte order");
    }
    auto pickle = entry("data.pkl", 4 << 20);
    vector<TensorStorage> tensors;
    unordered_map<string, uint64_t> sizes;
    string error;
    if (!parse_torch_state_dict_pickle(pickle.data(), pickle.size(), tensors, sizes, &error, true))
        throw runtime_error(error);
    if (tensors.empty() || tensors.size() > (transformer ? 4096 : 800))
        throw runtime_error("unsupported model");
    nlohmann::json header = nlohmann::json::object();
    size_t offset = 0;
    const size_t limit = background ? (1024u << 20) : (transformer ? 192u : 80u) << 20;
    const bool module = transformer && all_of(tensors.begin(), tensors.end(), [](const TensorStorage &t) {
                            return t.name.rfind("module.", 0) == 0;
                        });
    for (auto &t : tensors) {
        if (module)
            t.name.erase(0, 7);
        // Batch counters are training-only. Shift masks are generated from the current tile dimensions.
        if (transformer && (t.name.find(".num_batches_tracked") != string::npos ||
                            t.name.find(".attn_mask") != string::npos))
            continue;
        const bool index = transformer && t.is_i64 && t.name.find("relative_position_index") != string::npos;
        if ((!index && t.type != GGML_TYPE_F32) || t.is_f64 || t.n_dims < 1 || t.n_dims > 4 ||
            t.storage_key.empty() || header.contains(t.name))
            throw runtime_error("unsupported PTH tensor");
        t.reverse_ne();
        vector<int64_t> shape(t.ne, t.ne + t.n_dims);
        size_t bytes = index ? 8 : 4;
        for (auto d : shape) {
            if (d <= 0 || d > (background ? 8192 : 4096) || bytes > ((background ? 64 : 8) << 20) / d)
                throw runtime_error("invalid PTH shape");
            bytes *= d;
        }
        if (index)
            offset = (offset + 7) & ~size_t(7);
        if (offset + bytes > limit || t.offset || sizes.at(t.storage_key) != bytes)
            throw runtime_error("unsupported PTH storage");
        if (data) {
            auto raw = entry("data/" + t.storage_key, bytes);
            if (raw.size() != bytes)
                throw runtime_error("truncated tensor");
            data->resize(offset);
            data->insert(data->end(), raw.begin(), raw.end());
        }
        header[t.name] = {
            {"dtype", index ? "I64" : "F32"}, {"shape", shape}, {"data_offsets", {offset, offset + bytes}}};
        offset += bytes;
    }
    return header;
}

static vector<uint8_t> serialize_weights(const nlohmann::json &header, const vector<uint8_t> &data) {
    auto text = header.dump();
    uint64_t size = text.size();
    vector<uint8_t> out(8);
    out.reserve(8 + size + data.size());
    memcpy(out.data(), &size, 8);
    out.insert(out.end(), text.begin(), text.end());
    out.insert(out.end(), data.begin(), data.end());
    return out;
}

vector<uint8_t> read_pth(const uint8_t *file, size_t len) {
    unique_ptr<zip_t, decltype(&zip_stream_close)> archive(
        zip_stream_open(reinterpret_cast<const char *>(file), len, 0, 'r'), zip_stream_close);
    auto z = archive.get();
    vector<uint8_t> data;
    data.reserve(len);
    auto header = read_weights(z, &data, false);
    return serialize_weights(header, data);
}

vector<uint8_t> read_background_pth(const uint8_t *file, size_t len) {
    unique_ptr<zip_t, decltype(&zip_stream_close)> archive(
        zip_stream_open(reinterpret_cast<const char *>(file), len, 0, 'r'), zip_stream_close);
    vector<uint8_t> data;
    data.reserve(len);
    auto header = read_weights(archive.get(), &data, true, true);
    return serialize_weights(header, data);
}

static auto open_pth(const char *path) {
    return unique_ptr<zip_t, decltype(&zip_close)>(zip_open(path, 0, 'r'), zip_close);
}

vector<uint8_t> read_transformer_pth(const char *path) {
    auto archive = open_pth(path);
    vector<uint8_t> data;
    auto header = read_weights(archive.get(), &data, true);
    return serialize_weights(header, data);
}

extern "C" __declspec(dllexport) size_t sr_pth_header(const char *path, char *out, size_t capacity) {
    try {
        auto archive = open_pth(path);
        auto header = read_weights(archive.get(), nullptr, true).dump();
        if (header.size() > capacity)
            return 0;
        memcpy(out, header.data(), header.size());
        return header.size();
    } catch (const exception &) {
        return 0; // Other PTH formats can still use the legacy backend.
    }
}
