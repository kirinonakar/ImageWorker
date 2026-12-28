// Reuse the pinned native tensor-only parser, including its EMA preference.
// No Python runtime, extraction to disk or execution of pickle code.
#include "pickle_io.h"
#include "zip.h"
#include <cstdarg>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
using namespace std;

// Only used by the native pickle reader's opcode diagnostic.
string sd_format(const char *fmt, ...) {
    char buf[128]{};
    va_list args;
    va_start(args, fmt);
    vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    return buf;
}

vector<uint8_t> read_pth(const uint8_t *file, size_t len) {
    unique_ptr<zip_t, decltype(&zip_stream_close)> archive(
        zip_stream_open(reinterpret_cast<const char *>(file), len, 0, 'r'), zip_stream_close);
    auto z = archive.get();
    if (!z || zip_entries_total(z) > 4096)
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
        if (zip_entry_noallocread(z, bytes.data(), size) != size)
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
    if (tensors.empty() || tensors.size() > 800)
        throw runtime_error("unsupported model");
    nlohmann::json header = nlohmann::json::object();
    vector<uint8_t> data;
    data.reserve(len);
    for (auto &t : tensors) {
        if (t.type != GGML_TYPE_F32 || t.is_f64 || t.n_dims < 1 || t.n_dims > 4 || t.storage_key.empty() ||
            header.contains(t.name))
            throw runtime_error("unsupported PTH tensor");
        t.reverse_ne();
        vector<int64_t> shape(t.ne, t.ne + t.n_dims);
        size_t bytes = 4;
        for (auto d : shape) {
            if (d <= 0 || d > 4096 || bytes > (8 << 20) / d)
                throw runtime_error("invalid PTH shape");
            bytes *= d;
        }
        if (data.size() + bytes > (80 << 20) || t.offset || sizes.at(t.storage_key) != bytes)
            throw runtime_error("unsupported PTH storage");
        auto raw = entry("data/" + t.storage_key, bytes);
        if (raw.size() != bytes)
            throw runtime_error("truncated tensor");
        header[t.name] = {
            {"dtype", "F32"}, {"shape", shape}, {"data_offsets", {data.size(), data.size() + bytes}}};
        data.insert(data.end(), raw.begin(), raw.end());
    }
    auto text = header.dump();
    uint64_t size = text.size();
    vector<uint8_t> out(8);
    out.reserve(8 + size + data.size());
    memcpy(out.data(), &size, 8);
    out.insert(out.end(), text.begin(), text.end());
    out.insert(out.end(), data.begin(), data.end());
    return out;
}
