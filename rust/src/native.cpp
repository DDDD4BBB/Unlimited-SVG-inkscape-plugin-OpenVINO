#include <dxgi1_4.h>
#include <wrl/client.h>
#include <fcntl.h>
#include <io.h>

#include <openvino/core/op_extension.hpp>
#include <openvino/openvino.hpp>
#include <openvino/op/op.hpp>

#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace {
constexpr size_t prefix_rows = 1060;
const ov::Shape cache_shape{1, 10, prefix_rows, 128};

class GateUp final : public ov::op::Op {
public:
    OPENVINO_OP("GateUp", "extension");
    GateUp() = default;
    explicit GateUp(const ov::OutputVector& args) : Op(args) { validate_and_infer_types(); }
    bool visit_attributes(ov::AttributeVisitor&) override { return true; }
    void validate_and_infer_types() override {
        NODE_VALIDATION_CHECK(this, get_input_size() == 4 || get_input_size() == 8,
                              "Invalid GateUp inputs");
        NODE_VALIDATION_CHECK(this, get_input_shape(0) == ov::Shape({6, 1, 1, 1280}),
                              "Invalid GateUp activation shape");
        set_output_type(0, ov::element::f16, ov::Shape{6, 1, 1, 896});
    }
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& args) const override {
        return std::make_shared<GateUp>(args);
    }
};

class Routed final : public ov::op::Op {
public:
    OPENVINO_OP("Routed", "extension");
    Routed() = default;
    explicit Routed(const ov::OutputVector& args) : Op(args) { validate_and_infer_types(); }
    bool visit_attributes(ov::AttributeVisitor&) override { return true; }
    void validate_and_infer_types() override {
        NODE_VALIDATION_CHECK(this, get_input_size() == 3 || get_input_size() == 5,
                              "Invalid Routed inputs");
        NODE_VALIDATION_CHECK(this, get_input_shape(0) == ov::Shape({6, 1, 1, 896}),
                              "Invalid Routed activation shape");
        set_output_type(0, ov::element::f16, ov::Shape{6, 1, 1, 1280});
    }
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& args) const override {
        return std::make_shared<Routed>(args);
    }
};

struct Decoder {
    ov::Core core;
    ov::CompiledModel model;
    ov::InferRequest req;
    std::array<ov::Tensor, 3> input;
    std::vector<ov::VariableState> states;
};

thread_local std::array<char, 4096> last_error{};

template<class F> int protect(F f) noexcept {
    try {
        f();
        return 0;
    } catch (const std::exception& e) {
        std::snprintf(last_error.data(), last_error.size(), "%s", e.what());
    } catch (...) {
        std::snprintf(last_error.data(), last_error.size(), "%s", "Unknown native error");
    }
    return -1;
}

void check(bool valid, const char* message) {
    if (!valid)
        throw std::runtime_error(message);
}

void CALLBACK extension_host_exited(void*, BOOLEAN) {
    // The editor can no longer consume the result. Exit even if OpenVINO
    // is inside a blocking GPU compilation call.
    TerminateProcess(GetCurrentProcess(), ERROR_CANCELLED);
}
}

extern "C" const char* svg_native_error() noexcept { return last_error.data(); }

extern "C" int svg_extension_watch_host() noexcept {
    return protect([] {
        const auto fd = _fileno(stdout);
        if (fd < 0)
            return;
        const auto pipe = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
        if (pipe == INVALID_HANDLE_VALUE || GetFileType(pipe) != FILE_TYPE_PIPE)
            return;

        // GLib creates the stdout pipe in Inkscape before starting its short-lived
        // launcher. The pipe server identifies the editor even after that launcher exits.
        ULONG pid = 0;
        check(GetNamedPipeServerProcessId(pipe, &pid), "Cannot identify the Inkscape output pipe owner");
        if (pid == GetCurrentProcessId())
            return;
        const auto host = OpenProcess(SYNCHRONIZE, FALSE, pid);
        check(host != nullptr, "The Inkscape output pipe owner is unavailable");

        // The wait and the process handle are owned by this one-shot extension
        // process. Windows releases both when the extension exits.
        HANDLE wait = nullptr;
        if (!RegisterWaitForSingleObject(&wait, host, extension_host_exited,
                                         nullptr, INFINITE, WT_EXECUTEONLYONCE)) {
            CloseHandle(host);
            throw std::runtime_error("Cannot watch the Inkscape output pipe owner");
        }
    });
}

extern "C" int svg_extension_write(const char* bytes, size_t size) noexcept {
    return protect([&] {
        // GLib launches Windows extensions with inherited C runtime descriptors.
        // Use the descriptor attached to stdout and keep XML in binary UTF-8.
        const auto fd = _fileno(stdout);
        check(fd >= 0 && _setmode(fd, _O_BINARY) != -1, "Inkscape stdout is unavailable");
        while (size > 0) {
            const auto part = static_cast<unsigned>(size > 8192 ? 8192 : size);
            const auto written = _write(fd, bytes, part);
            check(written > 0, "Writing SVG to Inkscape stdout failed");
            bytes += written;
            size -= written;
        }
    });
}

extern "C" int svg_decoder_open(const wchar_t* path, const char* device,
                                const char* config, Decoder** out) noexcept {
    return protect([&] {
        auto d = std::make_unique<Decoder>();
        d->core.add_extension<GateUp, Routed>();
        d->core.set_property("GPU", ov::AnyMap{{"CONFIG_FILE", std::string(config)}});
        auto graph = d->core.read_model(path);
        d->model = d->core.compile_model(graph, device, ov::hint::inference_precision(ov::element::f16));
        check(d->model.get_property(ov::execution_devices) == std::vector<std::string>{device},
              "Unexpected OpenVINO execution devices");
        int gate = 0, routed = 0;
        for (const auto& op : d->model.get_runtime_model()->get_ordered_ops()) {
            const auto& info = op->get_rt_info();
            auto it = info.find("primitiveType");
            if (it != info.end()) {
                const auto type = it->second.as<std::string>();
                gate += type.substr(0, type.find("__")) == "gate";
                routed += type.substr(0, type.find("__")) == "routed";
            }
        }
        check(gate == 11 && routed == 11, "Expected 11 GateUp and 11 Routed GPU kernels");
        d->req = d->model.create_infer_request();
        d->states = d->req.query_state();
        check(d->states.size() == 24, "Expected 24 KV states");
        for (size_t i = 0; i < d->input.size(); ++i) {
            d->input[i] = d->req.get_input_tensor(i);
            check(d->input[i].get_element_type() == ov::element::f32 &&
                  d->input[i].get_size() == (i == 0 ? 1280 : 128), "Unexpected decoder input");
        }
        *out = d.release();
    });
}

extern "C" void svg_decoder_close(Decoder* d) noexcept { delete d; }

extern "C" int svg_decoder_seed(Decoder* d, const uint8_t* const* cache, size_t count,
                                size_t bytes) noexcept {
    return protect([&] {
        check(count == 24 && bytes == 10 * prefix_rows * 128 * sizeof(uint16_t),
              "Unexpected KV prefix size");
        d->req.reset_state();
        std::array<bool, 24> initialized{};
        for (auto& state : d->states) {
            const auto name = state.get_name();
            const auto end = name.find("new_");
            const auto key = name.substr(0, end);
            check(key.size() >= 2 && (key[0] == 'k' || key[0] == 'v'), "Invalid KV state name");
            size_t consumed = 0;
            const auto layer = std::stoul(key.substr(1), &consumed);
            check(layer < 12 && consumed + 1 == key.size(), "Invalid KV state layer");
            const auto index = layer * 2 + (key[0] == 'v');
            check(!initialized[index], "Duplicate KV state");
            ov::Tensor seed(ov::element::f16, cache_shape);
            std::memcpy(seed.data(), cache[index], bytes);
            state.set_state(seed);
            initialized[index] = true;
        }
    });
}

extern "C" int svg_decoder_start(Decoder* d, const float* hidden,
                                 const float* cos, const float* sin) noexcept {
    return protect([&] {
        const std::array<const float*, 3> values{hidden, cos, sin};
        for (size_t i = 0; i < values.size(); ++i)
            std::memcpy(d->input[i].data(), values[i], d->input[i].get_byte_size());
        d->req.start_async();
    });
}

extern "C" int svg_decoder_wait(Decoder* d, int ms, float* value, int32_t* token) noexcept {
    bool done = false;
    const auto status = protect([&] {
        done = d->req.wait_for(std::chrono::milliseconds(ms));
        if (!done)
            return;
        const auto best = d->req.get_output_tensor(0);
        const auto index = d->req.get_output_tensor(1);
        check(best.get_size() == 1 && index.get_size() == 1, "Unexpected greedy output size");
        *value = *best.data<const float>();
        *token = *index.data<const int32_t>();
    });
    return status < 0 ? status : int(done);
}

extern "C" void svg_decoder_cancel(Decoder* d) noexcept {
    try { d->req.cancel(); } catch (...) {}
    try { d->req.wait(); } catch (...) {}
}

extern "C" int svg_memory_open(IDXGIAdapter3** out) noexcept {
    return protect([&] {
        using Microsoft::WRL::ComPtr;
        ComPtr<IDXGIFactory1> factory;
        check(SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))), "Cannot create DXGI factory");
        for (UINT i = 0; ; ++i) {
            ComPtr<IDXGIAdapter1> adapter;
            if (factory->EnumAdapters1(i, &adapter) == DXGI_ERROR_NOT_FOUND)
                break;
            check(bool(adapter), "Cannot enumerate DXGI adapter");
            DXGI_ADAPTER_DESC1 desc{};
            check(SUCCEEDED(adapter->GetDesc1(&desc)), "Cannot identify DXGI adapter");
            if (std::wstring(desc.Description).find(L"B580") != std::wstring::npos) {
                check(SUCCEEDED(adapter->QueryInterface(IID_PPV_ARGS(out))), "Cannot open B580 counters");
                return;
            }
        }
        throw std::runtime_error("DXGI could not find Intel Arc B580");
    });
}

extern "C" int svg_memory_sample(IDXGIAdapter3* adapter, uint64_t* local, uint64_t* nonlocal) noexcept {
    return protect([&] {
        DXGI_QUERY_VIDEO_MEMORY_INFO info{};
        check(SUCCEEDED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info)),
              "Cannot query local video memory");
        *local = info.CurrentUsage;
        check(SUCCEEDED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &info)),
              "Cannot query nonlocal video memory");
        *nonlocal = info.CurrentUsage;
    });
}

extern "C" void svg_memory_close(IDXGIAdapter3* adapter) noexcept { adapter->Release(); }
