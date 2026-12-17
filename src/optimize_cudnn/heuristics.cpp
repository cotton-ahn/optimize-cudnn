// Optional Linux cuDNN 9 interposer. Load in a fresh process before libtorch.
// Heuristic overrides, tracing and per-operation replay are independent opt-ins.
#include <cudnn_graph.h>
#include <atomic>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <vector>
static_assert(CUDNN_MAJOR == 9);
#include "legacy_trace.h"

namespace {
std::atomic<int> selected{-1};
std::atomic<long long> overrides{0};
std::atomic<bool> tracing{false};
std::mutex guard;
std::vector<std::string> plans;

void* resolve(const char* symbol) {
    // PyTorch can load its dependencies with RTLD_LOCAL.
    static void* library = dlopen("libcudnn.so.9", RTLD_LAZY | RTLD_NOLOAD);
    return library ? dlsym(library, symbol) : nullptr;
}

void record_plan(cudnnBackendDescriptor_t plan) {
    static auto get = reinterpret_cast<decltype(&cudnnBackendGetAttribute)>(
        resolve("cudnnBackendGetAttribute"));
    if (!get) return;
    std::lock_guard<std::mutex> lock(guard);
    if (!tracing || plans.size() >= 4096) return;
    constexpr auto key = CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION;
    int64_t size = 0;
    if (get(plan, key, CUDNN_TYPE_CHAR, 0, &size, nullptr) != CUDNN_STATUS_SUCCESS ||
        size <= 0 || size > (1 << 20)) {
        if (legacy::enabled) {
            auto text = legacy::snapshot(plan);
            if (!text.empty()) plans.emplace_back(std::move(text));
        }
        return;
    }
    std::string text(size, '\0');
    if (get(plan, key, CUDNN_TYPE_CHAR, size, &size, text.data()) == CUDNN_STATUS_SUCCESS)
        plans.emplace_back(std::move(text));
}
}

#include "replay.h"

extern "C" int oc_legacy_capture(int flag) {
    auto &t = legacy::trace();
    std::scoped_lock lock(guard, t.mutex);
    if (flag && (legacy::enabled || tracing)) return -1;
    legacy::enabled = flag != 0;
    if (!flag) {
        decltype(t.fields){}.swap(t.fields);
        decltype(plans){}.swap(plans);
    }
    return 0;
}

extern "C" int oc_mode(int request) {
    int mode = -1;
    if (request == 1) mode = CUDNN_HEUR_MODE_A;
    if (request == 2) mode = CUDNN_HEUR_MODE_B;
    if (request == 3) mode = CUDNN_HEUR_MODE_FALLBACK;
    overrides = 0;
    selected = mode;
    return mode;
}
extern "C" long long oc_count() { return overrides.load(); }
extern "C" int oc_trace(int enabled) {
    std::lock_guard<std::mutex> lock(guard);
    tracing = enabled;
    if (enabled) plans.clear();
    return static_cast<int>(plans.size());
}
extern "C" const char* oc_plan(int index) {
    std::lock_guard<std::mutex> lock(guard);
    return !tracing && index >= 0 && static_cast<size_t>(index) < plans.size()
        ? plans[index].c_str() : nullptr;
}

extern "C" cudnnStatus_t cudnnBackendSetAttribute(
    cudnnBackendDescriptor_t descriptor, cudnnBackendAttributeName_t name,
    cudnnBackendAttributeType_t type, int64_t count, const void* data) {
    static auto set = reinterpret_cast<decltype(&cudnnBackendSetAttribute)>(
        resolve("cudnnBackendSetAttribute"));
    if (!set) return CUDNN_STATUS_NOT_INITIALIZED;
    int target = selected.load();
    if (target >= 0 && name == CUDNN_ATTR_ENGINEHEUR_MODE &&
        type == CUDNN_TYPE_HEUR_MODE && count == 1 && data) {
        auto requested = *static_cast<const cudnnBackendHeurMode_t*>(data);
        auto mode = static_cast<cudnnBackendHeurMode_t>(target);
        if (requested != CUDNN_HEUR_MODE_FALLBACK && requested != mode) {
            auto status = set(descriptor, name, type, count, &mode);
            if (status == CUDNN_STATUS_SUCCESS) {
                ++overrides;
                return status;
            }
        }
    }
    auto status = set(descriptor, name, type, count, data);
    if (legacy::enabled && status == CUDNN_STATUS_SUCCESS) {
        try { legacy::save(descriptor, name, type, count, data); }
        catch (...) {}
    }
    return status;
}

extern "C" cudnnStatus_t cudnnBackendExecute(
    cudnnHandle_t handle, cudnnBackendDescriptor_t plan, cudnnBackendDescriptor_t pack) {
    static auto execute = reinterpret_cast<decltype(&cudnnBackendExecute)>(
        resolve("cudnnBackendExecute"));
    if (!execute) return CUDNN_STATUS_NOT_INITIALIZED;
    auto entry = replay::find(plan, true);
    auto actual = plan;
    if (entry && entry->accepts(handle) && entry->usable) actual = entry->plan.ptr;
    auto status = execute(handle, actual, pack);
    if (actual != plan) {
        if (status == CUDNN_STATUS_SUCCESS) entry->control->executions.fetch_add(1, std::memory_order_relaxed);
        else {
            entry->control->failures.fetch_add(1, std::memory_order_relaxed);
            entry->usable = false;
            // A device fault may already have written data. Only retry an
            // explicitly unsupported plan, never mask execution failures.
            if (status != CUDNN_STATUS_NOT_SUPPORTED) return status;
            status = execute(handle, plan, pack);
            actual = plan;
        }
    }
    if (status == CUDNN_STATUS_SUCCESS && tracing) {
        try { record_plan(actual); }
        catch (...) { /* Optional diagnostics must never break training. */ }
    }
    return status;
}

static std::string legacy::snapshot(D plan) {
    using namespace replay;
    auto &t = trace();
    std::string attrs;
    {
        std::lock_guard<std::mutex> lock(t.mutex);
        auto hit = t.fields.find(plan);
        if (hit == t.fields.end()) return {};
        attrs = hit->second;
    }
    Descriptor cfg(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR), engine(CUDNN_BACKEND_ENGINE_DESCRIPTOR);
    cfg.read(plan, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG);
    engine.read(cfg.ptr, CUDNN_ATTR_ENGINECFG_ENGINE);
    auto get = real_get();
    int64_t id = -1, n = 0;
    if (get(engine.ptr,CUDNN_ATTR_ENGINE_GLOBAL_INDEX,CUDNN_TYPE_INT64,1,&n,&id) || n!=1) return {};
    std::string text = "{\"legacy\":{" + attrs + "},\"engineId\":" + std::to_string(id) + ",\"knobs\":[";
    // Early 9.x reports zero choices on a count-only query. Request a
    // preallocated array of descriptors just as cuDNN Frontend does.
    std::vector<std::unique_ptr<Descriptor>> holders;
    std::vector<D> choices;
    for (int i=0; i<CUDNN_KNOB_TYPE_COUNTS; ++i) {
        holders.emplace_back(std::make_unique<Descriptor>(CUDNN_BACKEND_KNOB_CHOICE_DESCRIPTOR));
        choices.push_back(holders.back()->ptr);
    }
    int64_t count = 0;
    if (get(cfg.ptr, CUDNN_ATTR_ENGINECFG_KNOB_CHOICES, CUDNN_TYPE_BACKEND_DESCRIPTOR,
            choices.size(), &count, choices.data()) || count < 0 || count > CUDNN_KNOB_TYPE_COUNTS) return {};
    for (int i=0; i<count; ++i) {
        int64_t value;
        cudnnBackendKnobType_t type;
        if (get(choices[i],CUDNN_ATTR_KNOB_CHOICE_KNOB_TYPE,CUDNN_TYPE_KNOB_TYPE,1,&n,&type) || n!=1 ||
            get(choices[i],CUDNN_ATTR_KNOB_CHOICE_KNOB_VALUE,CUDNN_TYPE_INT64,1,&n,&value) || n!=1) return {};
        if (i) text += ",";
        text += "[" + std::to_string(type) + "," + std::to_string(value) + "]";
    }
    return text + "]}";
}
