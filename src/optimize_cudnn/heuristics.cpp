// Optional Linux cuDNN 9 interposer. Load in a fresh process before libtorch.
// Heuristic overrides, tracing and per-operation replay are independent opt-ins.
#include <cudnn_graph.h>
#include <atomic>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <vector>
static_assert(CUDNN_MAJOR == 9);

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
        size <= 0 || size > (1 << 20)) return;
    std::string text(size, '\0');
    if (get(plan, key, CUDNN_TYPE_CHAR, size, &size, text.data()) == CUDNN_STATUS_SUCCESS)
        plans.emplace_back(std::move(text));
}
}

#include "replay.h"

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
    return set(descriptor, name, type, count, data);
}

extern "C" cudnnStatus_t cudnnBackendExecute(
    cudnnHandle_t handle, cudnnBackendDescriptor_t plan, cudnnBackendDescriptor_t pack) {
    static auto execute = reinterpret_cast<decltype(&cudnnBackendExecute)>(
        resolve("cudnnBackendExecute"));
    if (!execute) return CUDNN_STATUS_NOT_INITIALIZED;
    auto entry = replay::find(plan);
    auto actual = plan;
    if (entry && entry->accepts(handle) && entry->usable) actual = entry->plan.ptr;
    auto status = execute(handle, actual, pack);
    if (actual != plan) {
        if (status == CUDNN_STATUS_SUCCESS) ++replay::executions;
        else {
            ++replay::failures;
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
