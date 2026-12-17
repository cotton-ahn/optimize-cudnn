// Optional cuDNN 9 replay. Only prepare a replacement during PyTorch's
// workspace query, before it allocates the variant pack. Build descriptors
// with the real cuDNN functions, never deserialize a user-provided plan.
#include <algorithm>
#include <memory>
#include <shared_mutex>
#include <unordered_map>
#include <unordered_set>

namespace replay {
using D = cudnnBackendDescriptor_t;
using Attr = cudnnBackendAttributeName_t;
using Type = cudnnBackendAttributeType_t;
struct Rule {
    int64_t flags, engine, workspace, count;
    int64_t keys[64], values[64];
    char signature[65];  // Original graph SHA-256 as NUL-terminated hex.
};
using Lookup = int (*)(const char*, Rule*, int);
// Never retire a ctypes closure while a worker is using it. This lock
// covers cold plan creation only. No Python calls on the execution path.
static std::shared_mutex registration;
static std::atomic<Lookup> lookup{nullptr};
static std::atomic<long long> executions{0}, failures{0}, prepared{0}, misses{0};
static std::atomic<int> error_line{0}, error_code{0};
static thread_local bool nested = false;
#define OC_CUDNN(name) reinterpret_cast<decltype(&name)>(resolve(#name))
static auto real_get() {
    static auto get = OC_CUDNN(cudnnBackendGetAttribute);
    return get;
}
static auto real_destroy() {
    static auto destroy = OC_CUDNN(cudnnBackendDestroyDescriptor);
    return destroy;
}
struct Failure { int line; int code; };
#define OC_CHECK(expr) do { int rc = (expr); if (rc) throw Failure{__LINE__, rc}; } while(0)
struct Descriptor {
    D ptr = nullptr;
    explicit Descriptor(cudnnBackendDescriptorType_t kind) {
        static auto create = OC_CUDNN(cudnnBackendCreateDescriptor);
        OC_CHECK(create(kind, &ptr));
    }
    Descriptor(const Descriptor&) = delete;
    ~Descriptor() { if (ptr) real_destroy()(ptr); }
    void read(D parent, Attr name) {
        int64_t n = 0;
        OC_CHECK(real_get()(parent, name, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &n, &ptr));
        OC_CHECK(n != 1);
    }
    void set(Attr name, Type type, const void *data, int64_t count=1) {
        static auto put = OC_CUDNN(cudnnBackendSetAttribute);
        OC_CHECK(put(ptr, name, type, count, data));
    }
    void finish(int line) {
        static auto finalize = OC_CUDNN(cudnnBackendFinalize);
        if (auto rc = finalize(ptr)) throw Failure{line, int(rc)};
    }
};
// Each signature shares its control and counters across descriptors, including
// later preparations after PyTorch evicts and re-creates a cached plan.
struct Control {
    bool active = true;  // Guarded by Cache::mutex, sampled at dispatch.
    std::atomic<long long> executions{0}, failures{0};
};
struct Entry {
    std::shared_ptr<Control> control;
    Descriptor plan{CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR};
    // The deprecated plan attribute may be empty. Bind to the handle of
    // the actual first execution, not the descriptor used at build time.
    std::atomic<cudnnHandle_t> bound{nullptr};
    bool accepts(cudnnHandle_t handle) {
        auto current = bound.load();
        if (!current && bound.compare_exchange_strong(current, handle)) return true;
        return current == handle;
    }
    int64_t workspace = 0;
    std::atomic<bool> usable{true};
};
struct Cache {
    std::mutex mutex;
    std::unordered_map<D, std::shared_ptr<Entry>> plans;
    std::unordered_map<std::string, std::shared_ptr<Control>> controls;
    std::unordered_set<std::string> selected;
    bool all = true;
};
// PyTorch thread-local caches may destroy descriptors late during teardown.
static Cache& cache() { static auto *state = new Cache; return *state; }
static std::atomic<bool> populated{false};
static std::shared_ptr<Entry> find(D key, bool executing = false) {
    if (!populated.load() || nested) return {};
    auto &c = cache();
    std::lock_guard<std::mutex> lock(c.mutex);
    auto it = c.plans.find(key);
    if (it == c.plans.end() || (executing && !it->second->control->active)) return {};
    return it->second;
}
static void remove(D key) {
    if (!populated.load()) return;
    std::shared_ptr<Entry> old;
    auto &c = cache();
    std::lock_guard<std::mutex> lock(c.mutex);
    auto it = c.plans.find(key);
    if (it != c.plans.end()) {
        old = std::move(it->second);
        c.plans.erase(it);
    }
}
static std::string describe(D plan) {
    int64_t n = 0;
    auto attr = CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION;
    if (real_get()(plan, attr, CUDNN_TYPE_CHAR, 0, &n, nullptr) || n < 1 || n > 1048576)
        return {};
    std::string text(n, '\0');
    OC_CHECK(real_get()(plan, attr, CUDNN_TYPE_CHAR, n, &n, text.data()));
    return text;
}
static std::shared_ptr<Entry> build(D original, const Rule& rule) {
    Descriptor cfg0(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
    Descriptor engine0(CUDNN_BACKEND_ENGINE_DESCRIPTOR);
    Descriptor graph(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
    cfg0.read(original, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG);
    engine0.read(cfg0.ptr, CUDNN_ATTR_ENGINECFG_ENGINE);
    graph.read(engine0.ptr, CUDNN_ATTR_ENGINE_OPERATION_GRAPH);
    Descriptor engine(CUDNN_BACKEND_ENGINE_DESCRIPTOR);
    engine.set(CUDNN_ATTR_ENGINE_OPERATION_GRAPH, CUDNN_TYPE_BACKEND_DESCRIPTOR, &graph.ptr);
    engine.set(CUDNN_ATTR_ENGINE_GLOBAL_INDEX, CUDNN_TYPE_INT64, &rule.engine);
    engine.finish(__LINE__);
    if (rule.flags) {
        cudnnBackendNumericalNote_t notes[CUDNN_NUMERICAL_NOTE_TYPE_COUNT];
        int64_t count = 0;
        OC_CHECK(real_get()(engine.ptr, CUDNN_ATTR_ENGINE_NUMERICAL_NOTE, CUDNN_TYPE_NUMERICAL_NOTE,
                            CUDNN_NUMERICAL_NOTE_TYPE_COUNT, &count, notes));
        OC_CHECK(count > CUDNN_NUMERICAL_NOTE_TYPE_COUNT);
        for (int64_t i=0; i<count; ++i) {
            if (rule.flags & 1) OC_CHECK(notes[i] == CUDNN_NUMERICAL_NOTE_NONDETERMINISTIC);
            if (rule.flags & 2) OC_CHECK(notes[i] == CUDNN_NUMERICAL_NOTE_DOWN_CONVERT_INPUTS ||
                                         notes[i] == CUDNN_NUMERICAL_NOTE_TENSOR_CORE);
        }
    }
    Descriptor cfg(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
    cfg.set(CUDNN_ATTR_ENGINECFG_ENGINE, CUDNN_TYPE_BACKEND_DESCRIPTOR, &engine.ptr);
    std::vector<std::unique_ptr<Descriptor>> holders;
    std::vector<D> choices;
    OC_CHECK(rule.count < 0 || rule.count > 64);
    for (int i=0; i<rule.count; ++i) {
        auto knob = std::make_unique<Descriptor>(CUDNN_BACKEND_KNOB_CHOICE_DESCRIPTOR);
        OC_CHECK(rule.keys[i] < 0 || rule.keys[i] >= CUDNN_KNOB_TYPE_COUNTS);
        auto type = static_cast<cudnnBackendKnobType_t>(rule.keys[i]);
        knob->set(CUDNN_ATTR_KNOB_CHOICE_KNOB_TYPE, CUDNN_TYPE_KNOB_TYPE, &type);
        knob->set(CUDNN_ATTR_KNOB_CHOICE_KNOB_VALUE, CUDNN_TYPE_INT64, &rule.values[i]);
        knob->finish(__LINE__);
        choices.push_back(knob->ptr);
        holders.emplace_back(std::move(knob));
    }
    if (!choices.empty())
        cfg.set(CUDNN_ATTR_ENGINECFG_KNOB_CHOICES, CUDNN_TYPE_BACKEND_DESCRIPTOR, choices.data(), choices.size());
    cfg.finish(__LINE__);
    auto result = std::make_shared<Entry>();
    int64_t n = 0;
    cudnnHandle_t handle = nullptr;
    OC_CHECK(real_get()(original, CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, 1, &n, &handle));
    result->plan.set(CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, &handle);
    result->plan.set(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, CUDNN_TYPE_BACKEND_DESCRIPTOR, &cfg.ptr);
    result->plan.finish(__LINE__);
    OC_CHECK(real_get()(result->plan.ptr, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
                        CUDNN_TYPE_INT64, 1, &n, &result->workspace));
    OC_CHECK(n != 1 || result->workspace != rule.workspace || result->workspace < 0);
    return result;
}
static void prepare(D original, int64_t& bytes, Lookup cb) {
    if (auto e = find(original)) {
        if (!e->usable) return;
        bytes = std::max(bytes, e->workspace);
        return;
    }
    struct Nest { Nest(){nested=true;} ~Nest(){nested=false;} } scope;
    Rule rule{};
    auto text = describe(original);
    if (text.empty() || !cb(text.c_str(), &rule, 0)) {
        ++misses;
        return;
    }
    auto entry = build(original, rule);
    auto actual = describe(entry->plan.ptr);
    OC_CHECK(actual.empty() || !cb(actual.c_str(), &rule, 1));
    auto& c = cache();
    std::lock_guard<std::mutex> lock(c.mutex);
    if (lookup.load() != cb) return;
    // Even disabled replacements need the full workspace from the first
    // query. PyTorch may cache that size across all future comparisons.
    auto control = c.controls.find(rule.signature);
    if (control == c.controls.end()) {
        auto state = std::make_shared<Control>();
        state->active = c.all || c.selected.count(rule.signature);
        control = c.controls.emplace(rule.signature, std::move(state)).first;
    }
    entry->control = control->second;
    auto it = c.plans.emplace(original, entry);
    bytes = std::max(bytes, it.first->second->workspace);
    populated = true;
    ++prepared;
}
#undef OC_CHECK
#undef OC_CUDNN
}

extern "C" void oc_replay(replay::Lookup cb) {
    using namespace replay;
    std::unique_lock<std::shared_mutex> lock_registration(registration);
    lookup = nullptr;
    decltype(cache().plans) previous;
    {
        auto &c = cache();
        std::lock_guard<std::mutex> lock(c.mutex);
        populated = false;
        c.plans.swap(previous);
        // Retain final aggregate statistics for callers reporting after close.
        // In-flight calls hold their own Entry and cannot update a new session.
        for (auto &item : c.controls) {
            executions += item.second->executions.load();
            failures += item.second->failures.load();
        }
        c.controls.clear();
        c.selected.clear();
        c.all = true;
        if (cb) {
            executions = failures = prepared = misses = error_line = error_code = 0;
            lookup = cb;
        }
    }
}
// n = -1 enables every entry. An empty selection forces original cuDNN.
// The same lock orders selection updates, cold insertions and hot dispatch.
extern "C" int oc_replay_active(const char *const *names, int64_t n) {
    if (n < -1 || (n > 0 && !names)) return -1;
    try {
        std::unordered_set<std::string> next;
        for (int64_t i = 0; i < n; ++i) next.emplace(names[i]);
        auto &c = replay::cache();
        std::lock_guard<std::mutex> lock(c.mutex);
        if (!replay::lookup.load()) return -1;
        c.selected.swap(next);
        c.all = n == -1;
        for (auto &item : c.controls)
            item.second->active = c.all || c.selected.count(item.first);
        return 0;
    } catch (...) { return -1; }
}
extern "C" int oc_replay_counts(const char *const *names, int64_t n, int64_t *out) {
    if (n < 0 || (n && (!names || !out))) return -1;
    try {
        auto &c = replay::cache();
        std::lock_guard<std::mutex> lock(c.mutex);
        if (!replay::lookup.load()) return -1;
        for (int64_t i = 0; i < n; ++i) {
            auto it = c.controls.find(names[i]);
            out[i] = it == c.controls.end() ? 0 : it->second->executions.load();
        }
        return 0;
    } catch (...) { return -1; }
}
extern "C" long long oc_replay_count(int which) {
    using namespace replay;
    if (which == 0 || which == 2) {
        auto &c = cache();
        std::lock_guard<std::mutex> lock(c.mutex);
        long long total = which == 0 ? executions.load() : failures.load();
        for (auto &item : c.controls) {
            auto &state = *item.second;
            total += which == 0 ? state.executions.load() : state.failures.load();
        }
        return total;
    }
    switch (which) {
    case 1: return prepared;
    case 3: return misses;
    case 4: return error_line;
    default: return error_code;
    }
}
extern "C" cudnnStatus_t cudnnBackendDestroyDescriptor(cudnnBackendDescriptor_t d) {
    if (legacy::enabled) legacy::remove(d);
    replay::remove(d);
    auto destroy = replay::real_destroy();
    return destroy ? destroy(d) : CUDNN_STATUS_NOT_INITIALIZED;
}
extern "C" cudnnStatus_t cudnnBackendGetAttribute(
    cudnnBackendDescriptor_t d, cudnnBackendAttributeName_t attr,
    cudnnBackendAttributeType_t type, int64_t count, int64_t* found, void* data) {
    auto get = replay::real_get();
    if (!get) return CUDNN_STATUS_NOT_INITIALIZED;
    auto status = get(d, attr, type, count, found, data);
    if (legacy::enabled && status == CUDNN_STATUS_SUCCESS && attr == CUDNN_ATTR_ENGINEHEUR_RESULTS &&
        type == CUDNN_TYPE_BACKEND_DESCRIPTOR && data && count > 0) {
        try { legacy::link(d, static_cast<replay::D*>(data), found ? std::min(count,*found) : count); }
        catch (...) {}
    }
    if (status == CUDNN_STATUS_SUCCESS && attr == CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE &&
        type == CUDNN_TYPE_INT64 && count == 1 && data && !replay::nested && replay::lookup.load()) {
        std::shared_lock<std::shared_mutex> lock(replay::registration);
        if (auto cb = replay::lookup.load()) {
            try { replay::prepare(d, *static_cast<int64_t*>(data), cb); }
            catch (const replay::Failure &exc) {
                ++replay::failures;
                replay::error_line = exc.line;
                replay::error_code = exc.code;
            } catch (...) { ++replay::failures; }
        }
    }
    return status;
}
