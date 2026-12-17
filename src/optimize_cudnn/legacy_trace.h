// Optional capture for early cuDNN 9 wheels without execution-plan JSON.
// Follow actual descriptor edges, including each heuristic result. Never
// infer a convolution by position in a stream of executions.
#include <unordered_map>
namespace legacy {
using D = cudnnBackendDescriptor_t;
static std::atomic<bool> enabled{false};
struct Trace {
    std::mutex mutex;
    std::unordered_map<D, std::string> fields;
};
static Trace& trace() { static auto *state = new Trace; return *state; }
static void remove(D key) {
    auto &t = trace();
    std::lock_guard<std::mutex> lock(t.mutex);
    t.fields.erase(key);
}
static void link(D source, D* dest, int64_t n) {
    auto &t = trace();
    std::lock_guard<std::mutex> lock(t.mutex);
    if (!enabled) return;
    auto it = t.fields.find(source);
    if (it == t.fields.end()) return;
    auto record = it->second;
    for (int64_t i=0; i<n; ++i) t.fields[dest[i]] = record;
}
static void save(D d, cudnnBackendAttributeName_t name, cudnnBackendAttributeType_t type,
                 int64_t n, const void *data) {
    if (!data || n < 1 || n > 8) return;
    if (name == CUDNN_ATTR_OPERATIONGRAPH_OPS || name == CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH ||
        name == CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG) {
        if (type == CUDNN_TYPE_BACKEND_DESCRIPTOR && n == 1)
            link(*static_cast<const D*>(data), &d, 1);
        return;
    }
    bool tensor = name >= CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT && name <= CUDNN_ATTR_TENSOR_RAGGED_OFFSET_DESC;
    bool conv = name >= CUDNN_ATTR_CONVOLUTION_COMP_TYPE && name <= CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS;
    bool op = name >= CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA &&
              name <= CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DY;
    if (!tensor && !conv && !op) return;
    auto &t = trace();
    std::lock_guard<std::mutex> lock(t.mutex);
    if (!enabled) return;
    std::string value;
    if (op && type == CUDNN_TYPE_BACKEND_DESCRIPTOR && n == 1) {
        auto found = t.fields.find(*static_cast<const D*>(data));
        if (found == t.fields.end()) return;
        value = "{" + found->second + "}";
    } else if (type == CUDNN_TYPE_INT64) {
        auto p = static_cast<const int64_t*>(data);
        for (int64_t i=0; i<n; ++i) value += (i ? "," : "") + std::to_string(p[i]);
        if (n != 1) value = "[" + value + "]";
    } else if (type == CUDNN_TYPE_DATA_TYPE)
        value = std::to_string(*static_cast<const cudnnDataType_t*>(data));
    else if (type == CUDNN_TYPE_CONVOLUTION_MODE)
        value = std::to_string(*static_cast<const cudnnConvolutionMode_t*>(data));
    else if (type == CUDNN_TYPE_FLOAT) {
        auto f = *static_cast<const float*>(data);
        if (f != 0 && f != 1) return;
        value = f == 0 ? "0.0" : "1.0";
    } else if (tensor) {
        // Reject explicit packing, virtual or by-value tensor flags during
        // normalization rather than assuming the dense tensor defaults.
        value = "null";
    } else return;
    auto &record = t.fields[d];
    if (!record.empty()) record += ",";
    record += "\"" + std::to_string(name) + "\":" + value;
}
static std::string snapshot(D plan);
}
