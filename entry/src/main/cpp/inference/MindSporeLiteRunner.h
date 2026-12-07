#ifndef OHOS_NATIVE_AI_ENGINE_MINDSPORE_LITE_RUNNER_H
#define OHOS_NATIVE_AI_ENGINE_MINDSPORE_LITE_RUNNER_H

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include <mindspore/context.h>
#include <mindspore/model.h>

struct MindSporeTensorSnapshot {
    std::string name;
    int dataType = 0;
    int format = 0;
    std::vector<int64_t> shape;
    int64_t elementCount = 0;
    size_t dataSize = 0;
    std::vector<double> values;
};

struct MindSporeRunResult {
    bool success = false;
    std::string error;
    double elapsedMs = 0.0;
    double preprocessMs = 0.0;
    std::string requestedBackend;
    std::string backend;
    std::string deviceName;
    size_t deviceId = 0;
    bool fallbackOccurred = false;
    std::string fallbackReason;
    std::vector<MindSporeTensorSnapshot> tensors;
};

struct MindSporeNnrtDevice {
    size_t id = 0;
    int type = 0;
    std::string name;
};

class MindSporeLiteRunner {
public:
    MindSporeLiteRunner() = default;
    ~MindSporeLiteRunner();

    MindSporeLiteRunner(const MindSporeLiteRunner&) = delete;
    MindSporeLiteRunner& operator=(const MindSporeLiteRunner&) = delete;

    MindSporeRunResult Init(const std::string& modelPath, int32_t threadCount, bool enableFp16,
        const std::string& backend = "cpu", const std::string& nnrtDeviceName = "");
    static std::vector<MindSporeNnrtDevice> GetNnrtDevices();
    MindSporeRunResult Predict(const std::vector<double>& inputValues, size_t maxOutputValues);
    MindSporeRunResult PredictInputs(const std::vector<std::vector<double>>& inputValues,
        size_t maxOutputValues);
    MindSporeRunResult PredictRgba(const uint8_t* rgba, size_t dataSize, int32_t width, int32_t height,
        int32_t rowStride, size_t maxOutputValues);
    void Release();
    bool IsInitialized() const;

private:
    MindSporeRunResult BuildLocked(const std::string& modelPath, int32_t threadCount, bool enableFp16,
        const std::string& backend, const std::string& nnrtDeviceName);
    bool FallbackToCpuLocked(const std::string& reason, std::string& error);
    void AddRuntimeMetadataLocked(MindSporeRunResult& result) const;
    void ReleaseLocked();
    MindSporeRunResult RunModelLocked(size_t maxOutputValues);
    static MindSporeTensorSnapshot DescribeTensor(OH_AI_TensorHandle tensor, size_t maxValues);
    static bool FillTensor(OH_AI_TensorHandle tensor, const std::vector<double>& values, std::string& error);
    static bool FillTensorFromRgba(OH_AI_TensorHandle tensor, const uint8_t* rgba, size_t dataSize,
        int32_t width, int32_t height, int32_t rowStride, std::string& error);

    mutable std::mutex mutex_;
    OH_AI_ModelHandle model_ = nullptr;
    OH_AI_ContextHandle context_ = nullptr;
    OH_AI_DeviceInfoHandle deviceInfo_ = nullptr;
    std::string modelPath_;
    int32_t threadCount_ = 2;
    bool enableFp16_ = false;
    bool allowPredictFallback_ = false;
    std::string requestedBackend_ = "cpu";
    std::string currentBackend_;
    std::string currentDeviceName_;
    size_t currentDeviceId_ = 0;
    std::string fallbackReason_;
};

#endif
