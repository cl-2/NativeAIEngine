#include "MindSporeLiteRunner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>

#include <hitrace/trace.h>
#include <mindspore/data_type.h>
#include <mindspore/status.h>
#include <mindspore/tensor.h>

namespace {
class ScopedInferenceTrace final {
public:
    explicit ScopedInferenceTrace(const char* name) { OH_HiTrace_StartTrace(name); }
    ~ScopedInferenceTrace() { OH_HiTrace_FinishTrace(); }
    ScopedInferenceTrace(const ScopedInferenceTrace&) = delete;
    ScopedInferenceTrace& operator=(const ScopedInferenceTrace&) = delete;
};

template<typename T, typename std::enable_if<std::is_integral<T>::value, int>::type = 0>
T ConvertValue(double value)
{
    const double rounded = std::round(value);
    const auto low = static_cast<double>(std::numeric_limits<T>::lowest());
    const auto high = static_cast<double>(std::numeric_limits<T>::max());
    return static_cast<T>(std::max(low, std::min(rounded, high)));
}

template<typename T, typename std::enable_if<std::is_floating_point<T>::value, int>::type = 0>
T ConvertValue(double value)
{
    return static_cast<T>(value);
}

template<typename T>
void FillTyped(void* data, int64_t count, const std::vector<double>& values)
{
    auto* output = static_cast<T*>(data);
    if (values.empty()) {
        std::fill(output, output + count, T{});
        return;
    }
    for (int64_t i = 0; i < count; ++i) {
        output[i] = ConvertValue<T>(values[static_cast<size_t>(i) % values.size()]);
    }
}

template<typename T>
std::vector<double> ReadTyped(const void* data, int64_t count, size_t limit)
{
    const auto* input = static_cast<const T*>(data);
    const size_t outputCount = std::min(static_cast<size_t>(std::max<int64_t>(count, 0)), limit);
    std::vector<double> values;
    values.reserve(outputCount);
    for (size_t i = 0; i < outputCount; ++i) {
        values.push_back(static_cast<double>(input[i]));
    }
    return values;
}
}

MindSporeLiteRunner::~MindSporeLiteRunner()
{
    Release();
}

std::vector<MindSporeNnrtDevice> MindSporeLiteRunner::GetNnrtDevices()
{
    size_t count = 0;
    NNRTDeviceDesc* descriptions = OH_AI_GetAllNNRTDeviceDescs(&count);
    std::vector<MindSporeNnrtDevice> devices;
    devices.reserve(count);
    for (size_t index = 0; descriptions != nullptr && index < count; ++index) {
        NNRTDeviceDesc* description = OH_AI_GetElementOfNNRTDeviceDescs(descriptions, index);
        if (description == nullptr) {
            continue;
        }
        const char* name = OH_AI_GetNameFromNNRTDeviceDesc(description);
        devices.push_back({
            OH_AI_GetDeviceIdFromNNRTDeviceDesc(description),
            static_cast<int>(OH_AI_GetTypeFromNNRTDeviceDesc(description)),
            name == nullptr ? "" : name,
        });
    }
    if (descriptions != nullptr) {
        OH_AI_DestroyAllNNRTDeviceDescs(&descriptions);
    }
    return devices;
}

MindSporeRunResult MindSporeLiteRunner::Init(const std::string& modelPath, int32_t threadCount, bool enableFp16,
    const std::string& backend, const std::string& nnrtDeviceName)
{
    std::lock_guard<std::mutex> lock(mutex_);
    ReleaseLocked();
    if (modelPath.empty()) {
        MindSporeRunResult result;
        result.error = "model path is empty";
        return result;
    }

    modelPath_ = modelPath;
    threadCount_ = std::max(1, std::min(threadCount, 8));
    enableFp16_ = enableFp16;
    requestedBackend_ = backend;
    allowPredictFallback_ = backend == "auto";
    fallbackReason_.clear();

    if (backend != "auto") {
        MindSporeRunResult result = BuildLocked(modelPath_, threadCount_, enableFp16_, backend, nnrtDeviceName);
        AddRuntimeMetadataLocked(result);
        return result;
    }

    MindSporeRunResult nnrt = BuildLocked(modelPath_, threadCount_, enableFp16_, "nnrt", nnrtDeviceName);
    if (nnrt.success) {
        AddRuntimeMetadataLocked(nnrt);
        return nnrt;
    }
    fallbackReason_ = "NNRT build failed: " + nnrt.error;
    MindSporeRunResult cpu = BuildLocked(modelPath_, threadCount_, enableFp16_, "cpu", "");
    if (!cpu.success) {
        cpu.error = fallbackReason_ + "; CPU fallback failed: " + cpu.error;
    }
    AddRuntimeMetadataLocked(cpu);
    return cpu;
}

MindSporeRunResult MindSporeLiteRunner::BuildLocked(const std::string& modelPath, int32_t threadCount,
    bool enableFp16, const std::string& backend, const std::string& nnrtDeviceName)
{
    MindSporeRunResult result;
    ReleaseLocked();
    currentBackend_.clear();
    currentDeviceName_.clear();
    currentDeviceId_ = 0;

    context_ = OH_AI_ContextCreate();
    if (backend == "nnrt") {
        std::vector<MindSporeNnrtDevice> devices = GetNnrtDevices();
        const MindSporeNnrtDevice* selected = nullptr;
        for (const auto& device : devices) {
            if ((!nnrtDeviceName.empty() && device.name == nnrtDeviceName) ||
                (nnrtDeviceName.empty() && device.type == OH_AI_NNRTDEVICE_ACCELERATOR)) {
                selected = &device;
                break;
            }
        }
        if (selected == nullptr && nnrtDeviceName.empty() && !devices.empty()) {
            selected = &devices.front();
        }
        if (selected == nullptr) {
            result.error = "no matching NNRT device";
            ReleaseLocked();
            return result;
        }
        deviceInfo_ = OH_AI_CreateNNRTDeviceInfoByName(selected->name.c_str());
        currentBackend_ = "nnrt";
        currentDeviceName_ = selected->name;
        currentDeviceId_ = selected->id;
        if (deviceInfo_ != nullptr) {
            OH_AI_DeviceInfoSetPerformanceMode(deviceInfo_, OH_AI_PERFORMANCE_HIGH);
            OH_AI_DeviceInfoSetPriority(deviceInfo_, OH_AI_PRIORITY_MEDIUM);
        }
    } else {
        deviceInfo_ = OH_AI_DeviceInfoCreate(OH_AI_DEVICETYPE_CPU);
        currentBackend_ = "cpu";
        currentDeviceName_ = "CPU";
        currentDeviceId_ = 0;
    }
    model_ = OH_AI_ModelCreate();
    if (context_ == nullptr || deviceInfo_ == nullptr || model_ == nullptr) {
        result.error = "failed to create MindSpore Lite model context";
        ReleaseLocked();
        return result;
    }

    OH_AI_ContextSetThreadNum(context_, std::max(1, std::min(threadCount, 8)));
    OH_AI_ContextSetThreadAffinityMode(context_, 0);
    if (backend != "nnrt") {
        OH_AI_DeviceInfoSetEnableFP16(deviceInfo_, enableFp16);
    }
    OH_AI_ContextAddDeviceInfo(context_, deviceInfo_);
    // The context takes ownership after AddDeviceInfo. Keeping this handle and
    // destroying it again after ContextDestroy causes a double free on device.
    deviceInfo_ = nullptr;

    const auto start = std::chrono::steady_clock::now();
    const OH_AI_Status status = OH_AI_ModelBuildFromFile(
        model_, modelPath.c_str(), OH_AI_MODELTYPE_MINDIR, context_);
    const auto end = std::chrono::steady_clock::now();
    result.elapsedMs = std::chrono::duration<double, std::milli>(end - start).count();
    if (status != OH_AI_STATUS_SUCCESS) {
        result.error = "OH_AI_ModelBuildFromFile failed, status=" + std::to_string(static_cast<int>(status));
        ReleaseLocked();
        return result;
    }

    const OH_AI_TensorHandleArray inputs = OH_AI_ModelGetInputs(model_);
    if (inputs.handle_num == 0 || inputs.handle_list == nullptr) {
        result.error = "model has no input tensors";
        ReleaseLocked();
        return result;
    }
    result.tensors.reserve(inputs.handle_num);
    for (size_t i = 0; i < inputs.handle_num; ++i) {
        result.tensors.push_back(DescribeTensor(inputs.handle_list[i], 0));
    }
    result.success = true;
    AddRuntimeMetadataLocked(result);
    return result;
}

void MindSporeLiteRunner::AddRuntimeMetadataLocked(MindSporeRunResult& result) const
{
    result.requestedBackend = requestedBackend_;
    result.backend = currentBackend_;
    result.deviceName = currentDeviceName_;
    result.deviceId = currentDeviceId_;
    result.fallbackOccurred = !fallbackReason_.empty();
    result.fallbackReason = fallbackReason_;
}

bool MindSporeLiteRunner::FallbackToCpuLocked(const std::string& reason, std::string& error)
{
    if (!allowPredictFallback_ || currentBackend_ != "nnrt") {
        return false;
    }
    fallbackReason_ = "NNRT predict failed: " + reason;
    MindSporeRunResult fallback = BuildLocked(modelPath_, threadCount_, enableFp16_, "cpu", "");
    if (!fallback.success) {
        error = fallbackReason_ + "; CPU fallback failed: " + fallback.error;
        return false;
    }
    return true;
}

MindSporeRunResult MindSporeLiteRunner::Predict(const std::vector<double>& inputValues, size_t maxOutputValues)
{
    std::lock_guard<std::mutex> lock(mutex_);
    MindSporeRunResult result;
    if (model_ == nullptr) {
        result.error = "MindSpore Lite model is not initialized";
        return result;
    }

    const OH_AI_TensorHandleArray inputs = OH_AI_ModelGetInputs(model_);
    if (inputs.handle_num == 0 || inputs.handle_list == nullptr) {
        result.error = "model input tensors are unavailable";
        return result;
    }
    for (size_t i = 0; i < inputs.handle_num; ++i) {
        if (!FillTensor(inputs.handle_list[i], inputValues, result.error)) {
            return result;
        }
    }

    result = RunModelLocked(maxOutputValues);
    if (!result.success) {
        const std::string nnrtError = result.error;
        if (FallbackToCpuLocked(nnrtError, result.error)) {
            const OH_AI_TensorHandleArray fallbackInputs = OH_AI_ModelGetInputs(model_);
            for (size_t i = 0; i < fallbackInputs.handle_num; ++i) {
                if (!FillTensor(fallbackInputs.handle_list[i], inputValues, result.error)) {
                    AddRuntimeMetadataLocked(result);
                    return result;
                }
            }
            result = RunModelLocked(maxOutputValues);
        }
    }
    AddRuntimeMetadataLocked(result);
    return result;
}

MindSporeRunResult MindSporeLiteRunner::PredictInputs(
    const std::vector<std::vector<double>>& inputValues, size_t maxOutputValues)
{
    std::lock_guard<std::mutex> lock(mutex_);
    MindSporeRunResult result;
    if (model_ == nullptr) {
        result.error = "MindSpore Lite model is not initialized";
        return result;
    }
    const OH_AI_TensorHandleArray inputs = OH_AI_ModelGetInputs(model_);
    if (inputs.handle_num != inputValues.size() || inputs.handle_list == nullptr) {
        result.error = "input tensor count mismatch, model=" + std::to_string(inputs.handle_num) +
            ", provided=" + std::to_string(inputValues.size());
        return result;
    }
    for (size_t i = 0; i < inputs.handle_num; ++i) {
        if (!FillTensor(inputs.handle_list[i], inputValues[i], result.error)) {
            return result;
        }
    }
    result = RunModelLocked(maxOutputValues);
    AddRuntimeMetadataLocked(result);
    return result;
}

MindSporeRunResult MindSporeLiteRunner::PredictRgba(const uint8_t* rgba, size_t dataSize, int32_t width,
    int32_t height, int32_t rowStride, size_t maxOutputValues)
{
    std::lock_guard<std::mutex> lock(mutex_);
    MindSporeRunResult result;
    if (model_ == nullptr) {
        result.error = "MindSpore Lite model is not initialized";
        return result;
    }
    const OH_AI_TensorHandleArray inputs = OH_AI_ModelGetInputs(model_);
    if (inputs.handle_num != 1 || inputs.handle_list == nullptr) {
        result.error = "RGBA preprocessing requires exactly one model input";
        return result;
    }

    double preprocessMs = 0;
    {
        const ScopedInferenceTrace trace("EdgeAI/RgbaPreprocess");
        const auto start = std::chrono::steady_clock::now();
        if (!FillTensorFromRgba(inputs.handle_list[0], rgba, dataSize, width, height, rowStride, result.error)) {
            return result;
        }
        preprocessMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
    }

    result = RunModelLocked(maxOutputValues);
    if (!result.success) {
        const std::string nnrtError = result.error;
        if (FallbackToCpuLocked(nnrtError, result.error)) {
            const OH_AI_TensorHandleArray fallbackInputs = OH_AI_ModelGetInputs(model_);
            if (fallbackInputs.handle_num != 1 || fallbackInputs.handle_list == nullptr ||
                !FillTensorFromRgba(fallbackInputs.handle_list[0], rgba, dataSize, width, height,
                    rowStride, result.error)) {
                AddRuntimeMetadataLocked(result);
                return result;
            }
            result = RunModelLocked(maxOutputValues);
        }
    }
    result.preprocessMs = preprocessMs;
    AddRuntimeMetadataLocked(result);
    return result;
}

MindSporeRunResult MindSporeLiteRunner::RunModelLocked(size_t maxOutputValues)
{
    MindSporeRunResult result;
    const OH_AI_TensorHandleArray inputs = OH_AI_ModelGetInputs(model_);
    if (inputs.handle_num == 0 || inputs.handle_list == nullptr) {
        result.error = "model input tensors are unavailable";
        return result;
    }

    OH_AI_TensorHandleArray outputs = OH_AI_ModelGetOutputs(model_);
    OH_AI_Status status;
    {
        const ScopedInferenceTrace trace("EdgeAI/ModelPredict");
        const auto start = std::chrono::steady_clock::now();
        status = OH_AI_ModelPredict(model_, inputs, &outputs, nullptr, nullptr);
        result.elapsedMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
    }
    if (status != OH_AI_STATUS_SUCCESS) {
        result.error = "OH_AI_ModelPredict failed, status=" + std::to_string(static_cast<int>(status));
        return result;
    }
    if (outputs.handle_num == 0 || outputs.handle_list == nullptr) {
        result.error = "model produced no output tensors";
        return result;
    }

    result.tensors.reserve(outputs.handle_num);
    for (size_t i = 0; i < outputs.handle_num; ++i) {
        result.tensors.push_back(DescribeTensor(outputs.handle_list[i], maxOutputValues));
    }
    result.success = true;
    AddRuntimeMetadataLocked(result);
    return result;
}

void MindSporeLiteRunner::Release()
{
    std::lock_guard<std::mutex> lock(mutex_);
    ReleaseLocked();
    modelPath_.clear();
    allowPredictFallback_ = false;
    requestedBackend_ = "cpu";
    currentBackend_.clear();
    currentDeviceName_.clear();
    currentDeviceId_ = 0;
    fallbackReason_.clear();
}

bool MindSporeLiteRunner::IsInitialized() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return model_ != nullptr;
}

void MindSporeLiteRunner::ReleaseLocked()
{
    if (model_ != nullptr) {
        OH_AI_ModelDestroy(&model_);
    }
    if (context_ != nullptr) {
        OH_AI_ContextDestroy(&context_);
    }
    // deviceInfo_ is only non-null when creation failed before ownership was
    // transferred to the context.
    if (deviceInfo_ != nullptr) {
        OH_AI_DeviceInfoDestroy(&deviceInfo_);
    }
}

MindSporeTensorSnapshot MindSporeLiteRunner::DescribeTensor(OH_AI_TensorHandle tensor, size_t maxValues)
{
    MindSporeTensorSnapshot snapshot;
    const char* name = OH_AI_TensorGetName(tensor);
    snapshot.name = name == nullptr ? "" : name;
    snapshot.dataType = static_cast<int>(OH_AI_TensorGetDataType(tensor));
    snapshot.format = static_cast<int>(OH_AI_TensorGetFormat(tensor));
    snapshot.elementCount = OH_AI_TensorGetElementNum(tensor);
    snapshot.dataSize = OH_AI_TensorGetDataSize(tensor);

    size_t dimensionCount = 0;
    const int64_t* shape = OH_AI_TensorGetShape(tensor, &dimensionCount);
    if (shape != nullptr) {
        snapshot.shape.assign(shape, shape + dimensionCount);
    }

    if (maxValues == 0 || snapshot.elementCount <= 0) {
        return snapshot;
    }
    const void* data = OH_AI_TensorGetData(tensor);
    if (data == nullptr) {
        return snapshot;
    }
    int64_t readableElements = snapshot.elementCount;
    const bool detectorOutput = snapshot.shape.size() == 4 &&
        ((snapshot.shape[1] == 85 && snapshot.shape[2] == 22 && snapshot.shape[3] == 22) ||
         (snapshot.shape[1] == 22 && snapshot.shape[2] == 22 && snapshot.shape[3] == 85));
    if (detectorOutput && (snapshot.format == OH_AI_FORMAT_NHWC4 ||
        snapshot.format == OH_AI_FORMAT_NC4HW4)) {
        readableElements = static_cast<int64_t>(snapshot.dataSize / sizeof(float));
    }
    switch (OH_AI_TensorGetDataType(tensor)) {
        case OH_AI_DATATYPE_NUMBERTYPE_BOOL:
        case OH_AI_DATATYPE_NUMBERTYPE_UINT8:
            snapshot.values = ReadTyped<uint8_t>(data, readableElements, maxValues);
            break;
        case OH_AI_DATATYPE_NUMBERTYPE_INT8:
            snapshot.values = ReadTyped<int8_t>(data, readableElements, maxValues);
            break;
        case OH_AI_DATATYPE_NUMBERTYPE_INT16:
            snapshot.values = ReadTyped<int16_t>(data, readableElements, maxValues);
            break;
        case OH_AI_DATATYPE_NUMBERTYPE_INT32:
            snapshot.values = ReadTyped<int32_t>(data, readableElements, maxValues);
            break;
        case OH_AI_DATATYPE_NUMBERTYPE_INT64:
            snapshot.values = ReadTyped<int64_t>(data, readableElements, maxValues);
            break;
        case OH_AI_DATATYPE_NUMBERTYPE_FLOAT32:
            snapshot.values = ReadTyped<float>(data, readableElements, maxValues);
            break;
        case OH_AI_DATATYPE_NUMBERTYPE_FLOAT64:
            snapshot.values = ReadTyped<double>(data, readableElements, maxValues);
            break;
        default:
            break;
    }
    return snapshot;
}

bool MindSporeLiteRunner::FillTensor(
    OH_AI_TensorHandle tensor, const std::vector<double>& values, std::string& error)
{
    void* data = OH_AI_TensorGetMutableData(tensor);
    const int64_t elementCount = OH_AI_TensorGetElementNum(tensor);
    if (data == nullptr || elementCount <= 0) {
        error = "input tensor has no writable storage";
        return false;
    }

    switch (OH_AI_TensorGetDataType(tensor)) {
        case OH_AI_DATATYPE_NUMBERTYPE_BOOL:
        case OH_AI_DATATYPE_NUMBERTYPE_UINT8:
            FillTyped<uint8_t>(data, elementCount, values);
            return true;
        case OH_AI_DATATYPE_NUMBERTYPE_INT8:
            FillTyped<int8_t>(data, elementCount, values);
            return true;
        case OH_AI_DATATYPE_NUMBERTYPE_INT16:
            FillTyped<int16_t>(data, elementCount, values);
            return true;
        case OH_AI_DATATYPE_NUMBERTYPE_INT32:
            FillTyped<int32_t>(data, elementCount, values);
            return true;
        case OH_AI_DATATYPE_NUMBERTYPE_INT64:
            FillTyped<int64_t>(data, elementCount, values);
            return true;
        case OH_AI_DATATYPE_NUMBERTYPE_FLOAT32:
            FillTyped<float>(data, elementCount, values);
            return true;
        case OH_AI_DATATYPE_NUMBERTYPE_FLOAT64:
            FillTyped<double>(data, elementCount, values);
            return true;
        default:
            error = "unsupported input tensor data type=" +
                std::to_string(static_cast<int>(OH_AI_TensorGetDataType(tensor)));
            return false;
    }
}

bool MindSporeLiteRunner::FillTensorFromRgba(OH_AI_TensorHandle tensor, const uint8_t* rgba,
    size_t dataSize, int32_t width, int32_t height, int32_t rowStride, std::string& error)
{
    constexpr int32_t kMaxImageDimension = 8192;
    if (rgba == nullptr || width <= 0 || height <= 0 || rowStride <= 0 ||
        width > kMaxImageDimension || height > kMaxImageDimension) {
        error = "invalid RGBA image dimensions";
        return false;
    }
    const size_t minimumRowStride = static_cast<size_t>(width) * 4U;
    const size_t requiredDataSize = static_cast<size_t>(rowStride) * static_cast<size_t>(height);
    if (static_cast<size_t>(rowStride) < minimumRowStride || dataSize < requiredDataSize) {
        error = "invalid RGBA image buffer";
        return false;
    }
    if (OH_AI_TensorGetDataType(tensor) != OH_AI_DATATYPE_NUMBERTYPE_FLOAT32) {
        error = "image preprocessing requires a float32 input tensor";
        return false;
    }

    size_t dimensionCount = 0;
    const int64_t* shape = OH_AI_TensorGetShape(tensor, &dimensionCount);
    constexpr int32_t kDetectorSize = 352;
    const bool isDetectorNchw = shape != nullptr && dimensionCount == 4 && shape[0] == 1 &&
        shape[1] == 3 && shape[2] == kDetectorSize && shape[3] == kDetectorSize;
    auto* output = static_cast<float*>(OH_AI_TensorGetMutableData(tensor));
    if (output == nullptr) {
        error = "input tensor has no writable storage";
        return false;
    }
    if (isDetectorNchw) {
        // FastestDet uses OpenCV-style BGR, direct stretch to 352x352 and [0,1]
        // scaling. Keep this in Native code so a full image never crosses NAPI
        // as hundreds of thousands of JavaScript numbers.
        constexpr int32_t channelMap[3] = {2, 1, 0};
        for (int32_t y = 0; y < kDetectorSize; ++y) {
            const float sourceY = (static_cast<float>(y) + 0.5F) * static_cast<float>(height) /
                static_cast<float>(kDetectorSize) - 0.5F;
            const int32_t y0 = std::max(0, std::min(static_cast<int32_t>(std::floor(sourceY)), height - 1));
            const int32_t y1 = std::min(y0 + 1, height - 1);
            const float yWeight = std::max(0.0F, std::min(sourceY - static_cast<float>(y0), 1.0F));
            for (int32_t x = 0; x < kDetectorSize; ++x) {
                const float sourceX = (static_cast<float>(x) + 0.5F) * static_cast<float>(width) /
                    static_cast<float>(kDetectorSize) - 0.5F;
                const int32_t x0 = std::max(0, std::min(static_cast<int32_t>(std::floor(sourceX)), width - 1));
                const int32_t x1 = std::min(x0 + 1, width - 1);
                const float xWeight = std::max(0.0F, std::min(sourceX - static_cast<float>(x0), 1.0F));
                const uint8_t* topLeft = rgba + static_cast<size_t>(y0) * rowStride + x0 * 4;
                const uint8_t* topRight = rgba + static_cast<size_t>(y0) * rowStride + x1 * 4;
                const uint8_t* bottomLeft = rgba + static_cast<size_t>(y1) * rowStride + x0 * 4;
                const uint8_t* bottomRight = rgba + static_cast<size_t>(y1) * rowStride + x1 * 4;
                const size_t pixelIndex = static_cast<size_t>(y) * kDetectorSize + x;
                for (int32_t channel = 0; channel < 3; ++channel) {
                    const int32_t sourceChannel = channelMap[channel];
                    const float top = static_cast<float>(topLeft[sourceChannel]) * (1.0F - xWeight) +
                        static_cast<float>(topRight[sourceChannel]) * xWeight;
                    const float bottom = static_cast<float>(bottomLeft[sourceChannel]) * (1.0F - xWeight) +
                        static_cast<float>(bottomRight[sourceChannel]) * xWeight;
                    output[static_cast<size_t>(channel) * kDetectorSize * kDetectorSize + pixelIndex] =
                        (top * (1.0F - yWeight) + bottom * yWeight) / 255.0F;
                }
            }
        }
        return true;
    }

    constexpr int32_t kOutputSize = 224;
    constexpr int32_t kResizeSize = 256;
    const bool isNhwc = shape != nullptr && dimensionCount == 4 && shape[0] == 1 &&
        shape[1] == kOutputSize && shape[2] == kOutputSize && shape[3] == 3;
    const bool isNchw = shape != nullptr && dimensionCount == 4 && shape[0] == 1 &&
        shape[1] == 3 && shape[2] == kOutputSize && shape[3] == kOutputSize;
    if (!isNhwc && !isNchw) {
        error = "image preprocessing expects NHWC [1,224,224,3] or NCHW [1,3,224,224]";
        return false;
    }

    constexpr float means[3] = {0.485F, 0.456F, 0.406F};
    constexpr float standardDeviations[3] = {0.229F, 0.224F, 0.225F};
    constexpr float cropOffset = static_cast<float>((kResizeSize - kOutputSize) / 2);
    for (int32_t y = 0; y < kOutputSize; ++y) {
        const float resizedY = static_cast<float>(y) + cropOffset;
        const float sourceY = (resizedY + 0.5F) * static_cast<float>(height) /
            static_cast<float>(kResizeSize) - 0.5F;
        const int32_t y0 = std::max(0, std::min(static_cast<int32_t>(std::floor(sourceY)), height - 1));
        const int32_t y1 = std::min(y0 + 1, height - 1);
        const float yWeight = std::max(0.0F, std::min(sourceY - static_cast<float>(y0), 1.0F));
        for (int32_t x = 0; x < kOutputSize; ++x) {
            const float resizedX = static_cast<float>(x) + cropOffset;
            const float sourceX = (resizedX + 0.5F) * static_cast<float>(width) /
                static_cast<float>(kResizeSize) - 0.5F;
            const int32_t x0 = std::max(0, std::min(static_cast<int32_t>(std::floor(sourceX)), width - 1));
            const int32_t x1 = std::min(x0 + 1, width - 1);
            const float xWeight = std::max(0.0F, std::min(sourceX - static_cast<float>(x0), 1.0F));
            const uint8_t* topLeft = rgba + static_cast<size_t>(y0) * rowStride + x0 * 4;
            const uint8_t* topRight = rgba + static_cast<size_t>(y0) * rowStride + x1 * 4;
            const uint8_t* bottomLeft = rgba + static_cast<size_t>(y1) * rowStride + x0 * 4;
            const uint8_t* bottomRight = rgba + static_cast<size_t>(y1) * rowStride + x1 * 4;
            for (int32_t channel = 0; channel < 3; ++channel) {
                const float top = static_cast<float>(topLeft[channel]) * (1.0F - xWeight) +
                    static_cast<float>(topRight[channel]) * xWeight;
                const float bottom = static_cast<float>(bottomLeft[channel]) * (1.0F - xWeight) +
                    static_cast<float>(bottomRight[channel]) * xWeight;
                const float normalized = (top * (1.0F - yWeight) + bottom * yWeight) / 255.0F;
                const size_t pixelIndex = static_cast<size_t>(y) * kOutputSize + x;
                const size_t outputIndex = isNhwc ? pixelIndex * 3U + static_cast<size_t>(channel) :
                    static_cast<size_t>(channel) * kOutputSize * kOutputSize + pixelIndex;
                output[outputIndex] = (normalized - means[channel]) / standardDeviations[channel];
            }
        }
    }
    return true;
}
