#include "VadParityRunner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

#include "MindSporeLiteRunner.h"
#include "onnxruntime/onnxruntime_c_api.h"

namespace {
constexpr size_t kFrameSamples = 512;
constexpr size_t kStateValues = 2 * 1 * 64;
constexpr double kSpeechThreshold = 0.5;
constexpr double kProbabilityTolerance = 1.0e-3;
constexpr double kStateTolerance = 2.0e-3;

class OrtVadSession {
public:
    ~OrtVadSession()
    {
        if (api_ == nullptr) return;
        if (session_ != nullptr) api_->ReleaseSession(session_);
        if (options_ != nullptr) api_->ReleaseSessionOptions(options_);
        if (memoryInfo_ != nullptr) api_->ReleaseMemoryInfo(memoryInfo_);
        if (env_ != nullptr) api_->ReleaseEnv(env_);
    }

    bool Init(const std::string& modelPath, double& elapsedMs, std::string& error)
    {
        api_ = OrtGetApiBase()->GetApi(ORT_API_VERSION);
        if (api_ == nullptr) {
            error = "OrtGetApi failed";
            return false;
        }
        const auto start = std::chrono::steady_clock::now();
        if (!Check(api_->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "vad-parity", &env_), "CreateEnv", error) ||
            !Check(api_->CreateSessionOptions(&options_), "CreateSessionOptions", error) ||
            !Check(api_->SetIntraOpNumThreads(options_, 1), "SetIntraOpNumThreads", error) ||
            !Check(api_->SetSessionGraphOptimizationLevel(options_, ORT_ENABLE_ALL),
                "SetSessionGraphOptimizationLevel", error) ||
            !Check(api_->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &memoryInfo_),
                "CreateCpuMemoryInfo", error) ||
            !Check(api_->CreateSession(env_, modelPath.c_str(), options_, &session_), "CreateSession", error)) {
            return false;
        }
        elapsedMs = MillisecondsSince(start);
        return true;
    }

    bool Run(std::vector<float>& frame, std::vector<float>& hidden, std::vector<float>& cell,
        float& probability, double& elapsedMs, std::string& error)
    {
        const int64_t frameShape[] = {1, static_cast<int64_t>(kFrameSamples)};
        const int64_t stateShape[] = {2, 1, 64};
        OrtValue* inputs[3] = {nullptr, nullptr, nullptr};
        OrtValue* outputs[3] = {nullptr, nullptr, nullptr};
        const char* inputNames[] = {"x", "h", "c"};
        const char* outputNames[] = {"prob", "new_h", "new_c"};
        const bool inputsCreated =
            Check(api_->CreateTensorWithDataAsOrtValue(memoryInfo_, frame.data(),
                frame.size() * sizeof(float), frameShape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                &inputs[0]), "CreateTensor(x)", error) &&
            Check(api_->CreateTensorWithDataAsOrtValue(memoryInfo_, hidden.data(),
                hidden.size() * sizeof(float), stateShape, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                &inputs[1]), "CreateTensor(h)", error) &&
            Check(api_->CreateTensorWithDataAsOrtValue(memoryInfo_, cell.data(),
                cell.size() * sizeof(float), stateShape, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                &inputs[2]), "CreateTensor(c)", error);
        if (!inputsCreated) {
            ReleaseValues(inputs, 3);
            return false;
        }

        const auto start = std::chrono::steady_clock::now();
        const bool ran = Check(api_->Run(session_, nullptr, inputNames,
            const_cast<const OrtValue* const*>(inputs), 3, outputNames, 3, outputs), "Run", error);
        elapsedMs = MillisecondsSince(start);
        if (!ran) {
            ReleaseValues(inputs, 3);
            ReleaseValues(outputs, 3);
            return false;
        }

        float* probabilityData = nullptr;
        float* hiddenData = nullptr;
        float* cellData = nullptr;
        const bool outputsRead =
            Check(api_->GetTensorMutableData(outputs[0], reinterpret_cast<void**>(&probabilityData)),
                "GetTensorMutableData(prob)", error) &&
            Check(api_->GetTensorMutableData(outputs[1], reinterpret_cast<void**>(&hiddenData)),
                "GetTensorMutableData(new_h)", error) &&
            Check(api_->GetTensorMutableData(outputs[2], reinterpret_cast<void**>(&cellData)),
                "GetTensorMutableData(new_c)", error);
        if (outputsRead) {
            probability = probabilityData[0];
            hidden.assign(hiddenData, hiddenData + kStateValues);
            cell.assign(cellData, cellData + kStateValues);
        }
        ReleaseValues(inputs, 3);
        ReleaseValues(outputs, 3);
        return outputsRead;
    }

private:
    bool Check(OrtStatus* status, const char* stage, std::string& error) const
    {
        if (status == nullptr) return true;
        error = std::string(stage) + " failed: " + api_->GetErrorMessage(status);
        api_->ReleaseStatus(status);
        return false;
    }

    void ReleaseValues(OrtValue** values, size_t count) const
    {
        for (size_t index = 0; index < count; ++index) {
            if (values[index] != nullptr) api_->ReleaseValue(values[index]);
        }
    }

    static double MillisecondsSince(const std::chrono::steady_clock::time_point& start)
    {
        return std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
    }

    const OrtApi* api_ = nullptr;
    OrtEnv* env_ = nullptr;
    OrtSessionOptions* options_ = nullptr;
    OrtMemoryInfo* memoryInfo_ = nullptr;
    OrtSession* session_ = nullptr;
};

std::vector<double> MakeFrame(int frameIndex)
{
    std::vector<double> frame(kFrameSamples, 0.0);
    if (frameIndex < 8 || frameIndex >= 34) return frame;
    constexpr double kPi = 3.14159265358979323846;
    for (size_t index = 0; index < frame.size(); ++index) {
        const double time = static_cast<double>(frameIndex * kFrameSamples + index) / 16000.0;
        if (frameIndex < 20) {
            frame[index] = 0.18 * std::sin(2.0 * kPi * 220.0 * time);
        } else {
            const double envelope = 0.55 + 0.45 * std::sin(2.0 * kPi * 3.0 * time);
            frame[index] = envelope * (0.12 * std::sin(2.0 * kPi * 180.0 * time) +
                0.06 * std::sin(2.0 * kPi * 360.0 * time));
        }
    }
    return frame;
}

std::vector<double> MakePcmFrame(const int16_t* pcm, size_t sampleCount, int frameIndex)
{
    std::vector<double> frame(kFrameSamples, 0.0);
    const size_t offset = static_cast<size_t>(frameIndex) * kFrameSamples;
    const size_t available = offset < sampleCount ?
        std::min(kFrameSamples, sampleCount - offset) : 0;
    for (size_t index = 0; index < available; ++index) {
        frame[index] = static_cast<double>(pcm[offset + index]) / 32768.0;
    }
    return frame;
}

const MindSporeTensorSnapshot* FindOutput(const MindSporeRunResult& result,
    const std::string& name, size_t fallbackIndex)
{
    for (const auto& tensor : result.tensors) {
        if (tensor.name.find(name) != std::string::npos) return &tensor;
    }
    return fallbackIndex < result.tensors.size() ? &result.tensors[fallbackIndex] : nullptr;
}

double MaxDifference(const std::vector<float>& left, const std::vector<double>& right)
{
    if (left.size() != right.size()) return 1.0e9;
    double difference = 0.0;
    for (size_t index = 0; index < left.size(); ++index) {
        difference = std::max(difference, std::abs(static_cast<double>(left[index]) - right[index]));
    }
    return difference;
}

double ReadRssMb()
{
    FILE* file = fopen("/proc/self/status", "r");
    if (file == nullptr) return 0.0;
    char line[256] = {};
    long rssKb = 0;
    while (fgets(line, sizeof(line), file) != nullptr) {
        if (sscanf(line, "VmRSS: %ld kB", &rssKb) == 1) break;
    }
    fclose(file);
    return static_cast<double>(rssKb) / 1024.0;
}

double AverageWindow(const std::vector<double>& values, size_t begin, size_t end)
{
    if (begin >= end || end > values.size()) return 0.0;
    return std::accumulate(values.begin() + static_cast<std::ptrdiff_t>(begin),
        values.begin() + static_cast<std::ptrdiff_t>(end), 0.0) /
        static_cast<double>(end - begin);
}

double Percentile(std::vector<double> values, double ratio)
{
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const size_t index = static_cast<size_t>(
        std::ceil(ratio * static_cast<double>(values.size()))) - 1;
    return values[std::min(index, values.size() - 1)];
}
}

VadParityResult VadParityRunner::Run(const std::string& onnxPath, const std::string& mindSporePath,
    int frameCount, const int16_t* pcm, size_t sampleCount, bool attemptNnrt)
{
    VadParityResult report;
    if (pcm != nullptr && sampleCount > 0) {
        constexpr size_t kMaxPcmSamples = 16000 * 15;
        report.sampleCount = std::min(sampleCount, kMaxPcmSamples);
        report.audioDurationMs = static_cast<double>(report.sampleCount) * 1000.0 / 16000.0;
        report.frameCount = static_cast<int>((report.sampleCount + kFrameSamples - 1) / kFrameSamples);
    } else {
        report.frameCount = std::max(1, std::min(frameCount, 200));
    }
    OrtVadSession ort;
    if (!ort.Init(onnxPath, report.ortBuildMs, report.error)) return report;

    MindSporeLiteRunner mindSpore;
    MindSporeRunResult init = mindSpore.Init(mindSporePath, 1, false, "cpu");
    report.mindSporeBuildMs = init.elapsedMs;
    if (!init.success) {
        report.error = "MindSpore VAD build failed: " + init.error;
        return report;
    }

    std::vector<float> ortHidden(kStateValues, 0.0F);
    std::vector<float> ortCell(kStateValues, 0.0F);
    std::vector<double> msHidden(kStateValues, 0.0);
    std::vector<double> msCell(kStateValues, 0.0);
    double probabilityDifferenceTotal = 0.0;
    double ortTimeTotal = 0.0;
    double mindSporeTimeTotal = 0.0;

    for (int frameIndex = 0; frameIndex < report.frameCount; ++frameIndex) {
        std::vector<double> frame = pcm != nullptr && report.sampleCount > 0 ?
            MakePcmFrame(pcm, report.sampleCount, frameIndex) : MakeFrame(frameIndex);
        std::vector<float> ortFrame(frame.begin(), frame.end());
        float ortProbability = 0.0F;
        double ortElapsedMs = 0.0;
        if (!ort.Run(ortFrame, ortHidden, ortCell, ortProbability, ortElapsedMs, report.error)) return report;

        MindSporeRunResult ms = mindSpore.PredictInputs({frame, msHidden, msCell}, kStateValues);
        if (!ms.success) {
            report.error = "MindSpore VAD predict failed: " + ms.error;
            return report;
        }
        const MindSporeTensorSnapshot* msProbability = FindOutput(ms, "prob", 0);
        const MindSporeTensorSnapshot* msNewHidden = FindOutput(ms, "new_h", 1);
        const MindSporeTensorSnapshot* msNewCell = FindOutput(ms, "new_c", 2);
        if (msProbability == nullptr || msProbability->values.empty() || msNewHidden == nullptr ||
            msNewCell == nullptr || msNewHidden->values.size() != kStateValues ||
            msNewCell->values.size() != kStateValues) {
            report.error = "unexpected MindSpore VAD output tensors";
            return report;
        }

        const double msProbabilityValue = msProbability->values[0];
        const double probabilityDifference = std::abs(static_cast<double>(ortProbability) - msProbabilityValue);
        report.maxProbabilityDifference = std::max(report.maxProbabilityDifference, probabilityDifference);
        probabilityDifferenceTotal += probabilityDifference;
        report.maxStateDifference = std::max(report.maxStateDifference,
            std::max(MaxDifference(ortHidden, msNewHidden->values), MaxDifference(ortCell, msNewCell->values)));
        if ((ortProbability >= kSpeechThreshold) == (msProbabilityValue >= kSpeechThreshold)) {
            report.decisionMatches++;
        }
        if (ortProbability >= kSpeechThreshold) report.ortSpeechFrames++;
        if (msProbabilityValue >= kSpeechThreshold) report.mindSporeSpeechFrames++;
        report.ortProbabilities.push_back(ortProbability);
        report.mindSporeProbabilities.push_back(msProbabilityValue);
        msHidden = msNewHidden->values;
        msCell = msNewCell->values;
        ortTimeTotal += ortElapsedMs;
        mindSporeTimeTotal += ms.elapsedMs;
    }

    report.ortAverageMs = ortTimeTotal / report.frameCount;
    report.mindSporeAverageMs = mindSporeTimeTotal / report.frameCount;
    report.meanProbabilityDifference = probabilityDifferenceTotal / report.frameCount;
    report.success = report.maxProbabilityDifference <= kProbabilityTolerance &&
        report.maxStateDifference <= kStateTolerance && report.decisionMatches == report.frameCount;
    if (!report.success) report.error = "ORT/MindSpore VAD parity gate failed";

    // NNRT compatibility is reported separately: an unsupported LSTM or
    // dynamic shape must not invalidate the already verified CPU conversion.
    if (!attemptNnrt) return report;
    report.nnrtAttempted = true;
    MindSporeLiteRunner nnrt;
    MindSporeRunResult nnrtInit = nnrt.Init(mindSporePath, 1, false, "nnrt");
    report.nnrtBuildMs = nnrtInit.elapsedMs;
    report.nnrtDeviceName = nnrtInit.deviceName;
    if (!nnrtInit.success) {
        report.nnrtError = "NNRT VAD build failed: " + nnrtInit.error;
        report.fallbackAttempted = true;
        MindSporeLiteRunner automatic;
        MindSporeRunResult automaticInit = automatic.Init(mindSporePath, 1, false, "auto");
        report.fallbackBuildMs = automaticInit.elapsedMs;
        report.fallbackBackend = automaticInit.backend;
        report.fallbackOccurred = automaticInit.fallbackOccurred;
        report.fallbackReason = automaticInit.fallbackReason;
        if (!automaticInit.success) {
            report.fallbackReason += "; automatic CPU fallback failed: " + automaticInit.error;
            return report;
        }

        std::vector<double> fallbackHidden(kStateValues, 0.0);
        std::vector<double> fallbackCell(kStateValues, 0.0);
        double fallbackTimeTotal = 0.0;
        for (int frameIndex = 0; frameIndex < report.frameCount; ++frameIndex) {
            const std::vector<double> frame = pcm != nullptr && report.sampleCount > 0 ?
                MakePcmFrame(pcm, report.sampleCount, frameIndex) : MakeFrame(frameIndex);
            MindSporeRunResult run = automatic.PredictInputs(
                {frame, fallbackHidden, fallbackCell}, kStateValues);
            if (!run.success) {
                report.fallbackReason += "; automatic fallback predict failed: " + run.error;
                return report;
            }
            const MindSporeTensorSnapshot* probability = FindOutput(run, "prob", 0);
            const MindSporeTensorSnapshot* newHidden = FindOutput(run, "new_h", 1);
            const MindSporeTensorSnapshot* newCell = FindOutput(run, "new_c", 2);
            if (probability == nullptr || probability->values.empty() || newHidden == nullptr ||
                newCell == nullptr || newHidden->values.size() != kStateValues ||
                newCell->values.size() != kStateValues) {
                report.fallbackReason += "; unexpected automatic fallback VAD output tensors";
                return report;
            }
            const double probabilityValue = probability->values[0];
            report.fallbackMaxProbabilityDifference = std::max(
                report.fallbackMaxProbabilityDifference,
                std::abs(report.ortProbabilities[static_cast<size_t>(frameIndex)] - probabilityValue));
            if ((report.ortProbabilities[static_cast<size_t>(frameIndex)] >= kSpeechThreshold) ==
                (probabilityValue >= kSpeechThreshold)) {
                report.fallbackDecisionMatches++;
            }
            fallbackHidden = newHidden->values;
            fallbackCell = newCell->values;
            fallbackTimeTotal += run.elapsedMs;
        }
        report.fallbackAverageMs = fallbackTimeTotal / report.frameCount;
        report.fallbackMaxStateDifference = std::max(
            MaxDifference(ortHidden, fallbackHidden), MaxDifference(ortCell, fallbackCell));
        report.fallbackSuccess = report.fallbackOccurred && report.fallbackBackend == "cpu" &&
            report.fallbackDecisionMatches == report.frameCount &&
            report.fallbackMaxProbabilityDifference <= kProbabilityTolerance &&
            report.fallbackMaxStateDifference <= kStateTolerance;
        return report;
    }

    std::vector<double> nnrtHidden(kStateValues, 0.0);
    std::vector<double> nnrtCell(kStateValues, 0.0);
    double nnrtTimeTotal = 0.0;
    for (int frameIndex = 0; frameIndex < report.frameCount; ++frameIndex) {
        const std::vector<double> frame = pcm != nullptr && report.sampleCount > 0 ?
            MakePcmFrame(pcm, report.sampleCount, frameIndex) : MakeFrame(frameIndex);
        MindSporeRunResult run = nnrt.PredictInputs({frame, nnrtHidden, nnrtCell}, kStateValues);
        if (!run.success) {
            report.nnrtError = "NNRT VAD predict failed: " + run.error;
            return report;
        }
        const MindSporeTensorSnapshot* probability = FindOutput(run, "prob", 0);
        const MindSporeTensorSnapshot* newHidden = FindOutput(run, "new_h", 1);
        const MindSporeTensorSnapshot* newCell = FindOutput(run, "new_c", 2);
        if (probability == nullptr || probability->values.empty() || newHidden == nullptr ||
            newCell == nullptr || newHidden->values.size() != kStateValues ||
            newCell->values.size() != kStateValues) {
            report.nnrtError = "unexpected NNRT VAD output tensors";
            return report;
        }
        const double probabilityValue = probability->values[0];
        report.nnrtMaxProbabilityDifference = std::max(report.nnrtMaxProbabilityDifference,
            std::abs(report.ortProbabilities[static_cast<size_t>(frameIndex)] - probabilityValue));
        if ((report.ortProbabilities[static_cast<size_t>(frameIndex)] >= kSpeechThreshold) ==
            (probabilityValue >= kSpeechThreshold)) {
            report.nnrtDecisionMatches++;
        }
        nnrtHidden = newHidden->values;
        nnrtCell = newCell->values;
        nnrtTimeTotal += run.elapsedMs;
    }
    report.nnrtAverageMs = nnrtTimeTotal / report.frameCount;
    report.nnrtMaxStateDifference = std::max(
        MaxDifference(ortHidden, nnrtHidden), MaxDifference(ortCell, nnrtCell));
    report.nnrtSuccess = report.nnrtDecisionMatches == report.frameCount &&
        report.nnrtMaxProbabilityDifference <= kProbabilityTolerance &&
        report.nnrtMaxStateDifference <= kStateTolerance;
    if (!report.nnrtSuccess) report.nnrtError = "ORT/NNRT VAD parity gate failed";
    return report;
}

VadStabilityResult VadParityRunner::RunStability(const std::string& mindSporePath, int durationMs)
{
    VadStabilityResult report;
    report.requestedDurationMs = std::max(5000, std::min(durationMs, 120000));
    report.rssBeforeMb = ReadRssMb();
    report.rssPeakMb = report.rssBeforeMb;

    MindSporeLiteRunner runner;
    report.initCalls = 1;
    const auto initStart = std::chrono::steady_clock::now();
    const MindSporeRunResult init = runner.Init(mindSporePath, 1, false, "auto");
    report.initElapsedMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - initStart).count();
    report.backend = init.backend;
    report.fallbackOccurred = init.fallbackOccurred;
    report.fallbackReason = init.fallbackReason;
    report.buildAttempts = init.fallbackOccurred ? 2 : 1;
    if (!init.success) {
        report.error = "VAD stability init failed: " + init.error;
        return report;
    }
    report.rssLoadedMb = ReadRssMb();
    report.rssPeakMb = std::max(report.rssPeakMb, report.rssLoadedMb);

    constexpr int kCycleFrames = 40;
    constexpr double kRepeatTolerance = 1.0e-6;
    std::vector<double> baseline(kCycleFrames, 0.0);
    std::vector<double> hidden(kStateValues, 0.0);
    std::vector<double> cell(kStateValues, 0.0);
    std::vector<double> latencies;
    latencies.reserve(static_cast<size_t>(report.requestedDurationMs) * 8);
    const auto runStart = std::chrono::steady_clock::now();

    while (std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - runStart).count() < report.requestedDurationMs) {
        const int frameIndex = report.iterations % kCycleFrames;
        if (frameIndex == 0) {
            std::fill(hidden.begin(), hidden.end(), 0.0);
            std::fill(cell.begin(), cell.end(), 0.0);
        }
        const std::vector<double> frame = MakeFrame(frameIndex);
        MindSporeRunResult run = runner.PredictInputs({frame, hidden, cell}, kStateValues);
        if (!run.success) {
            report.error = "VAD stability predict failed: " + run.error;
            break;
        }
        const MindSporeTensorSnapshot* probability = FindOutput(run, "prob", 0);
        const MindSporeTensorSnapshot* newHidden = FindOutput(run, "new_h", 1);
        const MindSporeTensorSnapshot* newCell = FindOutput(run, "new_c", 2);
        if (probability == nullptr || probability->values.empty() || newHidden == nullptr ||
            newCell == nullptr || newHidden->values.size() != kStateValues ||
            newCell->values.size() != kStateValues) {
            report.error = "unexpected VAD stability output tensors";
            break;
        }
        const double value = probability->values[0];
        if (report.completedCycles == 0) {
            baseline[static_cast<size_t>(frameIndex)] = value;
        } else {
            const double difference = std::abs(value - baseline[static_cast<size_t>(frameIndex)]);
            report.maxRepeatDifference = std::max(report.maxRepeatDifference, difference);
            report.outputChecks++;
            if (difference > kRepeatTolerance) report.outputMismatches++;
        }
        hidden = newHidden->values;
        cell = newCell->values;
        latencies.push_back(run.elapsedMs);
        report.iterations++;
        if (frameIndex == kCycleFrames - 1) report.completedCycles++;
        if (report.iterations % 512 == 0) {
            report.rssPeakMb = std::max(report.rssPeakMb, ReadRssMb());
        }
    }

    report.actualDurationMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - runStart).count();
    report.rssPeakMb = std::max(report.rssPeakMb, ReadRssMb());
    if (!latencies.empty()) {
        report.averageMs = AverageWindow(latencies, 0, latencies.size());
        report.p95Ms = Percentile(latencies, 0.95);
        report.p99Ms = Percentile(latencies, 0.99);
        const size_t window = std::min<size_t>(500, latencies.size());
        report.firstWindowAverageMs = AverageWindow(latencies, 0, window);
        report.lastWindowAverageMs = AverageWindow(latencies, latencies.size() - window, latencies.size());
        if (report.firstWindowAverageMs > 0.0) {
            report.driftPercent =
                (report.lastWindowAverageMs / report.firstWindowAverageMs - 1.0) * 100.0;
        }
    }
    runner.Release();
    report.rssAfterReleaseMb = ReadRssMb();
    report.success = report.error.empty() && report.completedCycles > 0 &&
        report.outputChecks > 0 && report.outputMismatches == 0;
    return report;
}
