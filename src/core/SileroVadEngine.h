#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct SherpaOnnxVoiceActivityDetector;

namespace native_ai {

struct VadMetrics {
    bool initialized = false;
    bool speechDetected = false;
    std::uint64_t inferenceCalls = 0;
    std::uint64_t speechStarts = 0;
    std::uint64_t speechEnds = 0;
    std::uint64_t processedSamples = 0;
    double initializationMs = 0.0;
    double lastInferenceMs = 0.0;
    double averageInferenceMs = 0.0;
    double maxInferenceMs = 0.0;
};

// Streaming Silero VAD adapter shared by platform shells. Audio is accumulated
// into the model's 512-sample windows before entering sherpa-onnx.
class SileroVadEngine final {
public:
    SileroVadEngine() = default;
    ~SileroVadEngine();

    SileroVadEngine(const SileroVadEngine&) = delete;
    SileroVadEngine& operator=(const SileroVadEngine&) = delete;

    bool Initialize(const std::string& modelPath);
    void Reset();
    void AcceptPcm16(const std::int16_t* samples, std::size_t sampleCount,
                     int sampleRate, int channelCount);

    VadMetrics GetMetrics() const;
    const std::string& GetLastError() const { return lastError_; }

private:
    void RunWindow();

    const SherpaOnnxVoiceActivityDetector* detector_ = nullptr;
    std::vector<float> pending_;
    std::string lastError_;
    std::atomic<bool> initialized_{false};
    std::atomic<bool> speechDetected_{false};
    std::atomic<std::uint64_t> inferenceCalls_{0};
    std::atomic<std::uint64_t> speechStarts_{0};
    std::atomic<std::uint64_t> speechEnds_{0};
    std::atomic<std::uint64_t> processedSamples_{0};
    std::atomic<std::uint64_t> totalInferenceMicros_{0};
    std::atomic<std::uint64_t> initializationMicros_{0};
    std::atomic<std::uint64_t> lastInferenceMicros_{0};
    std::atomic<std::uint64_t> maxInferenceMicros_{0};
};

}  // namespace native_ai
