#include "SileroVadEngine.h"

#include <algorithm>
#include <chrono>
#include <cstring>

#include "Logger.h"
#include "sherpa-onnx/c-api.h"

namespace native_ai {
namespace {
constexpr std::size_t kWindowSamples = 512;
}

SileroVadEngine::~SileroVadEngine() {
    if (detector_ != nullptr) {
        SherpaOnnxDestroyVoiceActivityDetector(detector_);
    }
}

bool SileroVadEngine::Initialize(const std::string& modelPath) {
    if (detector_ != nullptr) {
        SherpaOnnxDestroyVoiceActivityDetector(detector_);
        detector_ = nullptr;
    }

    SherpaOnnxVadModelConfig config{};
    config.silero_vad.model = modelPath.c_str();
    config.silero_vad.threshold = 0.30F;
    config.silero_vad.min_silence_duration = 0.50F;
    config.silero_vad.min_speech_duration = 0.20F;
    config.silero_vad.window_size = static_cast<int32_t>(kWindowSamples);
    config.silero_vad.max_speech_duration = 30.0F;
    config.sample_rate = 16000;
    config.num_threads = 1;
    config.provider = "cpu";

    const auto started = std::chrono::steady_clock::now();
    detector_ = SherpaOnnxCreateVoiceActivityDetector(&config, 30.0F);
    initializationMicros_.store(static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - started).count()));
    if (detector_ == nullptr) {
        lastError_ = "SherpaOnnxCreateVoiceActivityDetector failed";
        initialized_.store(false);
        return false;
    }
    lastError_.clear();
    initialized_.store(true);
    Reset();
    LOGI("Silero VAD initialized: model=%s coldStart=%.3fms",
         modelPath.c_str(), initializationMicros_.load() / 1000.0);
    return true;
}

void SileroVadEngine::Reset() {
    pending_.clear();
    speechDetected_.store(false);
    inferenceCalls_.store(0);
    speechStarts_.store(0);
    speechEnds_.store(0);
    processedSamples_.store(0);
    totalInferenceMicros_.store(0);
    lastInferenceMicros_.store(0);
    maxInferenceMicros_.store(0);
    if (detector_ != nullptr) {
        SherpaOnnxVoiceActivityDetectorReset(detector_);
    }
}

void SileroVadEngine::AcceptPcm16(const std::int16_t* samples,
                                  std::size_t sampleCount,
                                  int sampleRate,
                                  int channelCount) {
    if (detector_ == nullptr || samples == nullptr || sampleCount == 0 ||
        sampleRate != 16000 || channelCount != 1) {
        return;
    }
    pending_.reserve(pending_.size() + sampleCount);
    for (std::size_t index = 0; index < sampleCount; ++index) {
        pending_.push_back(static_cast<float>(samples[index]) / 32768.0F);
    }
    while (pending_.size() >= kWindowSamples) {
        RunWindow();
        pending_.erase(pending_.begin(),
                       pending_.begin() + static_cast<std::ptrdiff_t>(kWindowSamples));
    }
}

void SileroVadEngine::RunWindow() {
    const auto started = std::chrono::steady_clock::now();
    SherpaOnnxVoiceActivityDetectorAcceptWaveform(
        detector_, pending_.data(), static_cast<int32_t>(kWindowSamples));
    const bool detected =
        SherpaOnnxVoiceActivityDetectorDetected(detector_) != 0;
    const bool wasDetected = speechDetected_.exchange(detected);
    if (detected && !wasDetected) {
        speechStarts_.fetch_add(1);
        LOGI("Silero VAD speech started");
    }
    while (SherpaOnnxVoiceActivityDetectorEmpty(detector_) == 0) {
        const auto* segment = SherpaOnnxVoiceActivityDetectorFront(detector_);
        if (segment != nullptr) {
            SherpaOnnxDestroySpeechSegment(segment);
        }
        SherpaOnnxVoiceActivityDetectorPop(detector_);
        speechEnds_.fetch_add(1);
        speechDetected_.store(false);
        LOGI("Silero VAD speech ended");
    }

    const auto elapsed = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - started).count());
    inferenceCalls_.fetch_add(1);
    processedSamples_.fetch_add(kWindowSamples);
    totalInferenceMicros_.fetch_add(elapsed);
    lastInferenceMicros_.store(elapsed);
    auto previousMax = maxInferenceMicros_.load();
    while (elapsed > previousMax &&
           !maxInferenceMicros_.compare_exchange_weak(previousMax, elapsed)) {
    }
}

VadMetrics SileroVadEngine::GetMetrics() const {
    VadMetrics metrics;
    metrics.initialized = initialized_.load();
    metrics.speechDetected = speechDetected_.load();
    metrics.inferenceCalls = inferenceCalls_.load();
    metrics.speechStarts = speechStarts_.load();
    metrics.speechEnds = speechEnds_.load();
    metrics.processedSamples = processedSamples_.load();
    metrics.initializationMs = initializationMicros_.load() / 1000.0;
    metrics.lastInferenceMs = lastInferenceMicros_.load() / 1000.0;
    metrics.maxInferenceMs = maxInferenceMicros_.load() / 1000.0;
    const auto calls = metrics.inferenceCalls;
    metrics.averageInferenceMs = calls == 0 ? 0.0 :
        totalInferenceMicros_.load() / 1000.0 / static_cast<double>(calls);
    return metrics;
}

}  // namespace native_ai
