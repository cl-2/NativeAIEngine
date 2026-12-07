#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>

struct SherpaOnnxOnlineRecognizer;
struct SherpaOnnxOnlineStream;

namespace native_ai {

struct AsrMetrics {
    bool initialized = false;
    std::uint64_t decodedChunks = 0;
    std::uint64_t finalResults = 0;
    double initializationMs = 0.0;
    double warmupMs = 0.0;
    double lastDecodeMs = 0.0;
    double averageRtf = 0.0;
    double maxRtf = 0.0;
    std::string partialText;
    std::string finalText;
};

// Thin streaming Zipformer adapter. It receives live PCM continuously; VAD is
// responsible only for calling FinalizeUtterance at a stable speech boundary.
class StreamingAsrEngine final {
public:
    StreamingAsrEngine() = default;
    ~StreamingAsrEngine();

    StreamingAsrEngine(const StreamingAsrEngine&) = delete;
    StreamingAsrEngine& operator=(const StreamingAsrEngine&) = delete;

    bool Initialize(const std::string& modelDirectory);
    void Reset();
    void AcceptPcm16(const std::int16_t* samples, std::size_t sampleCount,
                     int sampleRate, int channelCount);
    void FinalizeUtterance();

    AsrMetrics GetMetrics() const;
    const std::string& GetLastError() const { return lastError_; }

private:
    void DecodeReady(double audioDurationMs);
    std::string ReadResult() const;
    void StorePartial(const std::string& text);

    const SherpaOnnxOnlineRecognizer* recognizer_ = nullptr;
    const SherpaOnnxOnlineStream* stream_ = nullptr;
    std::string lastError_;
    mutable std::mutex textMutex_;
    std::string partialText_;
    std::string finalText_;
    std::atomic<bool> initialized_{false};
    std::atomic<std::uint64_t> decodedChunks_{0};
    std::atomic<std::uint64_t> finalResults_{0};
    std::atomic<std::uint64_t> initializationMicros_{0};
    std::atomic<std::uint64_t> warmupMicros_{0};
    std::atomic<std::uint64_t> lastDecodeMicros_{0};
    std::atomic<std::uint64_t> totalDecodeMicros_{0};
    std::atomic<std::uint64_t> totalAudioMicros_{0};
    std::atomic<double> maxRtf_{0.0};
    std::uint64_t pendingAudioMicros_ = 0;
};

}  // namespace native_ai
