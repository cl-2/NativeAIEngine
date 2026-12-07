#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>

#include "RingBuffer.h"

namespace native_ai {

struct AudioInputMetrics {
    int sampleRate = 0;
    int channelCount = 0;
    std::uint64_t capturedFrames = 0;
    std::uint64_t processedFrames = 0;
    std::uint64_t droppedFrames = 0;
    double rms = 0.0;
    double bufferFillRatio = 0.0;
};

// Platform-neutral producer/consumer boundary for microphone PCM. The audio
// callback only writes fixed-format samples; model work belongs on the worker.
class AudioInputPipeline final {
public:
    using FrameProcessor = std::function<void(
        const std::int16_t*, std::size_t, int, int)>;

    AudioInputPipeline();
    ~AudioInputPipeline();

    AudioInputPipeline(const AudioInputPipeline&) = delete;
    AudioInputPipeline& operator=(const AudioInputPipeline&) = delete;

    bool Start(int sampleRate, int channelCount);
    void Stop();
    void PushPcm16(const std::int16_t* samples, std::size_t sampleCount);
    void SetFrameProcessor(FrameProcessor processor);

    bool IsRunning() const { return running_.load(std::memory_order_acquire); }
    AudioInputMetrics GetMetrics() const;

private:
    void ProcessLoop();

    // Eight seconds at 16 kHz. RingBuffer rounds this to a power of two.
    RingBuffer<std::int16_t> ringBuffer_{128000};
    std::atomic<bool> running_{false};
    std::atomic<int> sampleRate_{0};
    std::atomic<int> channelCount_{0};
    std::atomic<std::uint64_t> capturedFrames_{0};
    std::atomic<std::uint64_t> processedFrames_{0};
    std::atomic<std::uint64_t> droppedFrames_{0};
    std::atomic<double> rms_{0.0};
    mutable std::mutex processorMutex_;
    FrameProcessor frameProcessor_;
    std::thread worker_;
};

}  // namespace native_ai
