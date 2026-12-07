#include "AudioInputPipeline.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <utility>

namespace native_ai {

AudioInputPipeline::AudioInputPipeline() = default;

AudioInputPipeline::~AudioInputPipeline() {
    Stop();
}

bool AudioInputPipeline::Start(int sampleRate, int channelCount) {
    if (sampleRate <= 0 || channelCount <= 0) {
        return false;
    }
    bool expected = false;
    if (!running_.compare_exchange_strong(expected, true)) {
        return true;
    }

    ringBuffer_.Clear();
    sampleRate_.store(sampleRate);
    channelCount_.store(channelCount);
    capturedFrames_.store(0);
    processedFrames_.store(0);
    droppedFrames_.store(0);
    rms_.store(0.0);
    worker_ = std::thread(&AudioInputPipeline::ProcessLoop, this);
    return true;
}

void AudioInputPipeline::Stop() {
    running_.store(false, std::memory_order_release);
    if (worker_.joinable()) {
        worker_.join();
    }
}

void AudioInputPipeline::PushPcm16(const std::int16_t* samples,
                                   std::size_t sampleCount) {
    if (!IsRunning() || samples == nullptr || sampleCount == 0) {
        return;
    }

    const std::size_t written = ringBuffer_.Write(samples, sampleCount);
    const auto channels = static_cast<std::uint64_t>(
        std::max(1, channelCount_.load(std::memory_order_relaxed)));
    capturedFrames_.fetch_add(written / channels, std::memory_order_relaxed);
    droppedFrames_.fetch_add((sampleCount - written) / channels,
                             std::memory_order_relaxed);
}

void AudioInputPipeline::SetFrameProcessor(FrameProcessor processor) {
    std::lock_guard<std::mutex> lock(processorMutex_);
    frameProcessor_ = std::move(processor);
}

AudioInputMetrics AudioInputPipeline::GetMetrics() const {
    AudioInputMetrics result;
    result.sampleRate = sampleRate_.load();
    result.channelCount = channelCount_.load();
    result.capturedFrames = capturedFrames_.load();
    result.processedFrames = processedFrames_.load();
    result.droppedFrames = droppedFrames_.load();
    result.rms = rms_.load();
    result.bufferFillRatio = static_cast<double>(ringBuffer_.Size()) /
                             static_cast<double>(ringBuffer_.Capacity());
    return result;
}

void AudioInputPipeline::ProcessLoop() {
    std::array<std::int16_t, 2048> block{};
    while (IsRunning()) {
        const int sampleRate = std::max(1, sampleRate_.load());
        const int channels = std::max(1, channelCount_.load());
        const std::size_t targetSamples = std::min(
            block.size(), static_cast<std::size_t>(sampleRate * channels / 50));
        const std::size_t read = ringBuffer_.Read(block.data(), targetSamples);
        if (read == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            continue;
        }

        double squareSum = 0.0;
        for (std::size_t i = 0; i < read; ++i) {
            const double normalized = static_cast<double>(block[i]) / 32768.0;
            squareSum += normalized * normalized;
        }
        rms_.store(std::sqrt(squareSum / static_cast<double>(read)),
                   std::memory_order_relaxed);
        FrameProcessor processor;
        {
            std::lock_guard<std::mutex> lock(processorMutex_);
            processor = frameProcessor_;
        }
        if (processor) {
            processor(block.data(), read, sampleRate, channels);
        }
        processedFrames_.fetch_add(read / static_cast<std::size_t>(channels),
                                   std::memory_order_relaxed);
    }
}

}  // namespace native_ai
