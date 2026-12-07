#ifndef OHOS_NATIVE_AI_ENGINE_VAD_PARITY_RUNNER_H
#define OHOS_NATIVE_AI_ENGINE_VAD_PARITY_RUNNER_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct VadParityResult {
    bool success = false;
    std::string error;
    int frameCount = 0;
    size_t sampleCount = 0;
    double audioDurationMs = 0.0;
    int decisionMatches = 0;
    int ortSpeechFrames = 0;
    int mindSporeSpeechFrames = 0;
    double ortBuildMs = 0.0;
    double mindSporeBuildMs = 0.0;
    double ortAverageMs = 0.0;
    double mindSporeAverageMs = 0.0;
    double maxProbabilityDifference = 0.0;
    double meanProbabilityDifference = 0.0;
    double maxStateDifference = 0.0;
    bool nnrtAttempted = false;
    bool nnrtSuccess = false;
    std::string nnrtError;
    std::string nnrtDeviceName;
    double nnrtBuildMs = 0.0;
    double nnrtAverageMs = 0.0;
    int nnrtDecisionMatches = 0;
    double nnrtMaxProbabilityDifference = 0.0;
    double nnrtMaxStateDifference = 0.0;
    bool fallbackAttempted = false;
    bool fallbackSuccess = false;
    std::string fallbackBackend;
    bool fallbackOccurred = false;
    std::string fallbackReason;
    double fallbackBuildMs = 0.0;
    double fallbackAverageMs = 0.0;
    int fallbackDecisionMatches = 0;
    double fallbackMaxProbabilityDifference = 0.0;
    double fallbackMaxStateDifference = 0.0;
    std::vector<double> ortProbabilities;
    std::vector<double> mindSporeProbabilities;
};

struct VadStabilityResult {
    bool success = false;
    std::string error;
    int requestedDurationMs = 0;
    double actualDurationMs = 0.0;
    int initCalls = 0;
    int buildAttempts = 0;
    double initElapsedMs = 0.0;
    std::string backend;
    bool fallbackOccurred = false;
    std::string fallbackReason;
    int iterations = 0;
    int completedCycles = 0;
    int outputChecks = 0;
    int outputMismatches = 0;
    double maxRepeatDifference = 0.0;
    double averageMs = 0.0;
    double p95Ms = 0.0;
    double p99Ms = 0.0;
    double firstWindowAverageMs = 0.0;
    double lastWindowAverageMs = 0.0;
    double driftPercent = 0.0;
    double rssBeforeMb = 0.0;
    double rssLoadedMb = 0.0;
    double rssPeakMb = 0.0;
    double rssAfterReleaseMb = 0.0;
};

class VadParityRunner {
public:
    static VadParityResult Run(const std::string& onnxPath, const std::string& mindSporePath,
        int frameCount = 40, const int16_t* pcm = nullptr, size_t sampleCount = 0,
        bool attemptNnrt = true);
    static VadStabilityResult RunStability(const std::string& mindSporePath, int durationMs = 30000);
};

#endif
