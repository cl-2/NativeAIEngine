package com.example.nativeaiengine

import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.net.HttpURLConnection
import java.net.URL
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicLong

data class LlmEndpointConfig(
    val endpoint: String,
    val model: String,
    val apiKey: String
)

interface LlmCallback {
    fun onChunk(requestId: Long, text: String)
    fun onComplete(requestId: Long, text: String)
    fun onError(requestId: Long, message: String)
}

/** Android transport only. Conversation state and stale-result decisions live in C++. */
class RemoteLlmClient {
    private val executor = Executors.newSingleThreadExecutor()
    private val generation = AtomicLong(0L)
    @Volatile private var connection: HttpURLConnection? = null
    @Volatile private var metricsText = "LLM transport: IDLE"

    fun getMetricsText(): String = metricsText

    fun markFallbackUsed(reason: String) {
        metricsText = "LLM route: DEGRADED\n${reason.take(160)}"
    }

    fun request(
        requestId: Long,
        messages: JSONArray,
        config: LlmEndpointConfig,
        callback: LlmCallback
    ) {
        val localGeneration = generation.incrementAndGet()
        val requestStartedNs = System.nanoTime()
        metricsText = "LLM transport: REQUESTING ($requestId)"
        connection?.disconnect()
        executor.execute {
            var activeConnection: HttpURLConnection? = null
            var firstTokenMs = -1.0
            var chunkCount = 0
            try {
                activeConnection = (URL(config.endpoint).openConnection() as HttpURLConnection).apply {
                    requestMethod = "POST"
                    connectTimeout = 15_000
                    readTimeout = 60_000
                    doOutput = true
                    setRequestProperty("Content-Type", "application/json")
                    setRequestProperty("Accept", "text/event-stream")
                    if (config.apiKey.isNotBlank()) {
                        setRequestProperty("Authorization", "Bearer ${config.apiKey}")
                    }
                }
                connection = activeConnection
                val requestBody = JSONObject()
                    .put("model", config.model)
                    .put("messages", JSONArray().apply {
                        put(JSONObject().put("role", "system").put(
                            "content", "You are a concise in-vehicle voice assistant. Reply in the user's language and keep the answer under 80 words."
                        ))
                        for (index in 0 until messages.length()) put(messages.getJSONObject(index))
                    })
                    .put("temperature", 0.7)
                    .put("max_tokens", 512)
                    .put("stream", true)
                    .toString()
                activeConnection.outputStream.use {
                    it.write(requestBody.toByteArray(Charsets.UTF_8))
                }

                val status = activeConnection.responseCode
                if (status !in 200..299) {
                    val details = activeConnection.errorStream?.bufferedReader()?.use(BufferedReader::readText)
                        ?.replace(Regex("[\\r\\n]+"), " ")?.take(160).orEmpty()
                    throw IllegalStateException("HTTP $status${if (details.isBlank()) "" else ": $details"}")
                }

                val response = StringBuilder()
                activeConnection.inputStream.bufferedReader().useLines { lines ->
                    lines.forEach { line ->
                        if (localGeneration != generation.get()) return@forEach
                        if (!line.startsWith("data:")) return@forEach
                        val data = line.removePrefix("data:").trim()
                        if (data.isEmpty() || data == "[DONE]") return@forEach
                        val delta = JSONObject(data)
                            .optJSONArray("choices")
                            ?.optJSONObject(0)
                            ?.optJSONObject("delta")
                            ?.optString("content")
                            .orEmpty()
                        if (delta.isNotEmpty()) {
                            if (firstTokenMs < 0.0) {
                                firstTokenMs = (System.nanoTime() - requestStartedNs) / 1_000_000.0
                            }
                            chunkCount++
                            response.append(delta)
                            callback.onChunk(requestId, delta)
                        }
                    }
                }
                if (localGeneration == generation.get()) {
                    if (response.isEmpty()) throw IllegalStateException("LLM returned an empty response")
                    val totalMs = (System.nanoTime() - requestStartedNs) / 1_000_000.0
                    metricsText = String.format(
                        Locale.US,
                        "LLM transport: DONE\nFirst token: %.1f ms\nTotal: %.1f ms\nChunks: %d",
                        firstTokenMs, totalMs, chunkCount
                    )
                    Log.i(
                        LOG_TAG,
                        String.format(
                            Locale.US,
                            "LLM request %d complete: firstToken=%.1fms total=%.1fms chunks=%d",
                            requestId, firstTokenMs, totalMs, chunkCount
                        )
                    )
                    callback.onComplete(requestId, response.toString())
                }
            } catch (error: Exception) {
                if (localGeneration == generation.get()) {
                    metricsText = "LLM transport: ERROR\n${error.message ?: error.javaClass.simpleName}"
                    Log.e(LOG_TAG, "LLM request $requestId failed: ${error.message}")
                    callback.onError(requestId, error.message ?: error.javaClass.simpleName)
                }
            } finally {
                activeConnection?.disconnect()
                if (connection === activeConnection) connection = null
            }
        }
    }

    fun cancel() {
        generation.incrementAndGet()
        connection?.disconnect()
        connection = null
    }

    fun close() {
        cancel()
        metricsText = "LLM transport: CLOSED"
        executor.shutdownNow()
    }

    private companion object {
        const val LOG_TAG = "NativeAILlm"
    }
}
