package com.example.nativeaiengine

import android.annotation.TargetApi
import android.content.Context
import android.media.AudioDeviceInfo
import android.media.AudioManager
import android.os.Handler
import android.util.Log

@TargetApi(31)
internal class BluetoothVoiceRoute(
    context: Context,
    private val handler: Handler
) {
    private val audioManager = context.getSystemService(AudioManager::class.java)
    private val executor = context.mainExecutor
    private var target: AudioDeviceInfo? = null
    private var inputReady: ((Int) -> Unit)? = null
    private var routeLost: (() -> Unit)? = null
    private var ownsMode = false

    private val listener = AudioManager.OnCommunicationDeviceChangedListener { checkRoute() }
    private val check = Runnable { checkRoute() }
    private val timeout = Runnable {
        val callback = inputReady ?: return@Runnable
        Log.w(TAG, "Bluetooth microphone selection timed out; using default input")
        release()
        callback(0)
    }

    fun select(onReady: (Int) -> Unit, onLost: () -> Unit): Boolean {
        val device = audioManager.availableCommunicationDevices.firstOrNull {
            it.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO ||
                it.type == AudioDeviceInfo.TYPE_BLE_HEADSET
        } ?: return false
        if (audioManager.mode != AudioManager.MODE_NORMAL) return false

        ownsMode = true
        audioManager.mode = AudioManager.MODE_IN_COMMUNICATION
        target = device
        inputReady = onReady
        routeLost = onLost
        audioManager.addOnCommunicationDeviceChangedListener(executor, listener)
        if (!audioManager.setCommunicationDevice(device)) {
            release()
            return false
        }
        handler.post(check)
        handler.postDelayed(timeout, 4_000L)
        return true
    }

    private fun checkRoute() {
        val device = target ?: return
        val callback = inputReady
        if (audioManager.communicationDevice?.id != device.id) {
            if (callback == null) routeLost?.invoke()
            return
        }
        if (callback == null) return

        val input = audioManager.getDevices(AudioManager.GET_DEVICES_INPUTS).firstOrNull {
            it.type == device.type && it.address == device.address
        }
        if (input == null) {
            handler.removeCallbacks(check)
            handler.postDelayed(check, 100L)
            return
        }
        inputReady = null
        handler.removeCallbacks(timeout)
        Log.i(TAG, "Bluetooth communication route selected: inputDevice=${input.id}")
        callback(input.id)
    }

    fun release() {
        handler.removeCallbacks(check)
        handler.removeCallbacks(timeout)
        if (target != null) {
            target = null
            audioManager.removeOnCommunicationDeviceChangedListener(listener)
            audioManager.clearCommunicationDevice()
        }
        inputReady = null
        routeLost = null
        if (ownsMode && audioManager.mode == AudioManager.MODE_IN_COMMUNICATION) {
            audioManager.mode = AudioManager.MODE_NORMAL
        }
        ownsMode = false
    }

    private companion object {
        const val TAG = "NativeAIEngine"
    }
}
