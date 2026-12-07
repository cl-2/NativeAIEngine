package com.example.nativeaiengine

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ApplicationInfo
import android.graphics.Typeface
import android.media.AudioAttributes
import android.media.AudioManager
import android.media.audiofx.AcousticEchoCanceler
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
import android.text.InputType
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Log
import android.view.View
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputMethodManager
import android.widget.CheckBox
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.RadioButton
import android.widget.RadioGroup
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.Locale

class MainActivity : Activity() {
    private var nativeHandle: Long = 0L
    private lateinit var chat: ChatScreen
    private val audioButton get() = chat.microphone
    private var diagnosticsView: TextView? = null
    private var engineStatus = ""
    private lateinit var llmConfig: LlmEndpointConfig
    private var llmRoute = ROUTE_REMOTE
    private var requestRoute = ""
    private var importingModel = false
    private lateinit var archive: ConversationArchive
    private val reminders by lazy { AndroidReminders(applicationContext) }
    private var preferBluetooth = false
    private var microphoneMessage: Int? = null
    private val remoteLlmClient = RemoteLlmClient()
    private val localLlmClient = LocalLlmClient()
    private val memoStore by lazy { AndroidMemoStore(applicationContext) }
    private val memoSkill by lazy { MemoSkill(applicationContext, memoStore) }
    private var inputVersion = 0L
    private var memoFeedback: String? = null
    private var textToSpeech: TextToSpeech? = null
    private var ttsInitialized = false
    private var ttsInitFinished = false
    private var ttsReady = false
    private var currentTtsRequestId = 0L
    private var ttsRequestedNs = 0L
    private var ttsStartedNs = 0L
    private var ttsMetricsText = "TTS: INITIALIZING"
    private var acousticEchoCanceler: AcousticEchoCanceler? = null
    private var aecEnabled = false
    private var aecMetricsText = "AEC: NOT_CONFIGURED"
    private var initializing = false
    private var foreground = false
    private var captureRequested = false
    private var bluetoothVoiceRoute: BluetoothVoiceRoute? = null
    private var usingBluetoothMic = false
    private var recoveryAttempts = 0
    private var captureStartedAt = 0L
    @Volatile private var destroyed = false
    private val handler = Handler(Looper.getMainLooper())
    private val captureRecovery = Runnable { recoverAudioCapture() }
    private val metricsUpdater = object : Runnable {
        override fun run() {
            if (!captureRequested || nativeHandle == 0L) return
            if (!nativeIsCaptureRunning(nativeHandle)) {
                handleCaptureLoss()
                return
            }
            if (SystemClock.elapsedRealtime() - captureStartedAt >= CAPTURE_STABLE_MS) {
                recoveryAttempts = 0
            }
            refreshMetrics()
            consumeBargeInIfNeeded()
            submitMessage(nativeTakeTranscript(nativeHandle))
            dispatchPendingTts()
            handler.postDelayed(this, 250L)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val preferences = getSharedPreferences(LLM_PREFERENCES, MODE_PRIVATE)
        llmConfig = LlmEndpointConfig(
            preferences.getString(LLM_ENDPOINT_KEY, DEFAULT_LLM_ENDPOINT) ?: DEFAULT_LLM_ENDPOINT,
            preferences.getString(LLM_MODEL_KEY, DEFAULT_LLM_MODEL) ?: DEFAULT_LLM_MODEL,
            preferences.getString(LLM_API_KEY, "").orEmpty()
        )
        preferBluetooth = preferences.getBoolean(PREFER_BLUETOOTH_KEY, false)
        llmRoute = preferences.getString(LLM_ROUTE_KEY, ROUTE_REMOTE) ?: ROUTE_REMOTE
        archive = ConversationArchive(this)
        chat = ChatScreen(this).apply {
            newChat.setOnClickListener { changeConversation { archive.newConversation() } }
            history.setOnClickListener { showHistory() }
            memos.setOnClickListener { showMemoList() }
            reminders.setOnClickListener { showReminders() }
            settings.setOnClickListener { showSettings() }
            diagnostics.setOnClickListener { showDiagnostics() }
            retry.setOnClickListener { initializeCore() }
            microphone.setOnClickListener { toggleAudioCapture() }
            send.setOnClickListener { sendComposerMessage() }
            composer.setOnEditorActionListener { _, action, _ ->
                if (action != EditorInfo.IME_ACTION_SEND) return@setOnEditorActionListener false
                sendComposerMessage()
                true
            }
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            window.setDecorFitsSystemWindows(false)
            chat.setOnApplyWindowInsetsListener { view, insets ->
                val padding = insets.getInsets(
                    WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout() or
                        WindowInsets.Type.ime()
                )
                view.setPadding(padding.left, padding.top, padding.right, padding.bottom)
                insets
            }
        } else {
            chat.fitsSystemWindows = true
        }
        setContentView(chat)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val appearance = WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS or
                WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS
            chat.windowInsetsController?.setSystemBarsAppearance(appearance, appearance)
        }
        chat.requestFocus()
        initializeCore()
    }

    private fun showSettings() {
        val fields = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), 0, dp(20), 0)
        }
        fun addField(label: Int, value: String, type: Int): EditText {
            val input = EditText(this).apply {
                id = View.generateViewId()
                inputType = type
                setSingleLine()
                setText(value)
            }
            fields.addView(TextView(this).apply {
                setText(label)
                labelFor = input.id
            }, matchWrap(dp(12)))
            fields.addView(input, matchWrap())
            return input
        }
        val routes = mapOf(
            ROUTE_LOCAL to R.string.chat_route_local,
            ROUTE_AUTO to R.string.chat_route_auto,
            ROUTE_REMOTE to R.string.chat_route_remote
        )
        val routePicker = RadioGroup(this).apply {
            orientation = RadioGroup.VERTICAL
            routes.forEach { (route, label) ->
                addView(RadioButton(this@MainActivity).apply {
                    id = View.generateViewId()
                    tag = route
                    setText(label)
                })
            }
            check(findViewWithTag<RadioButton>(llmRoute)?.id ?: getChildAt(2).id)
        }
        fields.addView(routePicker, matchWrap())
        fields.addView(TextView(this).apply {
            val modelFile = LocalModelStore.modelFile(this@MainActivity)
            text = when {
                importingModel -> getString(R.string.chat_importing_gguf)
                modelFile.isFile -> getString(R.string.chat_gguf_installed) + " · " +
                    android.text.format.Formatter.formatFileSize(this@MainActivity, modelFile.length())
                else -> getString(R.string.chat_gguf_missing)
            }
        }, matchWrap(dp(8)))
        fields.addView(TextView(this).apply {
            setText(R.string.chat_remote_context_hint)
        }, matchWrap(dp(12)))
        val endpoint = addField(R.string.chat_endpoint_hint, llmConfig.endpoint,
            InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI)
        val model = addField(R.string.chat_model_hint, llmConfig.model, InputType.TYPE_CLASS_TEXT)
        val key = addField(R.string.chat_api_key_hint, llmConfig.apiKey,
            InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD)
        val bluetooth = CheckBox(this).apply {
            setText(R.string.prefer_bluetooth_microphone)
            isChecked = preferBluetooth
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) fields.addView(this, matchWrap())
        }
        AlertDialog.Builder(this)
            .setTitle(R.string.chat_settings)
            .setView(ScrollView(this).apply { addView(fields) })
            .setNegativeButton(android.R.string.cancel, null)
            .setNeutralButton(R.string.chat_import_gguf) { _, _ -> openGgufPicker() }
            .setPositiveButton(R.string.chat_save) { _, _ ->
                llmConfig = LlmEndpointConfig(
                    endpoint.text.toString().trim(), model.text.toString().trim(),
                    key.text.toString().trim()
                )
                preferBluetooth = bluetooth.isChecked
                llmRoute = routePicker.findViewById<RadioButton>(routePicker.checkedRadioButtonId)
                    .tag as String
                getSharedPreferences(LLM_PREFERENCES, MODE_PRIVATE).edit()
                    .putString(LLM_ENDPOINT_KEY, llmConfig.endpoint)
                    .putString(LLM_MODEL_KEY, llmConfig.model)
                    .putString(LLM_API_KEY, llmConfig.apiKey)
                    .putBoolean(PREFER_BLUETOOTH_KEY, preferBluetooth)
                    .putString(LLM_ROUTE_KEY, llmRoute)
                    .apply()
            }
            .show()
    }

    @Suppress("DEPRECATION")
    private fun openGgufPicker() {
        if (importingModel) return
        startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
        }, IMPORT_GGUF_REQUEST)
    }

    @Deprecated("Uses the framework file picker result for this Activity")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != IMPORT_GGUF_REQUEST || resultCode != RESULT_OK) return
        val uri = data?.data ?: return
        importingModel = true
        Toast.makeText(this, R.string.chat_importing_gguf, Toast.LENGTH_SHORT).show()
        LocalModelStore.import(this, uri) { result ->
            runOnUiThread {
                if (destroyed) return@runOnUiThread
                importingModel = false
                if (result.isFailure) Log.w(AUDIO_LOG_TAG, "GGUF import failed", result.exceptionOrNull())
                val message = if (result.isSuccess) R.string.chat_gguf_installed
                    else R.string.chat_gguf_import_failed
                Toast.makeText(this, message, Toast.LENGTH_LONG).show()
                if (foreground) showSettings()
            }
        }
    }

    private fun changeConversation(change: () -> Unit) {
        if (nativeHandle == 0L) return
        if (captureRequested) stopAudioCapture() else closeAudioSession()
        change()
        restoreConversation()
        chat.composer.text.clear()
        refreshMetrics()
    }

    private fun showHistory() {
        val sessions = archive.list()
        val labels = sessions.map { it.title.ifBlank { getString(R.string.chat_new) } }.toTypedArray()
        val dialog = AlertDialog.Builder(this)
            .setTitle(R.string.chat_history)
            .setPositiveButton(android.R.string.ok, null)
        if (sessions.isEmpty()) {
            dialog.setMessage(R.string.chat_history_empty).show()
            return
        }
        dialog.setItems(labels) { _, index ->
            val session = sessions[index]
            AlertDialog.Builder(this)
                .setTitle(labels[index])
                .setPositiveButton(R.string.history_open) { _, _ ->
                    changeConversation { archive.select(session.id) }
                }
                .setNegativeButton(android.R.string.cancel, null)
                .setNeutralButton(R.string.memo_delete) { _, _ ->
                    AlertDialog.Builder(this)
                        .setMessage(R.string.chat_delete_confirm)
                        .setNegativeButton(android.R.string.cancel, null)
                        .setPositiveButton(R.string.memo_delete) { _, _ ->
                            if (archive.activeId == session.id) {
                                changeConversation { archive.delete(session.id) }
                            } else {
                                archive.delete(session.id)
                            }
                            showHistory()
                        }.show()
                }.show()
        }.show()
    }

    private fun showReminders() {
        val records = runCatching { reminders.list() }.getOrElse {
            Toast.makeText(this, R.string.reminder_error, Toast.LENGTH_SHORT).show()
            return
        }
        val dialog = AlertDialog.Builder(this)
            .setTitle(R.string.reminder_title)
            .setPositiveButton(android.R.string.ok, null)
        if (!reminders.canSchedule() || !reminders.canNotify()) {
            dialog.setNeutralButton(R.string.reminder_permissions) { _, _ -> openReminderPermissions() }
        }
        if (records.isEmpty()) {
            dialog.setMessage(R.string.reminder_empty).show()
            return
        }
        val format = java.text.DateFormat.getDateTimeInstance()
        val labels = records.map { "${format.format(java.util.Date(it.dueAt))}  ${it.content}" }
        dialog.setItems(labels.toTypedArray()) { _, index ->
            AlertDialog.Builder(this).setMessage(labels[index])
                .setNegativeButton(android.R.string.cancel, null)
                .setPositiveButton(R.string.reminder_cancel) { _, _ ->
                    if (runCatching { reminders.cancel(records[index].id) }.isFailure) {
                        Toast.makeText(this, R.string.reminder_error, Toast.LENGTH_SHORT).show()
                    }
                    showReminders()
                }.show()
        }.show()
    }

    private fun openReminderPermissions() {
        if (!reminders.canNotify()) {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
                checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED &&
                !getPreferences(MODE_PRIVATE).getBoolean("asked_notifications", false)) {
                getPreferences(MODE_PRIVATE).edit().putBoolean("asked_notifications", true).apply()
                requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), NOTIFICATION_PERMISSION)
            } else {
                startActivity(Intent(android.provider.Settings.ACTION_APP_NOTIFICATION_SETTINGS)
                    .putExtra(android.provider.Settings.EXTRA_APP_PACKAGE, packageName))
            }
        } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && !reminders.canSchedule()) {
            startActivity(Intent(android.provider.Settings.ACTION_REQUEST_SCHEDULE_EXACT_ALARM,
                android.net.Uri.parse("package:$packageName")))
        }
    }

    private fun showMemoList() {
        chat.memos.isEnabled = false
        memoStore.list { result ->
            runOnUiThread {
                if (destroyed) return@runOnUiThread
                chat.memos.isEnabled = true
                if (!foreground) return@runOnUiThread
                val records = result.getOrNull()
                if (records == null) {
                    Toast.makeText(this, R.string.memo_error, Toast.LENGTH_SHORT).show()
                    return@runOnUiThread
                }
                val rows = LinearLayout(this).apply {
                    orientation = LinearLayout.VERTICAL
                    setPadding(dp(20), 0, dp(20), dp(12))
                }
                if (records.isEmpty()) {
                    rows.addView(TextView(this).apply { setText(R.string.memo_empty) }, matchWrap())
                }
                val dialog = AlertDialog.Builder(this)
                    .setTitle(R.string.memo_title)
                    .setView(ScrollView(this).apply { addView(rows) })
                    .setPositiveButton(android.R.string.ok, null)
                    .create()
                val dateFormat = java.text.DateFormat.getDateTimeInstance()
                for (record in records) {
                    rows.addView(LinearLayout(this).apply {
                        gravity = android.view.Gravity.CENTER_VERTICAL
                        addView(LinearLayout(this@MainActivity).apply {
                            orientation = LinearLayout.VERTICAL
                            addView(TextView(this@MainActivity).apply {
                                text = record.content
                                textSize = 16f
                            })
                            addView(TextView(this@MainActivity).apply {
                                text = dateFormat.format(java.util.Date(record.createdAt))
                                textSize = 12f
                            })
                        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
                        addView(Button(this@MainActivity).apply {
                            setText(R.string.memo_delete)
                            setOnClickListener { confirmMemoDelete(record, dialog) }
                        })
                    }, matchWrap(dp(8)))
                }
                dialog.show()
            }
        }
    }

    private fun confirmMemoDelete(record: Memo, listDialog: AlertDialog) {
        AlertDialog.Builder(this)
            .setMessage(R.string.memo_delete_confirm)
            .setNegativeButton(android.R.string.cancel, null)
            .setPositiveButton(R.string.memo_delete) { _, _ ->
                memoStore.delete(record.id) { result ->
                    runOnUiThread {
                        if (!foreground || destroyed || !listDialog.isShowing) return@runOnUiThread
                        if (result.isFailure) {
                            Toast.makeText(this, R.string.memo_error, Toast.LENGTH_SHORT).show()
                        } else {
                            listDialog.dismiss()
                            showMemoList()
                        }
                    }
                }
            }
            .show()
    }

    private fun showDiagnostics() {
        val output = TextView(this).apply {
            setPadding(dp(20), 0, dp(20), dp(16))
            typeface = Typeface.MONOSPACE
            setTextIsSelectable(true)
        }
        diagnosticsView = output
        refreshMetrics()
        AlertDialog.Builder(this)
            .setTitle(R.string.chat_diagnostics)
            .setView(ScrollView(this).apply { addView(output) })
            .setPositiveButton(android.R.string.ok, null)
            .setOnDismissListener { diagnosticsView = null }
            .show()
    }

    private fun initializeCore() {
        if (initializing || nativeHandle != 0L) return
        initializing = true
        engineStatus = getString(R.string.chat_preparing)
        refreshMetrics()
        val wakeLock = (getSystemService(POWER_SERVICE) as PowerManager).newWakeLock(
            PowerManager.PARTIAL_WAKE_LOCK,
            "$packageName:model-initialization"
        ).apply { acquire(MODEL_INITIALIZATION_TIMEOUT_MS) }
        Thread {
            var createdHandle = 0L
            var errorText: String? = null
            try {
                val vadModel = prepareVadModel()
                val initializeAsr = !(isDebuggable() && intent.getBooleanExtra(SKIP_ASR_EXTRA, false))
                val asrDirectory = if (initializeAsr) prepareAsrModels() else filesDir
                createdHandle = nativeCreate(
                    filesDir.absolutePath, vadModel.absolutePath, asrDirectory.absolutePath,
                    initializeAsr
                )
            } catch (error: Exception) {
                errorText = error.message ?: error.javaClass.simpleName
            } finally {
                if (wakeLock.isHeld) wakeLock.release()
            }
            runOnUiThread {
                if (destroyed) {
                    if (createdHandle != 0L) nativeDestroy(createdHandle)
                    return@runOnUiThread
                }
                initializing = false
                nativeHandle = createdHandle
                engineStatus = when {
                    errorText != null -> errorText
                    nativeHandle != 0L -> nativeGetStatus(nativeHandle)
                    else -> "Native initialization failed. See NativeAIEngine in Logcat."
                }
                if (nativeHandle != 0L) {
                    restoreConversation()
                    initializeTts()
                    if (foreground && isDebuggable() &&
                        intent.getBooleanExtra(AUTO_START_EXTRA, false) &&
                        checkSelfPermission(Manifest.permission.RECORD_AUDIO) ==
                        PackageManager.PERMISSION_GRANTED) {
                        startAudioCapture()
                    }
                    if (foreground && isDebuggable() &&
                        intent.getBooleanExtra(AUTO_LLM_TEST_EXTRA, false)) {
                        submitMessage(intent.getStringExtra(TEST_PROMPT_EXTRA) ?:
                            "你好，请用一句话介绍端侧 AI。")
                    }
                }
                refreshMetrics()
            }
        }.start()
    }

    private fun toggleAudioCapture() {
        if (nativeHandle == 0L) return
        if (captureRequested) {
            stopAudioCapture()
            return
        }
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) !=
            PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), RECORD_AUDIO_REQUEST)
            return
        }
        startAudioCapture()
    }

    private fun startAudioCapture() {
        if (!foreground || nativeHandle == 0L || captureRequested) return
        microphoneMessage = null
        captureRequested = true
        recoveryAttempts = 0
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && preferBluetooth) {
            val route = bluetoothVoiceRoute ?: BluetoothVoiceRoute(this, handler).also {
                bluetoothVoiceRoute = it
            }
            if (route.select(::openInitialAudioSession, ::handleCaptureLoss)) {
                audioButton.setText(R.string.cancel_microphone_start)
                refreshMetrics()
                return
            }
        }
        openInitialAudioSession(0)
    }

    private fun openInitialAudioSession(inputDeviceId: Int) {
        if (inputDeviceId > 0 && openAudioSession(inputDeviceId)) return
        releaseBluetoothRoute()
        if (!openAudioSession(0)) {
            captureRequested = false
            audioButton.setText(R.string.retry_microphone)
            microphoneMessage = R.string.chat_microphone_failed
            refreshMetrics()
        }
    }

    private fun openAudioSession(inputDeviceId: Int): Boolean {
        val sessionId = (getSystemService(AUDIO_SERVICE) as AudioManager).generateAudioSessionId()
        if (!nativeStartCapture(nativeHandle, sessionId, inputDeviceId)) return false

        usingBluetoothMic = inputDeviceId > 0
        captureStartedAt = SystemClock.elapsedRealtime()
        audioButton.setText(R.string.stop_microphone)
        configureAec()
        handler.removeCallbacks(metricsUpdater)
        handler.post(metricsUpdater)
        return true
    }

    private fun handleCaptureLoss() {
        handler.removeCallbacks(metricsUpdater)
        closeAudioSession()
        scheduleCaptureRecovery()
    }

    private fun scheduleCaptureRecovery() {
        if (recoveryAttempts >= CAPTURE_RETRY_DELAYS_MS.size) {
            captureRequested = false
            audioButton.setText(R.string.retry_microphone)
            microphoneMessage = R.string.chat_microphone_failed
            refreshMetrics()
            Log.w(AUDIO_LOG_TAG, "Microphone recovery exhausted; manual retry available")
            return
        }
        audioButton.setText(R.string.cancel_microphone_recovery)
        refreshMetrics()
        handler.postDelayed(captureRecovery, CAPTURE_RETRY_DELAYS_MS[recoveryAttempts])
    }

    private fun recoverAudioCapture() {
        if (!foreground || !captureRequested || nativeHandle == 0L) return
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) !=
            PackageManager.PERMISSION_GRANTED) {
            stopAudioCapture()
            return
        }
        recoveryAttempts++
        Log.i(AUDIO_LOG_TAG, "Reopening microphone (attempt $recoveryAttempts)")
        if (!openAudioSession(0)) scheduleCaptureRecovery()
    }

    private fun stopAudioCapture() {
        captureRequested = false
        microphoneMessage = null
        handler.removeCallbacks(metricsUpdater)
        handler.removeCallbacks(captureRecovery)
        closeAudioSession()
        refreshMetrics()
        audioButton.setText(R.string.start_microphone)
    }

    private fun closeAudioSession() {
        ++inputVersion
        memoFeedback = null
        memoSkill.cancelConfirmation()
        remoteLlmClient.cancel()
        localLlmClient.cancel()
        cancelSpeech()
        releaseAec()
        aecMetricsText = "AEC: NOT_CONFIGURED"
        if (nativeHandle != 0L) {
            nativeStopCapture(nativeHandle)
        }
        releaseBluetoothRoute()
    }

    private fun releaseBluetoothRoute() {
        usingBluetoothMic = false
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) bluetoothVoiceRoute?.release()
    }

    override fun onStart() {
        super.onStart()
        foreground = true
        runCatching { reminders.restoreFutureAlarms() }
    }

    override fun onStop() {
        foreground = false
        if (captureRequested) {
            stopAudioCapture()
        } else if (nativeHandle != 0L) {
            closeAudioSession()
            refreshMetrics()
        }
        super.onStop()
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == RECORD_AUDIO_REQUEST) {
            if (grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) {
                startAudioCapture()
            } else {
                microphoneMessage = R.string.chat_microphone_denied
                refreshMetrics()
            }
        }
    }

    override fun onDestroy() {
        destroyed = true
        handler.removeCallbacks(chatRefresh)
        handler.removeCallbacks(metricsUpdater)
        handler.removeCallbacks(captureRecovery)
        remoteLlmClient.close()
        closeAudioSession()
        localLlmClient.close()
        textToSpeech?.shutdown()
        textToSpeech = null
        if (nativeHandle != 0L) {
            nativeDestroy(nativeHandle)
            nativeHandle = 0L
        }
        super.onDestroy()
    }

    private fun dispatchPendingLlmRequest() {
        val handle = nativeHandle
        if (handle == 0L) return
        val requestJson = nativeTakeLlmRequest(handle)
        if (requestJson.isBlank()) return
        try {
            val request = JSONObject(requestJson)
            val requestId = request.getLong("id")
            val messages = request.getJSONArray("messages")
            val userText = messages.optJSONObject(messages.length() - 1)
                ?.optString("content").orEmpty()
            remoteLlmClient.cancel()
            localLlmClient.cancel()
            val localModel = LocalModelStore.modelFile(this)
            val testRoute = if (isDebuggable() && intent.getBooleanExtra(AUTO_LLM_TEST_EXTRA, false))
                intent.getStringExtra(TEST_ROUTE_EXTRA) else null
            val selectedRoute = testRoute ?: llmRoute
            val useLocal = selectedRoute == ROUTE_LOCAL ||
                (selectedRoute == ROUTE_AUTO && localModel.isFile)
            requestRoute = if (useLocal) "GGUF (device CPU)" else "remote"

            val callback = object : LlmCallback {
                override fun onChunk(requestId: Long, text: String) {
                    runOnUiThread {
                        if (!destroyed && nativeHandle == handle &&
                            nativeOnLlmChunk(handle, requestId, text)) {
                            scheduleChatRefresh()
                        }
                    }
                }

                override fun onComplete(requestId: Long, text: String) {
                    runOnUiThread {
                        if (!destroyed && nativeHandle == handle &&
                            nativeOnLlmComplete(handle, requestId, text)) {
                            dispatchPendingTts()
                            refreshMetrics()
                        }
                    }
                }

                override fun onError(requestId: Long, message: String) {
                    runOnUiThread {
                        if (destroyed || nativeHandle != handle) return@runOnUiThread
                        if (useLocal) {
                            nativeOnLlmError(handle, requestId, "GGUF: $message")
                        } else {
                            val fallback = localFallbackResponse(userText)
                            if (!nativeOnLlmComplete(handle, requestId, fallback)) {
                                return@runOnUiThread
                            }
                            remoteLlmClient.markFallbackUsed("Remote unavailable: ${message.take(120)}")
                            dispatchPendingTts()
                        }
                        refreshMetrics()
                    }
                }
            }

            if (useLocal) {
                if (localModel.isFile) localLlmClient.request(requestId, localModel, messages, callback)
                else nativeOnLlmError(handle, requestId, GGUF_MISSING)
            } else {
                val config = llmConfig
                if (config.endpoint.isBlank() || config.model.isBlank()) {
                    nativeOnLlmError(handle, requestId, "Configure endpoint and model first")
                } else {
                    remoteLlmClient.request(requestId, messages, config, callback)
                }
            }
            refreshMetrics()
        } catch (error: Exception) {
            engineStatus = "Invalid native LLM request: ${error.message}"
            refreshMetrics()
        }
    }

    private fun restoreConversation() {
        val history = runCatching { JSONArray(archive.activeMessages()).readMessages() }
            .getOrDefault(emptyList())
        nativeReplaceHistory(
            nativeHandle,
            history.map { it.first }.toTypedArray(),
            history.map { it.second }.toTypedArray()
        )
        Log.i(AUDIO_LOG_TAG, "Restored conversation messages: ${history.size}")
    }

    private fun persistCompletedTurns(messages: JSONArray) {
        var end = messages.length()
        while (end > 0 && messages.optJSONObject(end - 1)?.optString("role") != "assistant") end--
        if (end == 0) return
        val completed = JSONArray()
        for (index in 0 until end) completed.put(messages.getJSONObject(index))
        archive.save(completed.toString())
    }

    private fun sendComposerMessage() {
        if (!submitMessage(chat.composer.text.toString())) return
        chat.composer.text.clear()
        getSystemService(InputMethodManager::class.java)
            .hideSoftInputFromWindow(chat.composer.windowToken, 0)
    }

    private fun submitMessage(input: String): Boolean {
        val handle = nativeHandle
        val text = input.trim()
        if (!foreground || handle == 0L || text.isEmpty()) return false
        val version = ++inputVersion
        microphoneMessage = null
        memoFeedback = null
        cancelSpeech()
        val memo = MemoParser.parse(text)
        val reminder = if (memo == null) ReminderParser.parse(text) else null
        if (memo != null || reminder != null) {
            remoteLlmClient.cancel()
            localLlmClient.cancel()
            nativeCancelTurn(handle)
            requestRoute = if (memo != null) "offline memo" else "offline reminder"
            val onReply: (String) -> Unit = { reply ->
                runOnUiThread {
                    if (destroyed || !foreground || inputVersion != version) return@runOnUiThread
                    memoFeedback = reply
                    val spoken = if (memo == MemoCommand.RequestClear)
                        getString(R.string.memo_confirm_spoken) else reply
                    nativeQueueLocalReply(handle, spoken)
                    dispatchPendingTts()
                    refreshMetrics()
                }
            }
            if (memo != null) memoSkill.execute(memo, onReply)
            else if (reminder != null) onReply(executeReminder(reminder))
            refreshMetrics()
            return true
        }
        if (nativeSubmitText(handle, text) == 0L) return false
        dispatchPendingLlmRequest()
        refreshMetrics()
        return true
    }

    private fun executeReminder(command: ReminderCommand): String = runCatching {
        when (command) {
            is ReminderCommand.Create -> when {
                command.seconds !in 5..31_536_000L -> getString(R.string.reminder_bad_time)
                command.content.isBlank() || command.content.length > 500 ->
                    getString(R.string.reminder_bad_content)
                !reminders.canNotify() -> getString(R.string.reminder_notification_needed)
                !reminders.canSchedule() -> getString(R.string.reminder_alarm_needed)
                else -> {
                    reminders.schedule(command.seconds, command.content)
                    getString(R.string.reminder_saved)
                }
            }
            ReminderCommand.ListAll -> {
                val count = reminders.list().size
                if (count == 0) getString(R.string.reminder_empty)
                else getString(R.string.reminder_list_count, count)
            }
            ReminderCommand.CancelLast ->
                getString(if (reminders.cancel(null)) R.string.reminder_cancelled else R.string.reminder_empty)
        }
    }.getOrElse { getString(R.string.reminder_error) }

    private fun localFallbackResponse(userText: String): String = when {
        userText.contains("你好") ->
            "你好，本地语音助手已经启动，但 Ollama 模型暂时不可用。"
        else ->
            "本地语言模型暂时不可用，请检查 Ollama 服务和 USB 端口转发。"
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    private val chatRefresh = Runnable { refreshMetrics() }
    private var chatRefreshPending = false

    private fun scheduleChatRefresh() {
        if (chatRefreshPending) return
        chatRefreshPending = true
        handler.postDelayed(chatRefresh, 100L)
    }

    private fun refreshMetrics() {
        handler.removeCallbacks(chatRefresh)
        chatRefreshPending = false
        val handle = nativeHandle
        chat.microphone.isEnabled = handle != 0L
        chat.send.isEnabled = handle != 0L
        chat.newChat.isEnabled = handle != 0L
        chat.history.isEnabled = handle != 0L
        chat.composer.isEnabled = handle != 0L
        chat.retry.visibility = if (!initializing && handle == 0L) View.VISIBLE else View.GONE
        val state = if (handle != 0L) JSONObject(nativeGetChatState(handle)) else JSONObject()
        val conversation = state.optString("state")
        val error = state.optString("error")
        val messages = state.optJSONArray("messages") ?: JSONArray()
        persistCompletedTurns(messages)
        val resource = when {
            initializing -> R.string.chat_preparing
            handle == 0L -> R.string.chat_init_failed
            captureRequested && !nativeIsCaptureRunning(handle) -> R.string.chat_recovering
            conversation == "ERROR" && error == TTS_UNAVAILABLE ->
                R.string.chat_tts_unavailable
            conversation == "ERROR" && error == GGUF_MISSING -> R.string.chat_gguf_missing
            conversation == "ERROR" && error.startsWith("GGUF:") -> R.string.chat_gguf_error
            conversation == "ERROR" -> R.string.chat_request_failed
            conversation == "THINKING" || conversation == "ANSWER_READY" -> R.string.chat_thinking
            conversation == "SPEAKING" -> R.string.chat_speaking
            microphoneMessage != null -> microphoneMessage ?: R.string.chat_ready
            captureRequested -> R.string.chat_listening
            else -> R.string.chat_ready
        }
        val status = memoFeedback ?: getString(resource)
        if (chat.status.text.toString() != status) chat.status.text = status
        chat.showMessages(
            messages,
            state.optString("reply"),
            if (captureRequested) state.optString("transcript") else ""
        )
        diagnosticsView?.text = if (handle == 0L) engineStatus else {
            engineStatus + "\n\n" + nativeGetAudioMetrics(handle) +
                "\n\nLLM route: $requestRoute" +
                "\n" + remoteLlmClient.getMetricsText() +
                "\n\n" + ttsMetricsText +
                "\n\n" + aecMetricsText
        }
    }

    private fun initializeTts() {
        if (ttsInitialized) return
        ttsInitialized = true
        textToSpeech = TextToSpeech(this) { status ->
            handler.post {
                if (destroyed) return@post
                val engine = textToSpeech
                val languageResult = if (status == TextToSpeech.SUCCESS && engine != null) {
                    engine.setLanguage(Locale.SIMPLIFIED_CHINESE)
                } else {
                    TextToSpeech.LANG_NOT_SUPPORTED
                }
                ttsReady = status == TextToSpeech.SUCCESS &&
                    languageResult != TextToSpeech.LANG_MISSING_DATA &&
                    languageResult != TextToSpeech.LANG_NOT_SUPPORTED
                ttsInitFinished = true
                ttsMetricsText = if (ttsReady) "TTS: READY" else "TTS: UNAVAILABLE"
                dispatchPendingTts()
                refreshMetrics()
            }
        }.also { engine ->
            engine.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                override fun onStart(utteranceId: String?) {
                    val requestId = utteranceId?.removePrefix(TTS_UTTERANCE_PREFIX)?.toLongOrNull()
                        ?: return
                    runOnUiThread {
                        if (requestId != currentTtsRequestId) return@runOnUiThread
                        ttsStartedNs = System.nanoTime()
                        val startMs = (ttsStartedNs - ttsRequestedNs) / 1_000_000.0
                        ttsMetricsText = "TTS: SPEAKING\nStart delay: %.1f ms".format(
                            Locale.US, startMs
                        )
                        refreshMetrics()
                    }
                }

                override fun onDone(utteranceId: String?) {
                    finishSpeech(utteranceId, null)
                }

                @Deprecated("Deprecated by Android, retained for old engines")
                override fun onError(utteranceId: String?) {
                    finishSpeech(utteranceId, "TTS synthesis failed")
                }

                override fun onError(utteranceId: String?, errorCode: Int) {
                    finishSpeech(utteranceId, "TTS error $errorCode")
                }
            })
        }
    }

    private fun dispatchPendingTts() {
        val handle = nativeHandle
        val engine = textToSpeech
        if (handle == 0L || !ttsInitFinished || currentTtsRequestId != 0L ||
            (captureRequested && !nativeIsCaptureRunning(handle))) return
        val speechJson = nativeTakeTtsRequest(handle)
        if (speechJson.isBlank()) return
        var requestId = 0L
        try {
            val speech = JSONObject(speechJson)
            requestId = speech.getLong("id")
            if (!ttsReady || engine == null) {
                nativeOnTtsError(handle, requestId, TTS_UNAVAILABLE)
                return
            }
            val maximum = TextToSpeech.getMaxSpeechInputLength()
            val text = speech.getString("text").take(maximum)
            if (!nativeOnTtsStarted(handle, requestId)) return
            currentTtsRequestId = requestId
            ttsRequestedNs = System.nanoTime()
            ttsStartedNs = 0L
            nativeSetTtsPlaybackActive(handle, true, aecEnabled)
            val usage = if (usingBluetoothMic) AudioAttributes.USAGE_VOICE_COMMUNICATION
                else AudioAttributes.USAGE_MEDIA
            engine.setAudioAttributes(AudioAttributes.Builder()
                .setUsage(usage)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                .build())
            val result = engine.speak(
                text,
                TextToSpeech.QUEUE_FLUSH,
                Bundle(),
                "$TTS_UTTERANCE_PREFIX$requestId"
            )
            if (result == TextToSpeech.ERROR) {
                finishSpeech("$TTS_UTTERANCE_PREFIX$requestId", "TTS speak rejected")
            }
        } catch (error: Exception) {
            if (requestId != 0L && currentTtsRequestId == requestId) {
                currentTtsRequestId = 0L
                nativeSetTtsPlaybackActive(handle, false, false)
                nativeOnTtsError(handle, requestId, error.message ?: "TTS dispatch failed")
            }
            ttsMetricsText = "TTS: ERROR\n${error.message}"
            refreshMetrics()
        }
    }

    private fun finishSpeech(utteranceId: String?, error: String?) {
        val requestId = utteranceId?.removePrefix(TTS_UTTERANCE_PREFIX)?.toLongOrNull()
            ?: return
        runOnUiThread {
            if (requestId != currentTtsRequestId) return@runOnUiThread
            val handle = nativeHandle
            currentTtsRequestId = 0L
            if (handle != 0L) nativeSetTtsPlaybackActive(handle, false, false)
            if (error == null) {
                val endNs = System.nanoTime()
                val totalMs = (endNs - ttsRequestedNs) / 1_000_000.0
                val playbackMs = if (ttsStartedNs == 0L) 0.0
                    else (endNs - ttsStartedNs) / 1_000_000.0
                val startMs = if (ttsStartedNs == 0L) 0.0
                    else (ttsStartedNs - ttsRequestedNs) / 1_000_000.0
                if (handle != 0L) nativeOnTtsComplete(handle, requestId)
                ttsMetricsText = "TTS: DONE\nTotal/playback: %.1f/%.1f ms".format(
                    Locale.US, totalMs, playbackMs
                )
                Log.i(
                    TTS_LOG_TAG,
                    "TTS request $requestId complete: start=${startMs}ms " +
                        "playback=${playbackMs}ms total=${totalMs}ms"
                )
            } else {
                if (handle != 0L) nativeOnTtsError(handle, requestId, error)
                ttsMetricsText = "TTS: ERROR\n$error"
                Log.e(TTS_LOG_TAG, "TTS request $requestId failed: $error")
            }
            refreshMetrics()
        }
    }

    private fun cancelSpeech() {
        val handle = nativeHandle
        val wasActive = currentTtsRequestId != 0L
        currentTtsRequestId = 0L
        if (wasActive) textToSpeech?.stop()
        if (handle != 0L) nativeSetTtsPlaybackActive(handle, false, false)
    }

    private fun configureAec() {
        releaseAec()
        val handle = nativeHandle
        val sessionId = if (handle == 0L) 0 else nativeGetAudioSessionId(handle)
        if (!AcousticEchoCanceler.isAvailable() || sessionId <= 0) {
            aecMetricsText = "AEC: UNAVAILABLE (half-duplex fallback)"
            return
        }
        try {
            acousticEchoCanceler = AcousticEchoCanceler.create(sessionId)
            acousticEchoCanceler?.enabled = true
            aecEnabled = acousticEchoCanceler?.enabled == true
            aecMetricsText = if (aecEnabled) {
                "AEC: ENABLED\nSession: $sessionId\nBarge-in: ARMED"
            } else {
                "AEC: ENABLE_FAILED (half-duplex fallback)"
            }
            Log.i(TTS_LOG_TAG, "AEC configured: session=$sessionId enabled=$aecEnabled")
        } catch (error: Exception) {
            aecEnabled = false
            aecMetricsText = "AEC: ERROR (half-duplex fallback)\n${error.message}"
        }
    }

    private fun releaseAec() {
        acousticEchoCanceler?.release()
        acousticEchoCanceler = null
        aecEnabled = false
    }

    private fun consumeBargeInIfNeeded() {
        val handle = nativeHandle
        val requestId = currentTtsRequestId
        if (handle == 0L || requestId == 0L ||
            !nativeConsumeBargeIn(handle, requestId)) return
        currentTtsRequestId = 0L
        textToSpeech?.stop()
        nativeSetTtsPlaybackActive(handle, false, false)
        ttsMetricsText = "TTS: INTERRUPTED_BY_USER"
        Log.i(TTS_LOG_TAG, "TTS request $requestId interrupted by barge-in")
        refreshMetrics()
    }

    private fun isDebuggable(): Boolean =
        applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE != 0

    private fun prepareVadModel(): File =
        copyAssetOnce("silero_vad.onnx", "models/vad/silero_vad.onnx")

    private fun prepareAsrModels(): File {
        val directory = File(filesDir, "models/asr")
        val readyMarker = File(directory, ".ready-v1")
        if (!readyMarker.exists()) {
            listOf(
                "encoder-epoch-99-avg-1.int8.onnx",
                "decoder-epoch-99-avg-1.int8.onnx",
                "joiner-epoch-99-avg-1.onnx",
                "tokens.txt"
            ).forEach { fileName ->
                copyAsset("$fileName", "models/asr/$fileName")
            }
            readyMarker.writeText("ready")
        }
        return directory
    }

    private fun copyAssetOnce(assetName: String, relativePath: String): File {
        val target = File(filesDir, relativePath)
        return if (target.exists() && target.length() > 0L) target
        else copyAsset(assetName, relativePath)
    }

    private fun copyAsset(assetName: String, relativePath: String): File {
        val target = File(filesDir, relativePath)
        target.parentFile?.mkdirs()
        val temporary = File(target.parentFile, "${target.name}.tmp")
        assets.open(assetName).use { input ->
            temporary.outputStream().use { output -> input.copyTo(output) }
        }
        if (target.exists()) target.delete()
        check(temporary.renameTo(target)) { "Failed to install model $assetName" }
        return target
    }

    private fun matchWrap(topMargin: Int = 0): LinearLayout.LayoutParams =
        LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { this.topMargin = topMargin }

    private external fun nativeCreate(
        workDirectory: String,
        vadModelPath: String,
        asrModelDirectory: String,
        initializeAsr: Boolean
    ): Long
    private external fun nativeGetStatus(handle: Long): String
    private external fun nativeStartCapture(handle: Long, sessionId: Int, inputDeviceId: Int): Boolean
    private external fun nativeStopCapture(handle: Long)
    private external fun nativeIsCaptureRunning(handle: Long): Boolean
    private external fun nativeGetAudioMetrics(handle: Long): String
    private external fun nativeGetChatState(handle: Long): String
    private external fun nativeReplaceHistory(handle: Long, roles: Array<String>, contents: Array<String>)
    private external fun nativeTakeLlmRequest(handle: Long): String
    private external fun nativeSubmitText(handle: Long, text: String): Long
    private external fun nativeTakeTranscript(handle: Long): String
    private external fun nativeCancelTurn(handle: Long)
    private external fun nativeQueueLocalReply(handle: Long, text: String)
    private external fun nativeTakeTtsRequest(handle: Long): String
    private external fun nativeGetAudioSessionId(handle: Long): Int
    private external fun nativeSetTtsPlaybackActive(
        handle: Long,
        active: Boolean,
        allowBargeIn: Boolean
    )
    private external fun nativeConsumeBargeIn(handle: Long, requestId: Long): Boolean
    private external fun nativeOnTtsStarted(handle: Long, requestId: Long): Boolean
    private external fun nativeOnTtsComplete(handle: Long, requestId: Long): Boolean
    private external fun nativeOnTtsError(handle: Long, requestId: Long, error: String): Boolean
    private external fun nativeOnLlmChunk(handle: Long, requestId: Long, text: String): Boolean
    private external fun nativeOnLlmComplete(handle: Long, requestId: Long, text: String): Boolean
    private external fun nativeOnLlmError(handle: Long, requestId: Long, error: String): Boolean
    private external fun nativeDestroy(handle: Long)

    companion object {
        private const val RECORD_AUDIO_REQUEST = 1001
        private const val IMPORT_GGUF_REQUEST = 1002
        private const val TEST_ROUTE_EXTRA = "native_ai_test_route"
        private const val TEST_PROMPT_EXTRA = "native_ai_test_prompt"
        private const val LLM_ROUTE_KEY = "route"
        private const val ROUTE_REMOTE = "remote"
        private const val ROUTE_LOCAL = "local"
        private const val ROUTE_AUTO = "auto"
        private const val GGUF_MISSING = "GGUF not imported"
        private const val NOTIFICATION_PERMISSION = 1003
        private const val AUTO_START_EXTRA = "native_ai_auto_start"
        private const val AUTO_LLM_TEST_EXTRA = "native_ai_auto_llm_test"
        private const val SKIP_ASR_EXTRA = "native_ai_skip_asr"
        private const val TTS_UTTERANCE_PREFIX = "native-ai-"
        private const val TTS_LOG_TAG = "NativeAITts"
        private const val TTS_UNAVAILABLE = "TTS unavailable"
        private const val AUDIO_LOG_TAG = "NativeAIEngine"
        private const val CAPTURE_STABLE_MS = 5_000L
        private val CAPTURE_RETRY_DELAYS_MS = longArrayOf(350L, 1_000L)
        private const val MODEL_INITIALIZATION_TIMEOUT_MS = 30_000L
        private const val LLM_PREFERENCES = "llm_endpoint"
        private const val LLM_ENDPOINT_KEY = "endpoint"
        private const val LLM_MODEL_KEY = "model"
        private const val LLM_API_KEY = "api_key"
        private const val PREFER_BLUETOOTH_KEY = "prefer_bluetooth"
        private const val DEFAULT_LLM_ENDPOINT =
            "http://127.0.0.1:11434/v1/chat/completions"
        private const val DEFAULT_LLM_MODEL = "qwen2.5:1.5b"

        init {
            System.loadLibrary("native_ai_android")
        }
    }
}
