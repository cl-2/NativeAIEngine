package com.example.nativeaiengine

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.AtomicFile
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileNotFoundException
import java.security.KeyStore
import java.util.UUID
import java.util.concurrent.Executors
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

internal data class Memo(val id: String, val content: String, val createdAt: Long)

internal class AndroidMemoStore(context: Context) {
    private val file = AtomicFile(File(context.noBackupFilesDir, "memos-v1.bin"))

    fun list(onResult: (Result<List<Memo>>) -> Unit) = execute(onResult, ::read)

    fun add(content: String, onResult: (Result<Unit>) -> Unit) = execute(onResult) {
        write(listOf(Memo(UUID.randomUUID().toString(), content, System.currentTimeMillis())) + read())
    }

    fun delete(id: String?, onResult: (Result<Boolean>) -> Unit) = execute(onResult) {
        val records = read()
        val target = id ?: records.firstOrNull()?.id
        val remaining = records.filter { it.id != target }
        if (records.size == remaining.size) false else {
            write(remaining)
            true
        }
    }

    fun clear(onResult: (Result<Unit>) -> Unit) = execute(onResult) { write(emptyList()) }

    private fun read(): List<Memo> {
        val encrypted = try {
            file.readFully()
        } catch (missing: FileNotFoundException) {
            if (file.baseFile.exists()) throw missing
            return emptyList()
        }
        check(encrypted.size >= 1 + IV_BYTES + TAG_BYTES && encrypted[0] == FORMAT_VERSION)
        val cipher = Cipher.getInstance(TRANSFORMATION)
        val iv = encrypted.copyOfRange(1, 1 + IV_BYTES)
        cipher.init(Cipher.DECRYPT_MODE, key(create = false), GCMParameterSpec(TAG_BYTES * 8, iv))
        val data = JSONArray(String(cipher.doFinal(
            encrypted, 1 + IV_BYTES, encrypted.size - 1 - IV_BYTES
        ), Charsets.UTF_8))
        return (0 until data.length()).map { index ->
            val record = data.getJSONObject(index)
            Memo(record.getString("id"), record.getString("content"), record.getLong("createdAt"))
        }
    }

    private fun write(records: List<Memo>) {
        val data = JSONArray()
        for (record in records) {
            data.put(JSONObject().put("id", record.id)
                .put("content", record.content).put("createdAt", record.createdAt))
        }
        val cipher = Cipher.getInstance(TRANSFORMATION)
        cipher.init(Cipher.ENCRYPT_MODE, key(create = true))
        check(cipher.iv.size == IV_BYTES)
        val payload = cipher.doFinal(data.toString().toByteArray(Charsets.UTF_8))
        val output = file.startWrite()
        try {
            output.write(FORMAT_VERSION.toInt())
            output.write(cipher.iv)
            output.write(payload)
            file.finishWrite(output)
        } catch (error: Exception) {
            file.failWrite(output)
            throw error
        }
    }

    private fun key(create: Boolean): SecretKey {
        val store = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
        val existing = store.getKey(KEY_ALIAS, null) as? SecretKey
        if (existing != null) return existing
        check(create) { "Memo key unavailable" }
        val generator = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore")
        generator.init(KeyGenParameterSpec.Builder(
            KEY_ALIAS, KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT
        ).setBlockModes(KeyProperties.BLOCK_MODE_GCM)
            .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
            .setKeySize(256)
            .build())
        return generator.generateKey()
    }

    private fun <T> execute(callback: (Result<T>) -> Unit, operation: () -> T) {
        executor.execute { callback(runCatching(operation)) }
    }

    private companion object {
        const val TRANSFORMATION = "AES/GCM/NoPadding"
        const val KEY_ALIAS = "native_voice_memos_v1"
        const val FORMAT_VERSION: Byte = 1
        const val IV_BYTES = 12
        const val TAG_BYTES = 16
        val executor = Executors.newSingleThreadExecutor()
    }
}
