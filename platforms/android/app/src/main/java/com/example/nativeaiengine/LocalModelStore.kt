package com.example.nativeaiengine

import android.content.Context
import android.net.Uri
import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.util.concurrent.Executors

internal object LocalModelStore {
    private val executor = Executors.newSingleThreadExecutor()

    fun modelFile(context: Context) = File(context.noBackupFilesDir, "native-model.gguf")

    fun import(context: Context, uri: Uri, onComplete: (Result<Unit>) -> Unit) {
        val app = context.applicationContext
        executor.execute {
            onComplete(runCatching {
                val target = modelFile(app)
                val temporary = File.createTempFile("gguf-", ".part", target.parentFile)
                try {
                    val input = checkNotNull(app.contentResolver.openInputStream(uri))
                    input.buffered().use { source ->
                        source.mark(4)
                        for (byte in "GGUF") check(source.read() == byte.code)
                        source.reset()
                        temporary.outputStream().use { destination ->
                            source.copyTo(destination, 1024 * 1024)
                            destination.fd.sync()
                        }
                    }
                    Files.move(
                        temporary.toPath(), target.toPath(),
                        StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING
                    )
                } finally {
                    temporary.delete()
                }
                Unit
            })
        }
    }
}
