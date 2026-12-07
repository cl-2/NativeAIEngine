package com.example.nativeaiengine

import android.app.AlarmManager
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.util.UUID

internal data class Reminder(val id: String, val content: String, val dueAt: Long)

internal class AndroidReminders(private val context: Context) {
    private val alarm = context.getSystemService(AlarmManager::class.java)
    private val notifications = context.getSystemService(NotificationManager::class.java)
    private val preferences = context.getSharedPreferences("reminders", Context.MODE_PRIVATE)

    fun canSchedule(): Boolean = Build.VERSION.SDK_INT < Build.VERSION_CODES.S ||
        alarm.canScheduleExactAlarms()

    fun canNotify(): Boolean = notifications.areNotificationsEnabled() &&
        notifications.getNotificationChannel(CHANNEL)?.importance != NotificationManager.IMPORTANCE_NONE

    fun list(): List<Reminder> {
        val records = JSONArray(preferences.getString("pending", "[]"))
        return (0 until records.length()).map {
            records.getJSONObject(it).let { row ->
                Reminder(row.getString("id"), row.getString("content"), row.getLong("dueAt"))
            }
        }
    }

    fun schedule(seconds: Long, content: String) {
        check(canNotify() && canSchedule())
        val reminder = Reminder(UUID.randomUUID().toString(), content,
            System.currentTimeMillis() + seconds * 1000)
        val previous = list()
        save(listOf(reminder) + previous)
        try {
            register(reminder)
        } catch (error: Exception) {
            save(previous)
            throw error
        }
    }

    fun cancel(id: String?): Boolean {
        val records = list()
        val target = if (id == null) records.firstOrNull() else records.find { it.id == id }
        if (target == null) return false
        save(records.filterNot { it.id == target.id })
        alarm.cancel(alarmIntent(target.id))
        return true
    }

    fun restoreFutureAlarms() {
        if (!canSchedule() || !canNotify()) return
        val now = System.currentTimeMillis()
        list().filter { it.dueAt > now }.forEach(::register)
    }

    fun deliver(id: String) {
        val records = list()
        val reminder = records.find { it.id == id } ?: return
        if (!canNotify()) return
        notifications.createNotificationChannel(NotificationChannel(
            CHANNEL, context.getString(R.string.reminder_title), NotificationManager.IMPORTANCE_HIGH
        ))
        val notification = Notification.Builder(context, CHANNEL)
            .setSmallIcon(android.R.drawable.ic_lock_idle_alarm)
            .setContentTitle(context.getString(R.string.reminder_title))
            .setContentText(reminder.content)
            .setStyle(Notification.BigTextStyle().bigText(reminder.content))
            .setVisibility(Notification.VISIBILITY_PRIVATE)
            .setContentIntent(openApp())
            .setAutoCancel(true)
            .build()
        notifications.notify(reminder.id, NOTIFICATION_ID, notification)
        save(records.filterNot { it.id == reminder.id })
        Log.i("NativeAIReminder", "Reminder notification posted")
    }

    private fun register(reminder: Reminder) {
        alarm.setAlarmClock(AlarmManager.AlarmClockInfo(reminder.dueAt, openApp()),
            alarmIntent(reminder.id))
    }

    private fun openApp(): PendingIntent = PendingIntent.getActivity(context, 0,
        Intent(context, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP),
        PendingIntent.FLAG_IMMUTABLE)

    private fun alarmIntent(id: String): PendingIntent = PendingIntent.getBroadcast(context, 0,
        Intent(context, ReminderReceiver::class.java).setData(Uri.parse("native-ai-reminder://alarm/$id")),
        PendingIntent.FLAG_IMMUTABLE)

    private fun save(records: List<Reminder>) {
        val payload = JSONArray()
        records.forEach {
            payload.put(JSONObject().put("id", it.id).put("content", it.content).put("dueAt", it.dueAt))
        }
        check(preferences.edit().putString("pending", payload.toString()).commit())
    }

    private companion object {
        const val CHANNEL = "voice-reminders"
        const val NOTIFICATION_ID = 1
    }
}

class ReminderReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        val id = intent.data?.lastPathSegment ?: return
        try {
            AndroidReminders(context).deliver(id)
        } catch (error: Exception) {
            Log.e("NativeAIReminder", "Could not deliver reminder", error)
        }
    }
}
