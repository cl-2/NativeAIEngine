plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.example.nativeaiengine"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.example.nativeaiengine"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"

        ndk {
            abiFilters += listOf("arm64-v8a", "x86_64")
        }

        externalNativeBuild {
            cmake {
                cppFlags += listOf("-std=c++17", "-Wall", "-Wextra")
                arguments += "-DANDROID_STL=c++_shared"
            }
        }
    }

    ndkVersion = "27.0.12077973"

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }

    buildFeatures {
        prefab = true
    }

    sourceSets {
        getByName("main") {
            assets.srcDir(rootProject.file("../../models/vad"))
            assets.srcDir(rootProject.file("../../entry/src/main/resources/rawfile/models/asr"))
            jniLibs.srcDir(rootProject.file(".deps/jni"))
        }
    }
}

dependencies {
    implementation("com.google.oboe:oboe:1.9.3")
}
