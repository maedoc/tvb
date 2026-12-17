import java.io.File
import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
    id("org.jetbrains.kotlin.plugin.serialization")
}

fun hasNumpy(pythonPath: String): Boolean {
    return try {
        val proc = ProcessBuilder(pythonPath, "-c", "import numpy")
            .redirectErrorStream(true)
            .start()
        proc.waitFor() == 0
    } catch (_: Exception) {
        false
    }
}

fun findPythonWithNumpy(): String {
    val localPropsFile = rootProject.file("local.properties")
    if (localPropsFile.exists()) {
        val props = Properties().apply { localPropsFile.inputStream().use { load(it) } }
        props.getProperty("tvb.python3")?.takeIf { File(it).canExecute() && hasNumpy(it) }?.let { return it }
    }
    System.getenv("PYTHON3_BIN")?.takeIf { File(it).canExecute() && hasNumpy(it) }?.let { return it }
    val repoRoot = rootProject.projectDir.parentFile.parentFile
    val candidates = listOf(
        File(repoRoot, ".venv/bin/python"),
        File(System.getProperty("user.home"), "src/tvb/.venv/bin/python"),
        File("/usr/bin/python3"),
        File("/opt/homebrew/bin/python3"),
        File("/usr/local/bin/python3")
    )
    candidates.firstOrNull { it.canExecute() && hasNumpy(it.absolutePath) }?.let { return it.absolutePath }
    return candidates.firstOrNull { it.canExecute() }?.absolutePath ?: "python3"
}

val tvbPython = findPythonWithNumpy()
val tvbEnableVulkanSweep = (project.findProperty("tvb.vulkanSweep") as? String) ?: "ON"
val tvbNdkVersion = (project.findProperty("tvb.ndkVersion") as? String) ?: "28.2.13676358"
val tvbCmakeVersion = (project.findProperty("tvb.cmakeVersion") as? String) ?: "3.31.6"
val explicitAbis = (project.findProperty("tvb.abis") as? String)
    ?.split(",")
    ?.map { it.trim() }
    ?.filter { it.isNotEmpty() }
val debugAbis = explicitAbis ?: listOf("arm64-v8a", "x86_64")
val releaseAbis = explicitAbis ?: listOf("arm64-v8a")

val releaseKeystorePath = (project.findProperty("tvb.releaseStoreFile") as? String)
    ?: System.getenv("TVB_RELEASE_STORE_FILE")

android {
    namespace = "org.thevirtualbrain.studio"
    compileSdk = 35
    ndkVersion = tvbNdkVersion

    defaultConfig {
        applicationId = "org.thevirtualbrain.studio"
        minSdk = 28
        targetSdk = 35
        versionCode = 1
        versionName = "1.0.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        externalNativeBuild {
            cmake {
                cppFlags += listOf("-std=c++17", "-fexceptions", "-frtti")
                arguments += listOf(
                    "-DANDROID_STL=c++_static",
                    "-DTVB_BUILD_GUI=OFF",
                    "-DTVB_BUILD_TUI=OFF",
                    "-DTVB_GUI_BUILD_TESTS=OFF",
                    "-DTVB_CPP_MULTI_ISA=OFF",
                    "-DTVB_ENABLE_VULKAN_SWEEP=$tvbEnableVulkanSweep",
                    "-DPython3_EXECUTABLE=$tvbPython"
                )
            }
        }
    }

    signingConfigs {
        if (!releaseKeystorePath.isNullOrBlank() && File(releaseKeystorePath).exists()) {
            create("release") {
                storeFile = File(releaseKeystorePath)
                storePassword = (project.findProperty("tvb.releaseStorePassword") as? String)
                    ?: System.getenv("TVB_RELEASE_STORE_PASSWORD").orEmpty()
                keyAlias = (project.findProperty("tvb.releaseKeyAlias") as? String)
                    ?: System.getenv("TVB_RELEASE_KEY_ALIAS").orEmpty()
                keyPassword = (project.findProperty("tvb.releaseKeyPassword") as? String)
                    ?: System.getenv("TVB_RELEASE_KEY_PASSWORD").orEmpty()
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
            ndk {
                abiFilters += releaseAbis
            }
            signingConfig = signingConfigs.findByName("release")
                ?: if ((project.findProperty("tvb.signDebugRelease") as? String) == "true") {
                    signingConfigs.getByName("debug")
                } else {
                    null
                }
        }
        debug {
            isMinifyEnabled = false
            ndk {
                abiFilters += debugAbis
            }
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
        compose = true
        buildConfig = true
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = tvbCmakeVersion
        }
    }

    packaging {
        jniLibs {
            useLegacyPackaging = false
        }
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
    }
}

dependencies {
    val composeBom = platform("androidx.compose:compose-bom:2025.02.00")
    implementation(composeBom)
    androidTestImplementation(composeBom)

    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.activity:activity-compose:1.10.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.8.7")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.7")

    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-extended")

    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.8.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")

    testImplementation("junit:junit:4.13.2")
    debugImplementation("androidx.compose.ui:ui-tooling")
}
