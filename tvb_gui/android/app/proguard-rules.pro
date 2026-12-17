# Keep JNI entrypoints & callback signatures called from libtvb_studio_jni.so
-keep class org.thevirtualbrain.studio.bridge.TvbNativeBridge { *; }
-keep class org.thevirtualbrain.studio.bridge.BrainMeshNativePayload { *; }
-keep class org.thevirtualbrain.studio.bridge.NativeHttpDownloader { *; }

# Keep kotlinx.serialization generated serializers
-keepattributes *Annotation*, InnerClasses
-dontnote kotlinx.serialization.AnnotationsKt
-keepclassmembers class kotlinx.serialization.json.** {
    *** Companion;
}
-keepclasseswithmembers class kotlinx.serialization.json.** {
    kotlinx.serialization.KSerializer serializer(...);
}
-keep,includedescriptorclasses class org.thevirtualbrain.studio.model.**$$serializer { *; }
-keepclassmembers class org.thevirtualbrain.studio.model.** {
    *** Companion;
}
-keepclasseswithmembers class org.thevirtualbrain.studio.model.** {
    kotlinx.serialization.KSerializer serializer(...);
}
