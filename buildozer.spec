[app]
title = Glukofon
package.name = glukofon
package.domain = org.glitch
source.dir = .
source.include_exts = py
version = 0.3
requirements = python3==3.11.5,hostpython3==3.11.5,kivy==2.3.0,numpy,pyjnius,android
orientation = portrait
fullscreen = 1
android.archs = armeabi-v7a
android.api = 33
android.permissions = RECORD_AUDIO,READ_EXTERNAL_STORAGE,READ_MEDIA_AUDIO
android.minapi = 24
android.accept_sdk_license = True
android.ndk = 25b
p4a.branch = v2024.01.21

[buildozer]
log_level = 2
warn_on_root = 0

