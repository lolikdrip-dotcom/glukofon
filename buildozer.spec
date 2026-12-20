[app]
title = Glukofon
package.name = glukofon
package.domain = org.glitch
source.dir = .
source.include_exts = py
version = 0.1
requirements = python3==3.10,kivy,pyjnius @ git+https://github.com/kivy/pyjnius.git@eaf76a5#egg=pyjnius,numpy
orientation = portrait
fullscreen = 1
android.archs = armeabi-v7a
android.api = 33
android.minapi = 24
android.ndk = 25b
android.p4a.branch = develop
android.accept_sdk_license = True

[buildozer]
log_level = 2
warn_on_root = 0
