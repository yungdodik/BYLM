import QtQuick
import QtQuick.Controls.Basic
import ui
import "../components"

// Settings — flat, uncategorized list bound to SettingsVM (which wraps today's
// settings backend: %APPDATA%/BYLM/settings.json). QML only binds; Save persists.
// A folder picker is a plain editable field (headless-friendly, per spec).
Item {
    id: page

    NavHeader {
        id: header
        anchors.top: parent.top
        anchors.left: parent.left
        anchors.right: parent.right
        title: "Settings"
        showHome: true
        onHomeClicked: page.StackView.view.pop(null)
    }

    Component.onCompleted: {
        if (typeof settingsVM !== "undefined") settingsVM.reload()
    }

    Column {
        anchors.top: header.bottom
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.margins: 40
        spacing: 14

        // Projects folder ---------------------------------------------------
        Rectangle {
            width: parent.width; height: 56; radius: Theme.radius; color: Theme.surface
            Text {
                font.family: Theme.fontFamily
                anchors.left: parent.left; anchors.leftMargin: 20
                anchors.verticalCenter: parent.verticalCenter
                text: "Projects folder"; color: Theme.textPrimary
                font.pixelSize: Theme.fontBody
            }
            TextField {
                font.family: Theme.fontFamily
                id: projectsDirField
                anchors.right: parent.right; anchors.rightMargin: 20
                anchors.verticalCenter: parent.verticalCenter
                width: parent.width * 0.55
                color: Theme.textSecondary
                selectByMouse: true
                // Read-only on purpose: projects are always created under the
                // app's data folder, and nothing consumes an edited value — an
                // editable box here just promised a move that never happened.
                readOnly: true
                text: (typeof settingsVM !== "undefined") ? settingsVM.projectsDir : ""
                background: Rectangle { radius: Theme.radius; color: Theme.background
                                        border.color: Theme.textMuted; border.width: 1 }
            }
        }

        // Training device ---------------------------------------------------
        Rectangle {
            width: parent.width; height: 56; radius: Theme.radius; color: Theme.surface
            Text {
                font.family: Theme.fontFamily
                anchors.left: parent.left; anchors.leftMargin: 20
                anchors.verticalCenter: parent.verticalCenter
                text: "Training device"; color: Theme.textPrimary
                font.pixelSize: Theme.fontBody
            }
            AppComboBox {
                font.family: Theme.fontFamily
                id: deviceCombo
                anchors.right: parent.right; anchors.rightMargin: 20
                anchors.verticalCenter: parent.verticalCenter
                width: 200
                model: ["auto", "cpu", "cuda"]
                currentIndex: Math.max(0, model.indexOf(
                    (typeof settingsVM !== "undefined") ? settingsVM.device : "auto"))
                onActivated: if (typeof settingsVM !== "undefined")
                                 settingsVM.device = currentText
            }
        }

        // Checkpoint interval ----------------------------------------------
        Rectangle {
            width: parent.width; height: 56; radius: Theme.radius; color: Theme.surface
            Text {
                font.family: Theme.fontFamily
                anchors.left: parent.left; anchors.leftMargin: 20
                anchors.verticalCenter: parent.verticalCenter
                text: "Checkpoint interval (epochs)"; color: Theme.textPrimary
                font.pixelSize: Theme.fontBody
            }
            SpinBox {
                font.family: Theme.fontFamily
                id: ckptSpin
                anchors.right: parent.right; anchors.rightMargin: 20
                anchors.verticalCenter: parent.verticalCenter
                from: 1; to: 100
                value: (typeof settingsVM !== "undefined") ? settingsVM.checkpointInterval : 1
                onValueModified: if (typeof settingsVM !== "undefined")
                                     settingsVM.checkpointInterval = value
            }
        }

        // Max checkpoints ---------------------------------------------------
        Rectangle {
            width: parent.width; height: 56; radius: Theme.radius; color: Theme.surface
            Text {
                font.family: Theme.fontFamily
                anchors.left: parent.left; anchors.leftMargin: 20
                anchors.verticalCenter: parent.verticalCenter
                text: "Max checkpoints"; color: Theme.textPrimary
                font.pixelSize: Theme.fontBody
            }
            SpinBox {
                font.family: Theme.fontFamily
                id: maxCkptSpin
                anchors.right: parent.right; anchors.rightMargin: 20
                anchors.verticalCenter: parent.verticalCenter
                from: 1; to: 50
                value: (typeof settingsVM !== "undefined") ? settingsVM.maxCheckpoints : 5
                onValueModified: if (typeof settingsVM !== "undefined")
                                     settingsVM.maxCheckpoints = value
            }
        }

        // Log level ---------------------------------------------------------
        Rectangle {
            width: parent.width; height: 56; radius: Theme.radius; color: Theme.surface
            Text {
                font.family: Theme.fontFamily
                anchors.left: parent.left; anchors.leftMargin: 20
                anchors.verticalCenter: parent.verticalCenter
                text: "Log level"; color: Theme.textPrimary
                font.pixelSize: Theme.fontBody
            }
            AppComboBox {
                font.family: Theme.fontFamily
                id: logCombo
                anchors.right: parent.right; anchors.rightMargin: 20
                anchors.verticalCenter: parent.verticalCenter
                width: 200
                model: ["debug", "info", "warning", "error"]
                currentIndex: Math.max(0, model.indexOf(
                    (typeof settingsVM !== "undefined") ? settingsVM.logLevel : "info"))
                onActivated: if (typeof settingsVM !== "undefined")
                                 settingsVM.logLevel = currentText
            }
        }

        // Theme -------------------------------------------------------------
        // Nine built-in themes plus any custom themes the user
        // creates. Selecting recolors the whole app live (Theme.qml binds to
        // themeController). "New…" opens the editor.
        Rectangle {
            width: parent.width; height: 56; radius: Theme.radius; color: Theme.surface
            Text {
                font.family: Theme.fontFamily
                anchors.left: parent.left; anchors.leftMargin: 20
                anchors.verticalCenter: parent.verticalCenter
                text: "Theme"; color: Theme.textPrimary
                font.pixelSize: Theme.fontBody
            }
            Row {
                anchors.right: parent.right; anchors.rightMargin: 20
                anchors.verticalCenter: parent.verticalCenter
                spacing: 10

                AppComboBox {
                    font.family: Theme.fontFamily
                    id: themeCombo
                    width: 200
                    anchors.verticalCenter: parent.verticalCenter
                    model: (typeof themeController !== "undefined")
                           ? themeController.themeNames : ["BYLM Dark"]
                    function syncIndex() {
                        if (typeof themeController !== "undefined")
                            currentIndex = Math.max(0, model.indexOf(themeController.activeTheme))
                    }
                    Component.onCompleted: syncIndex()
                    onActivated: if (typeof themeController !== "undefined")
                                     themeController.setActiveTheme(currentText)
                    Connections {
                        target: (typeof themeController !== "undefined") ? themeController : null
                        function onThemesChanged() { themeCombo.syncIndex() }
                        function onThemeChanged() { themeCombo.syncIndex() }
                    }
                }

                Button {
                    id: newThemeBtn
                    anchors.verticalCenter: parent.verticalCenter
                    width: 80; height: 36
                    text: "New…"
                    enabled: typeof themeController !== "undefined"
                    onClicked: themeEditor.openNew()
                    background: Rectangle {
                        radius: Theme.radius
                        color: newThemeBtn.hovered ? Theme.surfaceAlt : Theme.background
                        border.color: Theme.textMuted; border.width: 1
                    }
                    contentItem: Text {
                        font.family: Theme.fontFamily
                        text: newThemeBtn.text; color: Theme.textPrimary
                        horizontalAlignment: Text.AlignHCenter
                        verticalAlignment: Text.AlignVCenter
                    }
                }
            }
        }

        // Font -----------------------------------------------------------
        // The 6 fonts every Windows install ships with, worded plainly. Picking
        // one re-fonts the whole app live (Theme.qml binds to
        // themeController.fontFamily), same mechanism as the Theme row above.
        Rectangle {
            width: parent.width; height: 56; radius: Theme.radius; color: Theme.surface
            Text {
                anchors.left: parent.left; anchors.leftMargin: 20
                anchors.verticalCenter: parent.verticalCenter
                text: "Font"; color: Theme.textPrimary
                font.family: Theme.fontFamily; font.pixelSize: Theme.fontBody
            }
            AppComboBox {
                id: fontCombo
                anchors.right: parent.right; anchors.rightMargin: 20
                anchors.verticalCenter: parent.verticalCenter
                width: 260
                textRole: "label"
                valueRole: "value"
                model: (typeof themeController !== "undefined")
                       ? themeController.fontOptions() : [{value: "Segoe UI", label: "Segoe UI — clean default"}]
                font.family: Theme.fontFamily
                function syncIndex() {
                    if (typeof themeController !== "undefined") {
                        for (var i = 0; i < model.length; i++) {
                            if (model[i].value === themeController.fontFamily) {
                                currentIndex = i
                                return
                            }
                        }
                    }
                }
                Component.onCompleted: syncIndex()
                onActivated: if (typeof themeController !== "undefined")
                                 themeController.setFontFamily(currentValue)
                Connections {
                    target: (typeof themeController !== "undefined") ? themeController : null
                    function onThemeChanged() { fontCombo.syncIndex() }
                }
            }
        }

        // Save --------------------------------------------------------------
        Button {
            id: saveBtn
            anchors.right: parent.right
            width: 140; height: 44
            text: "Save"
            onClicked: if (typeof settingsVM !== "undefined") settingsVM.save()
            background: Rectangle {
                radius: Theme.radius
                color: saveBtn.hovered ? Qt.lighter(Theme.accent, 1.08) : Theme.accent
                Behavior on color { ColorAnimation { duration: Theme.animDuration } }
            }
            contentItem: Text {
                font.family: Theme.fontFamily
                text: saveBtn.text; color: Theme.onAccent; font.bold: true
                horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter
            }
        }
    }

    // ---------------- Custom-theme editor popup ----------------
    // Collects a name + the four core colors, seeded from the active palette so
    // the user starts from a known-good, readable base. The remaining tokens
    // (surfaceAlt, accentAlt, textSecondary/Muted, locked) are filled by
    // ThemeVM.createTheme from the default palette.
    Popup {
        id: themeEditor
        anchors.centerIn: Overlay.overlay
        width: 460
        modal: true
        padding: 22

        property string bg: "#101820"
        property string surf: "#1a2632"
        property string acc: "#F2AA4C"
        property string txt: "#f5f5f5"

        function openNew() {
            var p = (typeof themeController !== "undefined")
                    ? themeController.paletteOf(themeController.activeTheme) : {}
            nameField.text = ""
            bg = p.background || "#101820"
            surf = p.surface || "#1a2632"
            acc = p.accent || "#F2AA4C"
            txt = p.textPrimary || "#f5f5f5"
            open()
        }

        background: Rectangle {
            color: Theme.surface; radius: Theme.radius
            border.color: Theme.surfaceAlt; border.width: 1
        }

        contentItem: Column {
            spacing: 14

            Text {
                font.family: Theme.fontFamily
                text: "New theme"; color: Theme.textPrimary
                font.pixelSize: Theme.fontBody + 2; font.bold: true
            }

            Text { font.family: Theme.fontFamily; text: "Name"; color: Theme.textMuted; font.pixelSize: Theme.fontSmall }
            TextField {
                font.family: Theme.fontFamily
                id: nameField
                width: parent.width
                placeholderText: "e.g. Midnight"
                color: Theme.textPrimary
                selectByMouse: true
                background: Rectangle {
                    radius: Theme.radius; color: Theme.background
                    border.color: Theme.textMuted; border.width: 1
                }
            }

            // One editable hex row per core color, with a live swatch.
            Repeater {
                model: [
                    { label: "Background", key: "bg" },
                    { label: "Surface / cards", key: "surf" },
                    { label: "Accent", key: "acc" },
                    { label: "Text", key: "txt" }
                ]
                delegate: Row {
                    required property var modelData
                    width: 416
                    spacing: 12
                    Text {
                        font.family: Theme.fontFamily
                        width: 140
                        anchors.verticalCenter: parent.verticalCenter
                        text: modelData.label; color: Theme.textSecondary
                        font.pixelSize: Theme.fontSmall
                    }
                    Rectangle {
                        width: 28; height: 28; radius: 6
                        anchors.verticalCenter: parent.verticalCenter
                        color: themeEditor[modelData.key]
                        border.color: Theme.surfaceAlt; border.width: 1
                    }
                    TextField {
                        font.family: Theme.fontFamily
                        width: 200
                        anchors.verticalCenter: parent.verticalCenter
                        text: themeEditor[modelData.key]
                        color: Theme.textPrimary
                        selectByMouse: true
                        onTextChanged: themeEditor[modelData.key] = text
                        background: Rectangle {
                            radius: Theme.radius; color: Theme.background
                            border.color: Theme.textMuted; border.width: 1
                        }
                    }
                }
            }

            Row {
                spacing: 10
                Button {
                    id: createBtn
                    width: 130; height: 42
                    enabled: nameField.text.trim().length > 0
                             && typeof themeController !== "undefined"
                    text: "Create & apply"
                    onClicked: {
                        var ok = themeController.createTheme(nameField.text, {
                            "background": themeEditor.bg,
                            "surface": themeEditor.surf,
                            "accent": themeEditor.acc,
                            "textPrimary": themeEditor.txt
                        })
                        if (ok) themeEditor.close()
                    }
                    background: Rectangle {
                        radius: Theme.radius
                        color: createBtn.enabled
                               ? (createBtn.hovered ? Qt.lighter(Theme.accent, 1.08) : Theme.accent)
                               : Theme.surfaceAlt
                    }
                    contentItem: Text {
                        font.family: Theme.fontFamily
                        text: createBtn.text
                        color: createBtn.enabled ? Theme.onAccent : Theme.textMuted
                        font.bold: true
                        horizontalAlignment: Text.AlignHCenter
                        verticalAlignment: Text.AlignVCenter
                    }
                }
                Button {
                    id: cancelBtn
                    width: 100; height: 42
                    text: "Cancel"
                    onClicked: themeEditor.close()
                    background: Rectangle {
                        radius: Theme.radius; color: cancelBtn.hovered ? Theme.surfaceAlt : Theme.background
                        border.color: Theme.textMuted; border.width: 1
                    }
                    contentItem: Text {
                        font.family: Theme.fontFamily
                        text: cancelBtn.text; color: Theme.textPrimary
                        horizontalAlignment: Text.AlignHCenter
                        verticalAlignment: Text.AlignVCenter
                    }
                }
            }
        }
    }
}
