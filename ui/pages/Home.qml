import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Effects
import ui
import "../components"

// Home — the root page of the StackView.
//  * logo placeholder (top-left)
//  * settings gear (top-right) -> pushes Settings
//  * three centered accent cards -> push NewProject / Projects / Inference
//  * build-version line bottom-right (from config.VERSION via appController)
Item {
    id: home

    // A fresh opening line each time Home comes to the top (Claude-style).
    // Computed in Python (time of day + most-recent project) so it can nudge
    // the user back to what they were working on.
    property string greeting: (typeof appController !== "undefined"
                               ? appController.greeting() : "What are you building today?")
    StackView.onActivated: if (typeof appController !== "undefined")
                               greeting = appController.greeting()

    // Orange header band (docx): the dark #101820 logo sits top-left, the
    // settings gear top-right. Home is the only page that shows the logo — every
    // other page shows a Home button here instead (NavHeader).
    Rectangle {
        id: band
        anchors.top: parent.top
        anchors.left: parent.left
        anchors.right: parent.right
        height: 56
        color: Theme.accent

        // Logo (a solid-#101820 PNG, cropped tight to the emblem so it reads
        // large even in a normal-height band). Recolored to Theme.onAccent like
        // every other mark on an accent fill — the dark original disappears on
        // a dark accent (Blurple, Teal).
        Image {
            anchors.left: parent.left
            anchors.leftMargin: 20
            anchors.verticalCenter: parent.verticalCenter
            source: "../../icons/logo_dark.png"
            fillMode: Image.PreserveAspectFit
            height: 44
            sourceSize.height: 96
            layer.enabled: true
            layer.effect: MultiEffect {
                colorization: 1.0
                colorizationColor: Theme.onAccent
            }
        }

        // Settings gear, recolored to contrast with the accent band.
        Button {
            id: gear
            anchors.right: parent.right
            anchors.rightMargin: 20
            anchors.verticalCenter: parent.verticalCenter
            width: 40
            height: 40
            onClicked: home.StackView.view.push("Settings.qml")
            background: Rectangle {
                radius: width / 2
                color: gear.hovered ? Theme.surface : "transparent"
            }
            contentItem: Image {
                source: "../../icons/settings.png"
                fillMode: Image.PreserveAspectFit
                sourceSize.width: 22
                sourceSize.height: 22
                layer.enabled: true
                layer.effect: MultiEffect {
                    colorization: 1.0
                    colorizationColor: Theme.onAccent
                }
            }
        }
    }

    // Greeting line + a single horizontal row of action cards.
    Column {
        anchors.centerIn: parent
        spacing: 40

        Text {
            font.family: Theme.fontFamily
            anchors.horizontalCenter: parent.horizontalCenter
            width: Math.min(implicitWidth, home.width - 80)
            text: home.greeting
            color: Theme.textPrimary
            font.pixelSize: Theme.fontHero
            font.bold: true
            horizontalAlignment: Text.AlignHCenter
            wrapMode: Text.WordWrap
        }

        Row {
            anchors.horizontalCenter: parent.horizontalCenter
            spacing: 22

            Repeater {
                model: [
                    { label: "Start a new project", page: "NewProject.qml", icon: "../../icons/plus.png" },
                    { label: "My projects",         page: "Projects.qml",   icon: "../../icons/folder.png" },
                    { label: "Inference",           page: "Inference.qml",  icon: "../../icons/message.png" }
                ]
                delegate: Button {
                    id: card
                    required property var modelData
                    width: 240
                    height: 130
                    text: modelData.label
                    onClicked: home.StackView.view.push(modelData.page)

                    background: Rectangle {
                        radius: Theme.radiusLarge
                        color: card.hovered ? Qt.lighter(Theme.accent, 1.08) : Theme.accent
                        Behavior on color { ColorAnimation { duration: Theme.animDuration } }
                    }
                    // Icon over the accent card with the label beneath it,
                    // both recolored to contrast with the card.
                    contentItem: Item {
                        Column {
                            anchors.centerIn: parent
                            spacing: 10
                            Image {
                                anchors.horizontalCenter: parent.horizontalCenter
                                source: card.modelData.icon
                                fillMode: Image.PreserveAspectFit
                                sourceSize.width: 44
                                sourceSize.height: 44
                                layer.enabled: true
                                layer.effect: MultiEffect {
                                    colorization: 1.0
                                    colorizationColor: Theme.onAccent
                                }
                            }
                            Text {
                                font.family: Theme.fontFamily
                                width: card.width - 24
                                text: card.text
                                color: Theme.onAccent
                                font.pixelSize: Theme.fontBody + 4
                                font.bold: true
                                horizontalAlignment: Text.AlignHCenter
                                verticalAlignment: Text.AlignVCenter
                                wrapMode: Text.WordWrap
                            }
                        }
                    }
                }
            }
        }
    }

    // Build-version line (bottom-right), grey, from Python's config.VERSION
    Text {
        font.family: Theme.fontFamily
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        anchors.margins: 16
        text: "v" + (typeof appController !== "undefined" ? appController.version : "?")
        color: Theme.textMuted
        font.pixelSize: Theme.fontSmall
    }
}
