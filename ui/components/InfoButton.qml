import QtQuick
import QtQuick.Controls.Basic
import ui

// InfoButton — a small "i" next to a setting. Hovering (or clicking) shows a
// short, plain-language explanation of what that setting does.
//
// ICON PLACEHOLDER: no icon asset ships yet, so this draws a themed "i" badge.
// To use a real icon, drop the file in ui/icons/ and set:
//     InfoButton { iconSource: "../../icons/info.svg"; text: "..." }
// If the file is missing or fails to load it silently falls back to the badge,
// so adding icons later needs no other change.
Item {
    id: root

    property string text: ""
    property url iconSource: ""

    implicitWidth: 18
    implicitHeight: 18

    // Real icon, once one exists.
    Image {
        id: icon
        anchors.fill: parent
        source: root.iconSource
        visible: String(root.iconSource) !== "" && status === Image.Ready
        fillMode: Image.PreserveAspectFit
        smooth: true
    }

    // Placeholder badge, used until an icon is supplied.
    Rectangle {
        anchors.fill: parent
        visible: !icon.visible
        radius: width / 2
        color: hover.hovered ? Theme.accent : "transparent"
        border.color: Theme.textMuted
        border.width: 1

        Text {
            font.family: Theme.fontFamily
            anchors.centerIn: parent
            text: "i"
            color: hover.hovered ? Theme.onAccent : Theme.textMuted
            font.pixelSize: Theme.fontSmall - 1
            font.bold: true
        }
    }

    HoverHandler {
        id: hover
        cursorShape: Qt.PointingHandCursor
    }

    // Explanation bubble, shown while hovering.
    Popup {
        id: tip
        visible: hover.hovered
        x: root.width + 8
        y: -6
        width: 300
        padding: 10
        closePolicy: Popup.NoAutoClose

        background: Rectangle {
            color: Theme.surfaceAlt
            radius: Theme.radius
            border.color: Theme.accent
            border.width: 1
        }
        contentItem: Text {
            font.family: Theme.fontFamily
            text: root.text
            color: Theme.textPrimary
            font.pixelSize: Theme.fontSmall
            wrapMode: Text.WordWrap
        }
    }
}
